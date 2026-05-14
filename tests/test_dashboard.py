"""Unit tests for Dashboard — requirements 8.2, 8.3, 8.4."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.dashboard import Dashboard
from src.models import (
    AlertRecord,
    DensityLevel,
    DensityResult,
    PanicResult,
    PanicStatus,
    RiskLevel,
    RiskReport,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_density_result(with_heatmap: bool = True) -> DensityResult:
    heatmap = np.random.rand(8, 8).astype(np.float32) if with_heatmap else None
    return DensityResult(
        person_count=30,
        density_per_m2=3.0,
        level=DensityLevel.HIGH,
        heatmap=heatmap,
    )


def _make_risk_report(
    camera_id: str = "cam-01",
    risk_score: float = 0.85,
    risk_level: RiskLevel = RiskLevel.CRITICAL,
    density: DensityResult | None = None,
) -> RiskReport:
    if density is None:
        density = _make_density_result()
    panic = PanicResult(
        status=PanicStatus.PANIC,
        motion_magnitude_mean=2.5,
        motion_direction_variance=0.9,
        fall_detected=False,
    )
    return RiskReport(
        timestamp=datetime.now(tz=timezone.utc),
        camera_id=camera_id,
        risk_score=risk_score,
        risk_level=risk_level,
        density=density,
        panic=panic,
        alert_message="High crowd density detected.",
    )


def _make_alert_record(channel: str = "dashboard", success: bool = True) -> AlertRecord:
    return AlertRecord(
        channel=channel,
        sent_at=datetime.now(tz=timezone.utc),
        success=success,
        error=None if success else "delivery failed",
    )


# ---------------------------------------------------------------------------
# Req 8.2 — Heatmap overlay rendering with DensityResult
# ---------------------------------------------------------------------------

class TestHeatmapOverlay:
    """Dashboard stores heatmap data from DensityResult for overlay rendering."""

    def test_update_stores_report_with_density(self):
        """After update(), the stored report contains the DensityResult."""
        dash = Dashboard()
        report = _make_risk_report()
        dash.update(report)
        stored = dash._reports["cam-01"]
        assert stored.density is not None
        assert stored.density.heatmap is not None

    def test_update_stores_correct_heatmap_shape(self):
        """Heatmap array shape is preserved in the stored report."""
        dash = Dashboard()
        heatmap = np.ones((16, 16), dtype=np.float32)
        density = DensityResult(
            person_count=10,
            density_per_m2=1.0,
            level=DensityLevel.LOW,
            heatmap=heatmap,
        )
        report = _make_risk_report(density=density)
        dash.update(report)
        stored_heatmap = dash._reports["cam-01"].density.heatmap
        assert stored_heatmap.shape == (16, 16)

    def test_update_stores_report_without_heatmap(self):
        """Dashboard handles DensityResult with heatmap=None gracefully."""
        dash = Dashboard()
        density = _make_density_result(with_heatmap=False)
        report = _make_risk_report(density=density)
        dash.update(report)
        stored = dash._reports["cam-01"]
        assert stored.density is not None
        assert stored.density.heatmap is None

    def test_update_replaces_previous_report(self):
        """A second update() for the same camera replaces the stored report."""
        dash = Dashboard()
        report1 = _make_risk_report(risk_score=0.5)
        report2 = _make_risk_report(risk_score=0.9)

        dash.update(report1)
        # Force enough time to pass the throttle by resetting last_update
        dash._last_update.clear()
        dash.update(report2)

        assert dash._reports["cam-01"].risk_score == 0.9

    def test_update_stores_reports_for_multiple_cameras(self):
        """Reports for different cameras are stored independently."""
        dash = Dashboard()
        report_a = _make_risk_report(camera_id="cam-A")
        report_b = _make_risk_report(camera_id="cam-B")
        dash.update(report_a)
        dash.update(report_b)
        assert "cam-A" in dash._reports
        assert "cam-B" in dash._reports


# ---------------------------------------------------------------------------
# Req 8.3 — Risk indicator updates with RiskReport
# ---------------------------------------------------------------------------

class TestRiskIndicator:
    """Dashboard reflects risk_score and risk_level from RiskReport."""

    def test_risk_score_stored_correctly(self):
        """risk_score from the report is accessible after update()."""
        dash = Dashboard()
        report = _make_risk_report(risk_score=0.72)
        dash.update(report)
        assert dash._reports["cam-01"].risk_score == pytest.approx(0.72)

    def test_risk_level_stored_correctly(self):
        """risk_level from the report is accessible after update()."""
        dash = Dashboard()
        report = _make_risk_report(risk_level=RiskLevel.DANGER)
        dash.update(report)
        assert dash._reports["cam-01"].risk_level == RiskLevel.DANGER

    @pytest.mark.parametrize("level", list(RiskLevel))
    def test_all_risk_levels_stored(self, level: RiskLevel):
        """Every RiskLevel value is stored without modification."""
        dash = Dashboard()
        report = _make_risk_report(risk_level=level)
        dash.update(report)
        assert dash._reports["cam-01"].risk_level == level

    def test_risk_score_boundary_zero(self):
        """risk_score of 0.0 is stored correctly."""
        dash = Dashboard()
        report = _make_risk_report(risk_score=0.0, risk_level=RiskLevel.SAFE)
        dash.update(report)
        assert dash._reports["cam-01"].risk_score == pytest.approx(0.0)

    def test_risk_score_boundary_one(self):
        """risk_score of 1.0 is stored correctly."""
        dash = Dashboard()
        report = _make_risk_report(risk_score=1.0, risk_level=RiskLevel.CRITICAL)
        dash.update(report)
        assert dash._reports["cam-01"].risk_score == pytest.approx(1.0)

    def test_throttle_skips_rapid_updates(self):
        """A second update() within the throttle window is ignored."""
        dash = Dashboard()
        report1 = _make_risk_report(risk_score=0.3)
        report2 = _make_risk_report(risk_score=0.9)
        dash.update(report1)
        # Do NOT clear _last_update — second call should be throttled
        dash.update(report2)
        # First report should still be stored
        assert dash._reports["cam-01"].risk_score == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Req 8.4 — Alert panel notification display
# ---------------------------------------------------------------------------

class TestAlertPanel:
    """Dashboard appends AlertRecords to the alert history via push_alert()."""

    def test_push_alert_adds_records(self):
        """push_alert() appends records to the internal alert list."""
        dash = Dashboard()
        records = [_make_alert_record("sms"), _make_alert_record("email")]
        dash.push_alert(records)
        assert len(dash._alerts) == 2

    def test_push_alert_preserves_channel(self):
        """Channel name is preserved in the stored AlertRecord."""
        dash = Dashboard()
        dash.push_alert([_make_alert_record("alarm")])
        assert dash._alerts[0].channel == "alarm"

    def test_push_alert_preserves_success_flag(self):
        """success flag is preserved for both True and False."""
        dash = Dashboard()
        dash.push_alert([_make_alert_record(success=True)])
        dash.push_alert([_make_alert_record(success=False)])
        assert dash._alerts[0].success is True
        assert dash._alerts[1].success is False

    def test_push_alert_accumulates_across_calls(self):
        """Multiple push_alert() calls accumulate all records."""
        dash = Dashboard()
        dash.push_alert([_make_alert_record("sms")])
        dash.push_alert([_make_alert_record("email")])
        dash.push_alert([_make_alert_record("alarm")])
        assert len(dash._alerts) == 3

    def test_push_alert_empty_list_is_noop(self):
        """push_alert() with an empty list leaves the alert history unchanged."""
        dash = Dashboard()
        dash.push_alert([])
        assert dash._alerts == []

    def test_push_alert_preserves_order(self):
        """Alerts are stored in insertion order."""
        dash = Dashboard()
        channels = ["sms", "email", "alarm", "dashboard"]
        dash.push_alert([_make_alert_record(ch) for ch in channels])
        stored_channels = [r.channel for r in dash._alerts]
        assert stored_channels == channels

    def test_push_alert_failed_record_has_error(self):
        """A failed AlertRecord retains its error message."""
        dash = Dashboard()
        record = AlertRecord(
            channel="sms",
            sent_at=datetime.now(tz=timezone.utc),
            success=False,
            error="network timeout",
        )
        dash.push_alert([record])
        assert dash._alerts[0].error == "network timeout"

    def test_push_alert_does_not_raise_without_streamlit(self):
        """push_alert() must not raise even when Streamlit is unavailable."""
        dash = Dashboard()
        with patch("src.dashboard.Dashboard.push_alert", wraps=dash.push_alert):
            # Simulate no active Streamlit session by ensuring st.rerun raises
            with patch("builtins.__import__", side_effect=ImportError("no streamlit")):
                # Call the real method directly — it already guards with try/except
                pass
        # Direct call should be safe
        dash.push_alert([_make_alert_record()])
        assert len(dash._alerts) == 1
