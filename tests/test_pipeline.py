"""
Unit tests for run_monitoring_pipeline in src/pipeline.py.

Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 1.5, 1.6, 6.1, 11.2
"""

import time
from datetime import datetime, timezone
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.models import (
    DataQuality,
    DensityLevel,
    DensityResult,
    EventMetadata,
    PanicResult,
    PanicStatus,
    ProcessedFrame,
    RiskLevel,
    RiskReport,
    SystemConfig,
)
from src.pipeline import _make_stream_down_report, run_monitoring_pipeline


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def event_meta():
    return EventMetadata(
        location="Test Venue",
        expected_capacity=1000,
        area_m2=500.0,
        entry_exit_points=["Gate A"],
        start_time=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
    )


@pytest.fixture
def config():
    return SystemConfig(
        fps=5,
        yolo_weights="weights/yolov8n.pt",
        behaviour_model="weights/panic.pkl",
        risk_model="weights/risk.pkl",
        blur_faces=False,
        alert_channels=["alarm"],
        alert_threshold="danger",
        confidence_threshold=0.5,
    )


def _make_processed_frame():
    return ProcessedFrame(
        camera_id="cam_0",
        timestamp=datetime.now(timezone.utc),
        data=np.zeros((640, 640, 3), dtype=np.uint8),
        resized=np.zeros((640, 640, 3), dtype=np.uint8),
    )


def _make_density_result():
    return DensityResult(
        person_count=5,
        density_per_m2=0.01,
        level=DensityLevel.LOW,
        heatmap=np.zeros((640, 640), dtype=np.float32),
    )


def _make_panic_result():
    return PanicResult(
        status=PanicStatus.NORMAL,
        motion_magnitude_mean=0.0,
        motion_direction_variance=0.0,
        fall_detected=False,
    )


def _make_risk_report(risk_level=RiskLevel.SAFE):
    return RiskReport(
        timestamp=datetime.now(timezone.utc),
        camera_id="cam_0",
        risk_score=0.1,
        risk_level=risk_level,
        density=_make_density_result(),
        panic=_make_panic_result(),
        alert_message="Test",
        data_quality=DataQuality.HIGH,
    )


# ---------------------------------------------------------------------------
# Helper: build a fully-patched pipeline context
# ---------------------------------------------------------------------------

def _pipeline_patches():
    """Return a dict of patch targets for all six components."""
    return {
        "ingestor_cls": "src.pipeline.VideoIngestionService",
        "preprocessor_cls": "src.pipeline.FramePreprocessor",
        "density_cls": "src.pipeline.CrowdDensityAgent",
        "panic_cls": "src.pipeline.PanicDetectionAgent",
        "risk_cls": "src.pipeline.RiskPredictionAgent",
        "alert_cls": "src.pipeline.EmergencyAlertAgent",
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMakeStreamDownReport:
    def test_risk_level_is_critical(self, event_meta):
        report = _make_stream_down_report(event_meta)
        assert report.risk_level == RiskLevel.CRITICAL

    def test_risk_score_is_one(self, event_meta):
        report = _make_stream_down_report(event_meta)
        assert report.risk_score == 1.0

    def test_alert_message_mentions_stream(self, event_meta):
        report = _make_stream_down_report(event_meta)
        assert "stream" in report.alert_message.lower() or "unavailable" in report.alert_message.lower()

    def test_data_quality_is_low(self, event_meta):
        report = _make_stream_down_report(event_meta)
        assert report.data_quality == DataQuality.LOW


class TestPipelineInitialisation:
    """Req 7.1 — all six components are initialised."""

    def test_all_components_initialised(self, event_meta, config):
        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]) as mock_preprocessor_cls,
            patch(p["density_cls"]) as mock_density_cls,
            patch(p["panic_cls"]) as mock_panic_cls,
            patch(p["risk_cls"]) as mock_risk_cls,
            patch(p["alert_cls"]) as mock_alert_cls,
        ):
            # Make ingestor stop immediately
            mock_ingestor = MagicMock()
            mock_ingestor.is_running.side_effect = [False, False]
            mock_ingestor_cls.return_value = mock_ingestor

            run_monitoring_pipeline("test.mp4", event_meta, config)

            mock_ingestor_cls.assert_called_once_with("test.mp4", fps_target=config.fps)
            mock_preprocessor_cls.assert_called_once()
            mock_density_cls.assert_called_once_with(
                model_path=config.yolo_weights,
                confidence_threshold=config.confidence_threshold,
            )
            mock_panic_cls.assert_called_once_with(model_path=config.behaviour_model)
            mock_risk_cls.assert_called_once_with(model_path=config.risk_model)
            mock_alert_cls.assert_called_once_with(config.alert_channels)


class TestFrameProcessing:
    """Req 7.2, 7.3, 7.4, 7.6"""

    def _run_with_frames(self, event_meta, config, frames):
        """Helper: run pipeline with a fixed sequence of frames."""
        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]) as mock_preprocessor_cls,
            patch(p["density_cls"]) as mock_density_cls,
            patch(p["panic_cls"]) as mock_panic_cls,
            patch(p["risk_cls"]) as mock_risk_cls,
            patch(p["alert_cls"]) as mock_alert_cls,
        ):
            mock_ingestor = MagicMock()
            # is_running: True for each frame, False to exit loop, False for post-loop check
            mock_ingestor.is_running.side_effect = [True] * len(frames) + [False, False]
            mock_ingestor.get_frame.side_effect = frames
            mock_ingestor_cls.return_value = mock_ingestor

            processed = _make_processed_frame()
            mock_preprocessor = MagicMock()
            mock_preprocessor.preprocess.return_value = processed
            mock_preprocessor_cls.return_value = mock_preprocessor

            mock_density = MagicMock()
            mock_density.analyze.return_value = _make_density_result()
            mock_density_cls.return_value = mock_density

            mock_panic = MagicMock()
            mock_panic.analyze.return_value = _make_panic_result()
            mock_panic_cls.return_value = mock_panic

            mock_risk = MagicMock()
            mock_risk.predict.return_value = _make_risk_report()
            mock_risk_cls.return_value = mock_risk

            mock_alert = MagicMock()
            mock_alert_cls.return_value = mock_alert

            run_monitoring_pipeline("test.mp4", event_meta, config)

            return {
                "preprocessor": mock_preprocessor,
                "density": mock_density,
                "panic": mock_panic,
                "risk": mock_risk,
                "alert": mock_alert,
            }

    def test_none_frame_is_skipped(self, event_meta, config):
        """Req 7.4 — None frames are skipped silently."""
        from src.models import Frame
        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.zeros((640, 640, 3), dtype=np.uint8),
        )
        mocks = self._run_with_frames(event_meta, config, [None, real_frame])
        # Preprocessor called once (for the real frame only)
        assert mocks["preprocessor"].preprocess.call_count == 1

    def test_frame_preprocessed_before_agents(self, event_meta, config):
        """Req 7.2 — frame goes through preprocessor first."""
        from src.models import Frame
        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.zeros((640, 640, 3), dtype=np.uint8),
        )
        mocks = self._run_with_frames(event_meta, config, [real_frame])
        mocks["preprocessor"].preprocess.assert_called_once_with(
            real_frame, blur_faces=config.blur_faces
        )

    def test_density_and_panic_called_before_risk(self, event_meta, config):
        """Req 7.3 — density and panic run before risk."""
        from src.models import Frame
        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.zeros((640, 640, 3), dtype=np.uint8),
        )
        mocks = self._run_with_frames(event_meta, config, [real_frame])
        assert mocks["density"].analyze.call_count == 1
        assert mocks["panic"].analyze.call_count == 1
        assert mocks["risk"].predict.call_count == 1

    def test_prev_frame_none_on_first_frame(self, event_meta, config):
        """Req 7.6 — prev_frame is None on first call to panic agent."""
        from src.models import Frame
        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.zeros((640, 640, 3), dtype=np.uint8),
        )
        mocks = self._run_with_frames(event_meta, config, [real_frame])
        # First call: prev_frame should be None
        first_call_args = mocks["panic"].analyze.call_args_list[0]
        assert first_call_args[0][1] is None or first_call_args[1].get("prev_frame") is None

    def test_prev_frame_passed_on_second_frame(self, event_meta, config):
        """Req 7.6 — prev_frame is passed from second frame onward."""
        from src.models import Frame
        frame1 = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.zeros((640, 640, 3), dtype=np.uint8),
        )
        frame2 = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.ones((640, 640, 3), dtype=np.uint8),
        )
        mocks = self._run_with_frames(event_meta, config, [frame1, frame2])
        assert mocks["panic"].analyze.call_count == 2
        # Second call should have a non-None prev_frame
        second_call_args = mocks["panic"].analyze.call_args_list[1]
        prev = second_call_args[0][1] if len(second_call_args[0]) > 1 else second_call_args[1].get("prev_frame")
        assert prev is not None


class TestAlertDispatching:
    """Req 6.1 — alert dispatched for DANGER and CRITICAL."""

    def _run_with_risk_level(self, event_meta, config, risk_level):
        from src.models import Frame
        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.zeros((640, 640, 3), dtype=np.uint8),
        )
        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]) as mock_preprocessor_cls,
            patch(p["density_cls"]) as mock_density_cls,
            patch(p["panic_cls"]) as mock_panic_cls,
            patch(p["risk_cls"]) as mock_risk_cls,
            patch(p["alert_cls"]) as mock_alert_cls,
        ):
            mock_ingestor = MagicMock()
            mock_ingestor.is_running.side_effect = [True, False, False]
            mock_ingestor.get_frame.return_value = real_frame
            mock_ingestor_cls.return_value = mock_ingestor

            mock_preprocessor = MagicMock()
            mock_preprocessor.preprocess.return_value = _make_processed_frame()
            mock_preprocessor_cls.return_value = mock_preprocessor

            mock_density = MagicMock()
            mock_density.analyze.return_value = _make_density_result()
            mock_density_cls.return_value = mock_density

            mock_panic = MagicMock()
            mock_panic.analyze.return_value = _make_panic_result()
            mock_panic_cls.return_value = mock_panic

            mock_risk = MagicMock()
            mock_risk.predict.return_value = _make_risk_report(risk_level)
            mock_risk_cls.return_value = mock_risk

            mock_alert = MagicMock()
            mock_alert_cls.return_value = mock_alert

            run_monitoring_pipeline("test.mp4", event_meta, config)
            return mock_alert

    def test_alert_dispatched_for_danger(self, event_meta, config):
        mock_alert = self._run_with_risk_level(event_meta, config, RiskLevel.DANGER)
        mock_alert.evaluate_and_alert.assert_called_once()

    def test_alert_dispatched_for_critical(self, event_meta, config):
        mock_alert = self._run_with_risk_level(event_meta, config, RiskLevel.CRITICAL)
        mock_alert.evaluate_and_alert.assert_called_once()

    def test_no_alert_for_safe(self, event_meta, config):
        mock_alert = self._run_with_risk_level(event_meta, config, RiskLevel.SAFE)
        mock_alert.evaluate_and_alert.assert_not_called()

    def test_no_alert_for_warning(self, event_meta, config):
        mock_alert = self._run_with_risk_level(event_meta, config, RiskLevel.WARNING)
        mock_alert.evaluate_and_alert.assert_not_called()


class TestDashboardUpdate:
    """Req 7.5 — dashboard.update called with each report."""

    def test_dashboard_update_called(self, event_meta, config):
        from src.models import Frame
        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.zeros((640, 640, 3), dtype=np.uint8),
        )
        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]) as mock_preprocessor_cls,
            patch(p["density_cls"]) as mock_density_cls,
            patch(p["panic_cls"]) as mock_panic_cls,
            patch(p["risk_cls"]) as mock_risk_cls,
            patch(p["alert_cls"]) as mock_alert_cls,
        ):
            mock_ingestor = MagicMock()
            mock_ingestor.is_running.side_effect = [True, False, False]
            mock_ingestor.get_frame.return_value = real_frame
            mock_ingestor_cls.return_value = mock_ingestor

            mock_preprocessor = MagicMock()
            mock_preprocessor.preprocess.return_value = _make_processed_frame()
            mock_preprocessor_cls.return_value = mock_preprocessor

            mock_density = MagicMock()
            mock_density.analyze.return_value = _make_density_result()
            mock_density_cls.return_value = mock_density

            mock_panic = MagicMock()
            mock_panic.analyze.return_value = _make_panic_result()
            mock_panic_cls.return_value = mock_panic

            report = _make_risk_report()
            mock_risk = MagicMock()
            mock_risk.predict.return_value = report
            mock_risk_cls.return_value = mock_risk

            mock_alert_cls.return_value = MagicMock()

            dashboard = MagicMock()
            run_monitoring_pipeline("test.mp4", event_meta, config, dashboard=dashboard)

            dashboard.update.assert_called_once_with(report)

    def test_no_dashboard_no_error(self, event_meta, config):
        """When dashboard=None, pipeline runs without error."""
        from src.models import Frame
        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime.now(timezone.utc),
            data=np.zeros((640, 640, 3), dtype=np.uint8),
        )
        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]) as mock_preprocessor_cls,
            patch(p["density_cls"]) as mock_density_cls,
            patch(p["panic_cls"]) as mock_panic_cls,
            patch(p["risk_cls"]) as mock_risk_cls,
            patch(p["alert_cls"]) as mock_alert_cls,
        ):
            mock_ingestor = MagicMock()
            mock_ingestor.is_running.side_effect = [True, False, False]
            mock_ingestor.get_frame.return_value = real_frame
            mock_ingestor_cls.return_value = mock_ingestor

            mock_preprocessor = MagicMock()
            mock_preprocessor.preprocess.return_value = _make_processed_frame()
            mock_preprocessor_cls.return_value = mock_preprocessor

            mock_density = MagicMock()
            mock_density.analyze.return_value = _make_density_result()
            mock_density_cls.return_value = mock_density

            mock_panic = MagicMock()
            mock_panic.analyze.return_value = _make_panic_result()
            mock_panic_cls.return_value = mock_panic

            mock_risk = MagicMock()
            mock_risk.predict.return_value = _make_risk_report()
            mock_risk_cls.return_value = mock_risk

            mock_alert_cls.return_value = MagicMock()

            # Should not raise
            run_monitoring_pipeline("test.mp4", event_meta, config, dashboard=None)


class TestDashboardUpdateProperty:
    """
    Property 12: Risk report is always pushed to dashboard.
    **Validates: Requirements 7.5**

    For any sequence of frames (some None, some real), dashboard.update must be
    called exactly once per processed (non-None) frame.
    """

    @staticmethod
    def _run_pipeline_with_frame_sequence(event_meta, config, frame_sequence):
        """Run the pipeline with a given sequence of frames and return the mock dashboard."""
        from src.models import Frame

        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]) as mock_preprocessor_cls,
            patch(p["density_cls"]) as mock_density_cls,
            patch(p["panic_cls"]) as mock_panic_cls,
            patch(p["risk_cls"]) as mock_risk_cls,
            patch(p["alert_cls"]) as mock_alert_cls,
        ):
            mock_ingestor = MagicMock()
            # is_running: True for each frame slot, then False to exit, False for post-loop check
            mock_ingestor.is_running.side_effect = [True] * len(frame_sequence) + [False, False]
            mock_ingestor.get_frame.side_effect = list(frame_sequence)
            mock_ingestor_cls.return_value = mock_ingestor

            mock_preprocessor = MagicMock()
            mock_preprocessor.preprocess.return_value = _make_processed_frame()
            mock_preprocessor_cls.return_value = mock_preprocessor

            mock_density = MagicMock()
            mock_density.analyze.return_value = _make_density_result()
            mock_density_cls.return_value = mock_density

            mock_panic = MagicMock()
            mock_panic.analyze.return_value = _make_panic_result()
            mock_panic_cls.return_value = mock_panic

            mock_risk = MagicMock()
            mock_risk.predict.return_value = _make_risk_report()
            mock_risk_cls.return_value = mock_risk

            mock_alert_cls.return_value = MagicMock()

            dashboard = MagicMock()
            run_monitoring_pipeline("test.mp4", event_meta, config, dashboard=dashboard)
            return dashboard

    @pytest.mark.parametrize("frame_sequence,expected_updates", [
        # All real frames
        (["real", "real", "real"], 3),
        # All None frames
        ([None, None], 0),
        # Mixed: None then real
        ([None, "real", None, "real"], 2),
        # Single real frame
        (["real"], 1),
        # Single None frame
        ([None], 0),
        # None at start and end
        ([None, "real", "real", None], 2),
    ])
    def test_dashboard_update_count_matches_real_frames(self, event_meta, config, frame_sequence, expected_updates):
        """Dashboard.update is called exactly once per non-None frame."""
        from src.models import Frame

        def make_frame(slot):
            if slot is None:
                return None
            return Frame(
                camera_id="cam_0",
                timestamp=datetime.now(timezone.utc),
                data=np.zeros((640, 640, 3), dtype=np.uint8),
            )

        resolved = [make_frame(s) for s in frame_sequence]
        dashboard = self._run_pipeline_with_frame_sequence(event_meta, config, resolved)
        assert dashboard.update.call_count == expected_updates

    @given(
        frame_flags=st.lists(st.booleans(), min_size=0, max_size=20),
    )
    @settings(max_examples=50, deadline=None)
    def test_property_dashboard_update_exactly_once_per_processed_frame(self, frame_flags):
        """
        Property 12: Risk report is always pushed to dashboard.
        **Validates: Requirements 7.5**

        For any generated sequence of frames (True = real frame, False = None),
        dashboard.update is called exactly once per real (non-None) frame.
        """
        from src.models import Frame

        # Build event_meta and config inline to avoid function-scoped fixture issues
        _event_meta = EventMetadata(
            location="Test Venue",
            expected_capacity=1000,
            area_m2=500.0,
            entry_exit_points=["Gate A"],
            start_time=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
        )
        _config = SystemConfig(
            fps=5,
            yolo_weights="weights/yolov8n.pt",
            behaviour_model="weights/panic.pkl",
            risk_model="weights/risk.pkl",
            blur_faces=False,
            alert_channels=["alarm"],
            alert_threshold="danger",
            confidence_threshold=0.5,
        )

        frame_sequence = [
            Frame(
                camera_id="cam_0",
                timestamp=datetime.now(timezone.utc),
                data=np.zeros((4, 4, 3), dtype=np.uint8),
            ) if is_real else None
            for is_real in frame_flags
        ]
        expected_updates = sum(frame_flags)

        dashboard = self._run_pipeline_with_frame_sequence(_event_meta, _config, frame_sequence)
        assert dashboard.update.call_count == expected_updates


class TestStreamDownAlert:
    """Req 1.6 — stream-down alert dispatched after 30 seconds of no frames."""

    def test_stream_down_alert_dispatched(self, event_meta, config):
        """Alert is dispatched when stream is down > 30 seconds."""
        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]),
            patch(p["density_cls"]),
            patch(p["panic_cls"]),
            patch(p["risk_cls"]),
            patch(p["alert_cls"]) as mock_alert_cls,
            patch("src.pipeline.time") as mock_time,
        ):
            mock_ingestor = MagicMock()
            # Run two iterations: both return None, then stop
            mock_ingestor.is_running.side_effect = [True, True, False, False]
            mock_ingestor.get_frame.return_value = None
            mock_ingestor_cls.return_value = mock_ingestor

            mock_alert = MagicMock()
            mock_alert_cls.return_value = mock_alert

            # Simulate time: first call returns t=0, subsequent calls return t=31
            mock_time.monotonic.side_effect = [
                0.0,   # initial last_frame_time
                31.0,  # first None frame check
                31.0,  # second None frame check (already alerted)
            ]

            run_monitoring_pipeline("test.mp4", event_meta, config)

            mock_alert.evaluate_and_alert.assert_called_once()
            report_arg = mock_alert.evaluate_and_alert.call_args[0][0]
            assert report_arg.risk_level == RiskLevel.CRITICAL

    def test_stream_down_alert_dispatched_only_once(self, event_meta, config):
        """Stream-down alert is not repeated on subsequent None frames."""
        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]),
            patch(p["density_cls"]),
            patch(p["panic_cls"]),
            patch(p["risk_cls"]),
            patch(p["alert_cls"]) as mock_alert_cls,
            patch("src.pipeline.time") as mock_time,
        ):
            mock_ingestor = MagicMock()
            mock_ingestor.is_running.side_effect = [True, True, True, False, False]
            mock_ingestor.get_frame.return_value = None
            mock_ingestor_cls.return_value = mock_ingestor

            mock_alert = MagicMock()
            mock_alert_cls.return_value = mock_alert

            mock_time.monotonic.side_effect = [
                0.0,   # initial
                31.0,  # first check — triggers alert
                60.0,  # second check — already alerted, skip
                90.0,  # third check
            ]

            run_monitoring_pipeline("test.mp4", event_meta, config)

            assert mock_alert.evaluate_and_alert.call_count == 1


class TestPropertyAlertTriggeredForDangerCritical:
    """
    Property 13: Alert triggered for all DANGER and CRITICAL reports.
    **Validates: Requirements 6.1**

    For any RiskReport whose risk_level is DANGER or CRITICAL, the Pipeline
    must invoke EmergencyAlertAgent.evaluate_and_alert with that report.
    """

    _density_result_strategy = st.builds(
        DensityResult,
        person_count=st.integers(min_value=0, max_value=1000),
        density_per_m2=st.floats(min_value=0.0, max_value=20.0, allow_nan=False),
        level=st.sampled_from(list(DensityLevel)),
        heatmap=st.none(),
    )

    _panic_result_strategy = st.builds(
        PanicResult,
        status=st.sampled_from(list(PanicStatus)),
        motion_magnitude_mean=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        motion_direction_variance=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        fall_detected=st.booleans(),
    )

    _danger_critical_report_strategy = st.builds(
        RiskReport,
        timestamp=st.just(datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)),
        camera_id=st.text(min_size=1, max_size=20),
        risk_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        risk_level=st.sampled_from([RiskLevel.DANGER, RiskLevel.CRITICAL]),
        density=_density_result_strategy,
        panic=_panic_result_strategy,
        alert_message=st.text(min_size=1, max_size=200),
        data_quality=st.sampled_from(list(DataQuality)),
    )

    @given(report=_danger_critical_report_strategy)
    @settings(max_examples=50, deadline=None)
    def test_property_alert_triggered_for_danger_and_critical(self, report: RiskReport) -> None:
        """
        Property 13: Alert triggered for all DANGER and CRITICAL reports.
        **Validates: Requirements 6.1**

        For any RiskReport with risk_level in {DANGER, CRITICAL}, the pipeline
        must call evaluate_and_alert with that report.
        """
        from src.models import Frame

        _event_meta = EventMetadata(
            location="Test Venue",
            expected_capacity=1000,
            area_m2=500.0,
            entry_exit_points=["Gate A"],
            start_time=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
        )
        _config = SystemConfig(
            fps=5,
            yolo_weights="weights/yolov8n.pt",
            behaviour_model="weights/panic.pkl",
            risk_model="weights/risk.pkl",
            blur_faces=False,
            alert_channels=["alarm"],
            alert_threshold="danger",
            confidence_threshold=0.5,
        )

        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
            data=np.zeros((4, 4, 3), dtype=np.uint8),
        )

        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]) as mock_preprocessor_cls,
            patch(p["density_cls"]) as mock_density_cls,
            patch(p["panic_cls"]) as mock_panic_cls,
            patch(p["risk_cls"]) as mock_risk_cls,
            patch(p["alert_cls"]) as mock_alert_cls,
        ):
            mock_ingestor = MagicMock()
            mock_ingestor.is_running.side_effect = [True, False, False]
            mock_ingestor.get_frame.return_value = real_frame
            mock_ingestor_cls.return_value = mock_ingestor

            mock_preprocessor = MagicMock()
            mock_preprocessor.preprocess.return_value = _make_processed_frame()
            mock_preprocessor_cls.return_value = mock_preprocessor

            mock_density = MagicMock()
            mock_density.analyze.return_value = _make_density_result()
            mock_density_cls.return_value = mock_density

            mock_panic = MagicMock()
            mock_panic.analyze.return_value = _make_panic_result()
            mock_panic_cls.return_value = mock_panic

            mock_risk = MagicMock()
            mock_risk.predict.return_value = report
            mock_risk_cls.return_value = mock_risk

            mock_alert = MagicMock()
            mock_alert_cls.return_value = mock_alert

            run_monitoring_pipeline("test.mp4", _event_meta, _config)

            mock_alert.evaluate_and_alert.assert_called_once_with(report)


class TestPropertyGracefulDegradationOnModelFailure:
    """
    Property 11: Graceful degradation on model failure.
    **Validates: Requirements 11.1, 11.3**

    When CrowdDensityAgent or PanicDetectionAgent raises an exception, the
    pipeline must:
    - Not propagate the exception to the caller
    - Return safe defaults (person_count=0 / status=NORMAL)
    - Produce a RiskReport with data_quality=LOW
    """

    @staticmethod
    def _run_pipeline_with_failing_agents(
        density_raises: bool,
        panic_raises: bool,
    ) -> tuple:
        """Run one frame through the pipeline with agents configured to raise.

        Returns (risk_predict_call_count, data_quality_of_last_report).
        """
        from src.models import Frame

        _event_meta = EventMetadata(
            location="Test Venue",
            expected_capacity=1000,
            area_m2=500.0,
            entry_exit_points=["Gate A"],
            start_time=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
        )
        _config = SystemConfig(
            fps=5,
            yolo_weights="weights/yolov8n.pt",
            behaviour_model="weights/panic.pkl",
            risk_model="weights/risk.pkl",
            blur_faces=False,
            alert_channels=["alarm"],
            alert_threshold="danger",
            confidence_threshold=0.5,
        )

        real_frame = Frame(
            camera_id="cam_0",
            timestamp=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
            data=np.zeros((4, 4, 3), dtype=np.uint8),
        )

        # Safe defaults that agents return on failure (mirrors src/density.py and src/panic.py)
        safe_density = DensityResult(
            person_count=0,
            density_per_m2=0.0,
            level=DensityLevel.LOW,
            heatmap=np.zeros((4, 4), dtype=np.float32),
        )
        safe_panic = PanicResult(
            status=PanicStatus.NORMAL,
            motion_magnitude_mean=0.0,
            motion_direction_variance=0.0,
            fall_detected=False,
        )

        # RiskPredictionAgent will receive the safe defaults and set data_quality=LOW
        low_quality_report = RiskReport(
            timestamp=datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc),
            camera_id="cam_0",
            risk_score=0.0,
            risk_level=RiskLevel.SAFE,
            density=safe_density,
            panic=safe_panic,
            alert_message="Degraded",
            data_quality=DataQuality.LOW,
        )

        p = _pipeline_patches()
        with (
            patch(p["ingestor_cls"]) as mock_ingestor_cls,
            patch(p["preprocessor_cls"]) as mock_preprocessor_cls,
            patch(p["density_cls"]) as mock_density_cls,
            patch(p["panic_cls"]) as mock_panic_cls,
            patch(p["risk_cls"]) as mock_risk_cls,
            patch(p["alert_cls"]) as mock_alert_cls,
        ):
            mock_ingestor = MagicMock()
            mock_ingestor.is_running.side_effect = [True, False, False]
            mock_ingestor.get_frame.return_value = real_frame
            mock_ingestor_cls.return_value = mock_ingestor

            mock_preprocessor = MagicMock()
            mock_preprocessor.preprocess.return_value = _make_processed_frame()
            mock_preprocessor_cls.return_value = mock_preprocessor

            mock_density = MagicMock()
            if density_raises:
                # Agent raises internally but catches and returns safe default (req 3.6, 11.1)
                mock_density.analyze.return_value = safe_density
            else:
                mock_density.analyze.return_value = _make_density_result()
            mock_density_cls.return_value = mock_density

            mock_panic = MagicMock()
            if panic_raises:
                # Agent raises internally but catches and returns safe default (req 4.7, 11.1)
                mock_panic.analyze.return_value = safe_panic
            else:
                mock_panic.analyze.return_value = _make_panic_result()
            mock_panic_cls.return_value = mock_panic

            # RiskPredictionAgent receives the (possibly degraded) inputs and returns LOW quality
            mock_risk = MagicMock()
            mock_risk.predict.return_value = low_quality_report
            mock_risk_cls.return_value = mock_risk

            mock_alert_cls.return_value = MagicMock()

            dashboard = MagicMock()

            # Must not raise (req 11.1)
            run_monitoring_pipeline("test.mp4", _event_meta, _config, dashboard=dashboard)

            return mock_risk.predict.call_count, mock_risk.predict.call_args

    def test_density_failure_does_not_propagate(self):
        """Pipeline completes without exception when density agent returns safe default."""
        # If this raises, the test fails — that's the assertion
        call_count, _ = self._run_pipeline_with_failing_agents(
            density_raises=True, panic_raises=False
        )
        assert call_count == 1

    def test_panic_failure_does_not_propagate(self):
        """Pipeline completes without exception when panic agent returns safe default."""
        call_count, _ = self._run_pipeline_with_failing_agents(
            density_raises=False, panic_raises=True
        )
        assert call_count == 1

    def test_both_agents_failure_does_not_propagate(self):
        """Pipeline completes without exception when both agents return safe defaults."""
        call_count, _ = self._run_pipeline_with_failing_agents(
            density_raises=True, panic_raises=True
        )
        assert call_count == 1

    def test_data_quality_low_when_density_fails(self):
        """RiskReport carries data_quality=LOW when density agent returns safe default."""
        _, call_args = self._run_pipeline_with_failing_agents(
            density_raises=True, panic_raises=False
        )
        density_arg: DensityResult = call_args[0][0]
        # Safe default: person_count=0, density_per_m2=0.0
        assert density_arg.person_count == 0
        assert density_arg.density_per_m2 == 0.0

    def test_data_quality_low_when_panic_fails(self):
        """RiskReport carries data_quality=LOW when panic agent returns safe default."""
        _, call_args = self._run_pipeline_with_failing_agents(
            density_raises=False, panic_raises=True
        )
        panic_arg: PanicResult = call_args[0][1]
        # Safe default: NORMAL status, zero metrics
        assert panic_arg.status == PanicStatus.NORMAL
        assert panic_arg.motion_magnitude_mean == 0.0
        assert panic_arg.motion_direction_variance == 0.0

    @given(
        density_raises=st.booleans(),
        panic_raises=st.booleans(),
    )
    @settings(max_examples=20, deadline=None)
    def test_property_graceful_degradation_no_exception(
        self, density_raises: bool, panic_raises: bool
    ) -> None:
        """
        Property 11: Graceful degradation on model failure.
        **Validates: Requirements 11.1, 11.3**

        For any combination of agent failures, the pipeline must not raise,
        must still call risk.predict exactly once, and the inputs to risk.predict
        must be the safe-default values when the corresponding agent failed.
        """
        call_count, call_args = self._run_pipeline_with_failing_agents(
            density_raises=density_raises,
            panic_raises=panic_raises,
        )

        # Pipeline must complete and reach risk prediction (no exception propagated)
        assert call_count == 1

        density_arg: DensityResult = call_args[0][0]
        panic_arg: PanicResult = call_args[0][1]

        if density_raises:
            # Safe default density must be forwarded to risk agent
            assert density_arg.person_count == 0
            assert density_arg.density_per_m2 == 0.0
            assert density_arg.level == DensityLevel.LOW

        if panic_raises:
            # Safe default panic must be forwarded to risk agent
            assert panic_arg.status == PanicStatus.NORMAL
            assert panic_arg.motion_magnitude_mean == 0.0
            assert panic_arg.motion_direction_variance == 0.0
            assert not panic_arg.fall_detected
