"""Unit tests for EmergencyAlertAgent."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.alerts import EmergencyAlertAgent
from src.models import (
    AlertRecord,
    DataQuality,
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

def _make_report(risk_level: RiskLevel = RiskLevel.CRITICAL) -> RiskReport:
    density = DensityResult(
        person_count=50,
        density_per_m2=5.0,
        level=DensityLevel.CRITICAL,
        heatmap=None,
    )
    panic = PanicResult(
        status=PanicStatus.PANIC,
        motion_magnitude_mean=3.5,
        motion_direction_variance=1.2,
        fall_detected=False,
    )
    return RiskReport(
        timestamp=datetime.now(tz=timezone.utc),
        camera_id="cam-01",
        risk_score=0.9,
        risk_level=risk_level,
        density=density,
        panic=panic,
        alert_message="CRITICAL crowd conditions detected.",
    )


# ---------------------------------------------------------------------------
# Channel ordering
# ---------------------------------------------------------------------------

class TestChannelOrdering:
    def test_dashboard_is_always_last(self):
        agent = EmergencyAlertAgent(["dashboard", "sms", "alarm"])
        assert agent._channels[-1] == "dashboard"

    def test_dashboard_last_when_already_last(self):
        agent = EmergencyAlertAgent(["sms", "email", "dashboard"])
        assert agent._channels[-1] == "dashboard"

    def test_no_dashboard_channel(self):
        agent = EmergencyAlertAgent(["sms", "alarm"])
        assert "dashboard" not in agent._channels

    def test_channel_count_preserved(self):
        channels = ["sms", "email", "alarm", "dashboard"]
        agent = EmergencyAlertAgent(channels)
        assert len(agent._channels) == 4


# ---------------------------------------------------------------------------
# Return value shape
# ---------------------------------------------------------------------------

class TestReturnShape:
    def test_returns_one_record_per_channel(self):
        agent = EmergencyAlertAgent(["alarm", "dashboard"])
        report = _make_report()
        records = agent.evaluate_and_alert(report)
        assert len(records) == 2

    def test_record_channels_match_configured(self):
        channels = ["alarm", "dashboard"]
        agent = EmergencyAlertAgent(channels)
        report = _make_report()
        records = agent.evaluate_and_alert(report)
        returned_channels = [r.channel for r in records]
        assert returned_channels == ["alarm", "dashboard"]

    def test_each_record_has_sent_at(self):
        agent = EmergencyAlertAgent(["alarm"])
        report = _make_report()
        records = agent.evaluate_and_alert(report)
        for rec in records:
            assert isinstance(rec.sent_at, datetime)


# ---------------------------------------------------------------------------
# Alarm and dashboard channels (no external deps)
# ---------------------------------------------------------------------------

class TestLocalChannels:
    def test_alarm_channel_succeeds(self):
        agent = EmergencyAlertAgent(["alarm"])
        records = agent.evaluate_and_alert(_make_report())
        assert records[0].success is True
        assert records[0].error is None

    def test_dashboard_channel_succeeds(self):
        agent = EmergencyAlertAgent(["dashboard"])
        records = agent.evaluate_and_alert(_make_report())
        assert records[0].success is True
        assert records[0].error is None


# ---------------------------------------------------------------------------
# Never raises
# ---------------------------------------------------------------------------

class TestNeverRaises:
    def test_unknown_channel_does_not_raise(self):
        agent = EmergencyAlertAgent(["nonexistent"])
        records = agent.evaluate_and_alert(_make_report())
        assert len(records) == 1
        assert records[0].success is False
        assert records[0].error is not None

    def test_sms_missing_env_vars_does_not_raise(self):
        agent = EmergencyAlertAgent(["sms"])
        # No env vars set — should fail gracefully
        records = agent.evaluate_and_alert(_make_report())
        assert len(records) == 1
        assert records[0].success is False
        assert records[0].error is not None

    def test_email_missing_env_vars_does_not_raise(self):
        agent = EmergencyAlertAgent(["email"])
        records = agent.evaluate_and_alert(_make_report())
        assert len(records) == 1
        assert records[0].success is False
        assert records[0].error is not None


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------

class TestRetryLogic:
    def test_retries_up_to_3_times_on_failure(self):
        agent = EmergencyAlertAgent(["alarm"])
        call_count = 0

        def failing_dispatch(channel, report):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("simulated failure")

        with patch.object(agent, "_dispatch", side_effect=failing_dispatch):
            with patch("src.alerts.time.sleep"):  # skip actual sleep
                records = agent.evaluate_and_alert(_make_report())

        assert call_count == 3
        assert records[0].success is False

    def test_succeeds_on_second_attempt(self):
        agent = EmergencyAlertAgent(["alarm"])
        call_count = 0

        def flaky_dispatch(channel, report):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise RuntimeError("transient error")

        with patch.object(agent, "_dispatch", side_effect=flaky_dispatch):
            with patch("src.alerts.time.sleep"):
                records = agent.evaluate_and_alert(_make_report())

        assert call_count == 2
        assert records[0].success is True

    def test_error_field_populated_on_exhausted_retries(self):
        agent = EmergencyAlertAgent(["alarm"])

        with patch.object(agent, "_dispatch", side_effect=RuntimeError("boom")):
            with patch("src.alerts.time.sleep"):
                records = agent.evaluate_and_alert(_make_report())

        assert records[0].error == "boom"


# ---------------------------------------------------------------------------
# SMS channel (mocked Twilio)
# ---------------------------------------------------------------------------

class TestSmsChannel:
    def test_sms_dispatched_with_twilio(self, monkeypatch):
        monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "token")
        monkeypatch.setenv("TWILIO_FROM", "+10000000000")
        monkeypatch.setenv("TWILIO_TO", "+19999999999")

        mock_client = MagicMock()
        with patch("src.alerts.EmergencyAlertAgent._send_sms") as mock_sms:
            agent = EmergencyAlertAgent(["sms"])
            records = agent.evaluate_and_alert(_make_report())

        mock_sms.assert_called_once()
        assert records[0].channel == "sms"

    def test_sms_uses_twilio_client_with_env_credentials(self, monkeypatch):
        """Verify Twilio Client is constructed with env var credentials and
        messages.create is called with the report's alert_message."""
        import sys
        monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest123")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "authtoken456")
        monkeypatch.setenv("TWILIO_FROM", "+10000000000")
        monkeypatch.setenv("TWILIO_TO", "+19999999999")

        # twilio is not installed; inject a fake module so the local import works
        mock_client_instance = MagicMock()
        mock_twilio_rest = MagicMock()
        mock_twilio_rest.Client = MagicMock(return_value=mock_client_instance)
        mock_twilio = MagicMock()
        mock_twilio.rest = mock_twilio_rest
        monkeypatch.setitem(sys.modules, "twilio", mock_twilio)
        monkeypatch.setitem(sys.modules, "twilio.rest", mock_twilio_rest)

        agent = EmergencyAlertAgent(["sms"])
        report = _make_report()
        records = agent.evaluate_and_alert(report)

        mock_twilio_rest.Client.assert_called_once_with("ACtest123", "authtoken456")
        mock_client_instance.messages.create.assert_called_once_with(
            body=report.alert_message,
            from_="+10000000000",
            to="+19999999999",
        )
        assert records[0].success is True
        assert records[0].channel == "sms"

    def test_sms_failure_captured_in_record(self, monkeypatch):
        """If Twilio raises, the error is captured and success=False."""
        import sys
        monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "token")
        monkeypatch.setenv("TWILIO_FROM", "+10000000000")
        monkeypatch.setenv("TWILIO_TO", "+19999999999")

        mock_client_instance = MagicMock()
        mock_client_instance.messages.create.side_effect = RuntimeError("Twilio API error")
        mock_twilio_rest = MagicMock()
        mock_twilio_rest.Client = MagicMock(return_value=mock_client_instance)
        mock_twilio = MagicMock()
        mock_twilio.rest = mock_twilio_rest
        monkeypatch.setitem(sys.modules, "twilio", mock_twilio)
        monkeypatch.setitem(sys.modules, "twilio.rest", mock_twilio_rest)

        with patch("src.alerts.time.sleep"):
            agent = EmergencyAlertAgent(["sms"])
            records = agent.evaluate_and_alert(_make_report())

        assert records[0].success is False
        assert "Twilio API error" in records[0].error


# ---------------------------------------------------------------------------
# Email channel (mocked SMTP)
# ---------------------------------------------------------------------------

class TestEmailChannel:
    def test_email_dispatched_via_smtp(self, monkeypatch):
        monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
        monkeypatch.setenv("SMTP_PORT", "587")
        monkeypatch.setenv("SMTP_USER", "user@example.com")
        monkeypatch.setenv("SMTP_PASSWORD", "secret")
        monkeypatch.setenv("ALERT_EMAIL_TO", "alert@example.com")

        with patch("src.alerts.EmergencyAlertAgent._send_email") as mock_email:
            agent = EmergencyAlertAgent(["email"])
            records = agent.evaluate_and_alert(_make_report())

        mock_email.assert_called_once()
        assert records[0].channel == "email"

    def test_email_uses_smtp_with_env_credentials(self, monkeypatch):
        """Verify smtplib.SMTP is used with env var credentials and sendmail is called."""
        monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
        monkeypatch.setenv("SMTP_PORT", "587")
        monkeypatch.setenv("SMTP_USER", "user@example.com")
        monkeypatch.setenv("SMTP_PASSWORD", "secret")
        monkeypatch.setenv("ALERT_EMAIL_TO", "alert@example.com")

        mock_smtp_instance = MagicMock()
        mock_smtp_instance.__enter__ = MagicMock(return_value=mock_smtp_instance)
        mock_smtp_instance.__exit__ = MagicMock(return_value=False)

        with patch("src.alerts.smtplib.SMTP", return_value=mock_smtp_instance) as mock_smtp_cls:
            agent = EmergencyAlertAgent(["email"])
            records = agent.evaluate_and_alert(_make_report())

        mock_smtp_cls.assert_called_once_with("smtp.example.com", 587)
        mock_smtp_instance.starttls.assert_called_once()
        mock_smtp_instance.login.assert_called_once_with("user@example.com", "secret")
        mock_smtp_instance.sendmail.assert_called_once()
        assert records[0].success is True
        assert records[0].channel == "email"

    def test_email_failure_captured_in_record(self, monkeypatch):
        """If SMTP raises, the error is captured and success=False."""
        monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
        monkeypatch.setenv("SMTP_PORT", "587")
        monkeypatch.setenv("SMTP_USER", "user@example.com")
        monkeypatch.setenv("SMTP_PASSWORD", "secret")
        monkeypatch.setenv("ALERT_EMAIL_TO", "alert@example.com")

        with patch("src.alerts.smtplib.SMTP", side_effect=ConnectionRefusedError("SMTP unreachable")):
            with patch("src.alerts.time.sleep"):
                agent = EmergencyAlertAgent(["email"])
                records = agent.evaluate_and_alert(_make_report())

        assert records[0].success is False
        assert "SMTP unreachable" in records[0].error


# ---------------------------------------------------------------------------
# All-channels-fail scenario
# ---------------------------------------------------------------------------

class TestAllChannelsFail:
    def test_all_channels_fail_populates_error_fields(self):
        """When every channel dispatch fails, all records have success=False
        and non-empty error fields."""
        channels = ["sms", "email", "alarm", "dashboard"]
        agent = EmergencyAlertAgent(channels)

        with patch.object(agent, "_dispatch", side_effect=RuntimeError("network down")):
            with patch("src.alerts.time.sleep"):
                records = agent.evaluate_and_alert(_make_report())

        assert len(records) == 4
        for rec in records:
            assert rec.success is False
            assert rec.error is not None
            assert len(rec.error) > 0

    def test_all_channels_fail_dashboard_is_last_and_also_fails(self):
        """Dashboard channel is last even when all channels fail."""
        channels = ["dashboard", "sms", "alarm"]
        agent = EmergencyAlertAgent(channels)

        with patch.object(agent, "_dispatch", side_effect=RuntimeError("all down")):
            with patch("src.alerts.time.sleep"):
                records = agent.evaluate_and_alert(_make_report())

        assert records[-1].channel == "dashboard"
        assert all(r.success is False for r in records)

    def test_partial_failure_error_fields_only_on_failed_channels(self):
        """Only failed channels have error populated; successful ones have error=None."""
        agent = EmergencyAlertAgent(["alarm", "dashboard"])
        call_count = 0

        def selective_fail(channel, report):
            nonlocal call_count
            call_count += 1
            if channel == "alarm":
                raise RuntimeError("alarm hardware fault")
            # dashboard succeeds

        with patch.object(agent, "_dispatch", side_effect=selective_fail):
            with patch("src.alerts.time.sleep"):
                records = agent.evaluate_and_alert(_make_report())

        alarm_rec = next(r for r in records if r.channel == "alarm")
        dash_rec = next(r for r in records if r.channel == "dashboard")

        assert alarm_rec.success is False
        assert alarm_rec.error == "alarm hardware fault"
        assert dash_rec.success is True
        assert dash_rec.error is None


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------

_VALID_CHANNELS = ["sms", "email", "alarm", "dashboard"]

_risk_level_strategy = st.sampled_from(list(RiskLevel))
_density_level_strategy = st.sampled_from(list(DensityLevel))
_panic_status_strategy = st.sampled_from(list(PanicStatus))

_density_result_strategy = st.builds(
    DensityResult,
    person_count=st.integers(min_value=0, max_value=1000),
    density_per_m2=st.floats(min_value=0.0, max_value=20.0, allow_nan=False),
    level=_density_level_strategy,
    heatmap=st.none(),
)

_panic_result_strategy = st.builds(
    PanicResult,
    status=_panic_status_strategy,
    motion_magnitude_mean=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
    motion_direction_variance=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
    fall_detected=st.booleans(),
)

_risk_report_strategy = st.builds(
    RiskReport,
    timestamp=st.just(datetime.now(tz=timezone.utc)),
    camera_id=st.text(min_size=1, max_size=20),
    risk_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    risk_level=_risk_level_strategy,
    density=_density_result_strategy,
    panic=_panic_result_strategy,
    alert_message=st.text(min_size=1, max_size=200),
    data_quality=st.sampled_from(list(DataQuality)),
)

_channel_list_strategy = st.lists(
    st.sampled_from(_VALID_CHANNELS),
    min_size=1,
    max_size=5,
    unique=True,
)


class TestPropertyNoUnhandledExceptions:
    """Property 5: Alert agent never raises — all errors captured in records.

    **Validates: Requirements 6.6**
    """

    @given(report=st.builds(
        RiskReport,
        timestamp=st.just(datetime.now(tz=timezone.utc)),
        camera_id=st.one_of(st.text(), st.just("")),
        risk_score=st.one_of(
            st.floats(allow_nan=True, allow_infinity=True),
            st.just(float("inf")),
            st.just(float("-inf")),
            st.just(float("nan")),
        ),
        risk_level=st.sampled_from(list(RiskLevel)),
        density=_density_result_strategy,
        panic=_panic_result_strategy,
        alert_message=st.one_of(st.text(), st.just("")),
        data_quality=st.sampled_from(list(DataQuality)),
    ))
    @settings(max_examples=100)
    def test_evaluate_and_alert_never_raises(self, report: RiskReport) -> None:
        """For any RiskReport (including edge-case data), evaluate_and_alert must
        not raise an exception and every AlertRecord must have a non-null sent_at."""
        agent = EmergencyAlertAgent(["alarm", "dashboard"])
        records = agent.evaluate_and_alert(report)
        for rec in records:
            assert rec.sent_at is not None


class TestPropertyAlertChannelCoverage:
    """Property 9: Alert channel coverage is complete.

    **Validates: Requirements 6.2, 6.3**
    """

    @given(channels=_channel_list_strategy, report=_risk_report_strategy)
    @settings(max_examples=100)
    def test_one_record_per_channel(self, channels: list[str], report: RiskReport) -> None:
        """For any channel list of size 1–5, evaluate_and_alert returns exactly
        len(channels) AlertRecords — one per channel — regardless of success/failure."""
        agent = EmergencyAlertAgent(channels)
        # Patch _dispatch to avoid real network calls and retry delays
        with patch.object(agent, "_dispatch"):
            records = agent.evaluate_and_alert(report)
        assert len(records) == len(channels)
