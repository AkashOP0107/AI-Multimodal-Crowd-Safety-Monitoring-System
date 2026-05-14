"""Emergency Alert Agent — dispatches alerts through configured channels."""

import logging
import os
import smtplib
import time
from datetime import datetime, timezone
from email.mime.text import MIMEText
from typing import Optional

from src.models import AlertRecord, RiskReport

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_DELAY = 5  # seconds


class EmergencyAlertAgent:
    """Dispatches emergency alerts through configured channels."""

    def __init__(self, channels: list[str]) -> None:
        # Ensure dashboard is always last; deduplicate while preserving order
        non_dashboard = [c for c in channels if c != "dashboard"]
        has_dashboard = "dashboard" in channels
        self._channels: list[str] = non_dashboard + (["dashboard"] if has_dashboard else [])

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def evaluate_and_alert(self, report: RiskReport) -> list[AlertRecord]:
        """Attempt to dispatch an alert on every configured channel.

        Returns one AlertRecord per channel. Never raises.
        """
        records: list[AlertRecord] = []
        for channel in self._channels:
            record = self._dispatch_with_retry(channel, report)
            records.append(record)
        return records

    # ------------------------------------------------------------------
    # Retry wrapper
    # ------------------------------------------------------------------

    def _dispatch_with_retry(self, channel: str, report: RiskReport) -> AlertRecord:
        last_error: Optional[str] = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                self._dispatch(channel, report)
                return AlertRecord(
                    channel=channel,
                    sent_at=datetime.now(tz=timezone.utc),
                    success=True,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                logger.warning(
                    "Alert channel '%s' failed on attempt %d/%d: %s",
                    channel,
                    attempt,
                    _MAX_RETRIES,
                    last_error,
                )
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_DELAY)

        return AlertRecord(
            channel=channel,
            sent_at=datetime.now(tz=timezone.utc),
            success=False,
            error=last_error,
        )

    # ------------------------------------------------------------------
    # Channel dispatch implementations
    # ------------------------------------------------------------------

    def _dispatch(self, channel: str, report: RiskReport) -> None:
        if channel == "sms":
            self._send_sms(report)
        elif channel == "email":
            self._send_email(report)
        elif channel == "alarm":
            self._trigger_alarm(report)
        elif channel == "dashboard":
            self._push_dashboard(report)
        else:
            raise ValueError(f"Unknown alert channel: {channel!r}")

    def _send_sms(self, report: RiskReport) -> None:
        """Send SMS via Twilio. Credentials sourced from environment variables."""
        from twilio.rest import Client  # type: ignore[import]

        account_sid = os.environ["TWILIO_ACCOUNT_SID"]
        auth_token = os.environ["TWILIO_AUTH_TOKEN"]
        from_number = os.environ["TWILIO_FROM"]
        to_number = os.environ["TWILIO_TO"]

        client = Client(account_sid, auth_token)
        client.messages.create(
            body=report.alert_message,
            from_=from_number,
            to=to_number,
        )
        logger.info("SMS alert sent for camera %s", report.camera_id)

    def _send_email(self, report: RiskReport) -> None:
        """Send email alert via SMTP. Credentials sourced from environment variables."""
        smtp_host = os.environ["SMTP_HOST"]
        smtp_port = int(os.environ["SMTP_PORT"])
        smtp_user = os.environ["SMTP_USER"]
        smtp_password = os.environ["SMTP_PASSWORD"]
        alert_to = os.environ["ALERT_EMAIL_TO"]

        msg = MIMEText(report.alert_message)
        msg["Subject"] = f"[ALERT] {report.risk_level.value.upper()} — Camera {report.camera_id}"
        msg["From"] = smtp_user
        msg["To"] = alert_to

        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.sendmail(smtp_user, [alert_to], msg.as_string())

        logger.info("Email alert sent for camera %s", report.camera_id)

    def _trigger_alarm(self, report: RiskReport) -> None:
        """Simulate a physical alarm trigger by logging a critical message."""
        logger.critical(
            "ALARM TRIGGERED — camera=%s risk_level=%s risk_score=%.2f message=%s",
            report.camera_id,
            report.risk_level.value,
            report.risk_score,
            report.alert_message,
        )

    def _push_dashboard(self, report: RiskReport) -> None:
        """Simulate a dashboard push notification by logging an info message."""
        logger.info(
            "DASHBOARD ALERT — camera=%s risk_level=%s risk_score=%.2f",
            report.camera_id,
            report.risk_level.value,
            report.risk_score,
        )
