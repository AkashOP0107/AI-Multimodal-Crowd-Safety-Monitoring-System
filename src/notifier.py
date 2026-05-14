"""
LLM-powered notification sender.

Sends the GPT-4o generated safety analysis via SMS (Twilio) and/or email
directly to user-supplied contact details — no env vars required for
recipient info since it comes from the UI.

Credentials still sourced from env vars:
  SMS:   TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM
  Email: SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD
"""

import logging
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

logger = logging.getLogger(__name__)


def send_sms_alert(to_number: str, message: str) -> tuple[bool, str]:
    """
    Send an SMS via Twilio to the given number.

    Args:
        to_number: Recipient phone number in E.164 format (e.g. +919876543210)
        message:   Text body to send (truncated to 1600 chars for SMS)

    Returns:
        (success: bool, error_message: str)
    """
    try:
        from twilio.rest import Client  # type: ignore

        account_sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
        auth_token = os.environ.get("TWILIO_AUTH_TOKEN", "")
        from_number = os.environ.get("TWILIO_FROM", "")

        if not all([account_sid, auth_token, from_number]):
            return False, "Twilio credentials not set (TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM)"

        client = Client(account_sid, auth_token)
        client.messages.create(
            body=message[:1600],
            from_=from_number,
            to=to_number,
        )
        logger.info("SMS sent to %s", to_number)
        return True, ""

    except ImportError:
        return False, "twilio package not installed. Run: pip install twilio"
    except Exception as exc:
        logger.error("SMS send failed: %s", exc)
        return False, str(exc)


def send_email_alert(
    to_email: str,
    subject: str,
    body: str,
) -> tuple[bool, str]:
    """
    Send an email via SMTP.

    Args:
        to_email: Recipient email address
        subject:  Email subject line
        body:     Plain text or HTML body

    Returns:
        (success: bool, error_message: str)
    """
    try:
        smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
        smtp_port = int(os.environ.get("SMTP_PORT", "587"))
        smtp_user = os.environ.get("SMTP_USER", "")
        smtp_password = os.environ.get("SMTP_PASSWORD", "")

        if not all([smtp_user, smtp_password]):
            return False, "Email credentials not set (SMTP_USER, SMTP_PASSWORD)"

        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = smtp_user
        msg["To"] = to_email

        # Plain text part
        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.ehlo()
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.sendmail(smtp_user, [to_email], msg.as_string())

        logger.info("Email sent to %s", to_email)
        return True, ""

    except Exception as exc:
        logger.error("Email send failed: %s", exc)
        return False, str(exc)
