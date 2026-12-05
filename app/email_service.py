"""Email notification service with SMTP support and local outbox fallback."""

import logging
import smtplib
from email.message import EmailMessage

from app.config import Settings
from app.schemas import CustomerEmail

logger = logging.getLogger(__name__)


class EmailService:
    """Sends customer response emails via SMTP or records local simulation when unconfigured."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def send_email(self, customer_email: CustomerEmail) -> str:
        """Send an email to the customer and return a delivery status string."""
        recipient = (customer_email.recipient_email or "").strip()
        if not recipient or "@" not in recipient or recipient == "Not Provided":
            logger.warning("Skipping email send: no valid recipient email (%s)", recipient)
            return "skipped_no_valid_email"

        if not self.settings.send_emails_on_process:
            logger.info("Email sending disabled by config; saved locally for %s", recipient)
            return "disabled_saved_locally"

        if not self.settings.smtp_host:
            logger.info(
                "SMTP_HOST not configured; email for %s saved locally in output/customer_emails/",
                recipient,
            )
            return "simulated_saved_locally"

        msg = EmailMessage()
        msg["Subject"] = customer_email.subject
        msg["From"] = self.settings.smtp_from_email
        msg["To"] = recipient
        msg.set_content(customer_email.body)

        try:
            with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=15) as server:
                if self.settings.smtp_use_tls:
                    server.starttls()
                if self.settings.smtp_username and self.settings.smtp_password:
                    server.login(self.settings.smtp_username, self.settings.smtp_password)
                server.send_message(msg)
            logger.info("Email sent via SMTP to %s", recipient)
            return "sent_smtp"
        except Exception as exc:
            logger.error("Failed to send SMTP email to %s: %s", recipient, exc)
            return f"failed_smtp: {exc}"
