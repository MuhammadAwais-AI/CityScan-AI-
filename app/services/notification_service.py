"""Automatic authority notification service with SMTP delivery, simulated mode, and retries."""

from __future__ import annotations

import logging
import smtplib
import threading
import time
import uuid
from collections.abc import Callable
from datetime import timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.database.models import (
    Camera,
    Incident,
    IncidentStatus,
    Notification,
    NotificationConfig,
    Verification,
    VerificationOutcome,
    ensure_utc,
    utc_now,
)
from app.database.session import session_scope

logger = logging.getLogger("cityscan.services.notification_service")

SMTPTransport = Callable[[EmailMessage, Settings], None]


def default_smtp_transport(message: EmailMessage, settings: Settings) -> None:
    """Send an email message via configured SMTP server with optional STARTTLS."""
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as server:
        if settings.smtp_use_tls:
            server.starttls()
        if settings.smtp_username and settings.smtp_password:
            server.login(settings.smtp_username, settings.smtp_password)
        server.send_message(message)


class NotificationService:
    """Manages authority alerts, deduplication, retries, and admin notification config."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings | None = None,
        smtp_transport: SMTPTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings or get_settings()
        self._smtp_transport = smtp_transport or default_smtp_transport
        self._sleep = sleep_fn
        self._lock = threading.RLock()
        self._ensure_config_row()

    def _ensure_config_row(self) -> None:
        with session_scope(self._session_factory) as session:
            cfg = session.get(NotificationConfig, 1)
            if cfg is None:
                session.add(
                    NotificationConfig(
                        id=1,
                        enabled=self._settings.notifications_enabled,
                        mode=self._settings.notification_mode,
                        authority_emails=self._settings.authority_emails,
                    )
                )

    def get_config(self) -> dict[str, Any]:
        """Return the active administrator notification configuration."""
        self._ensure_config_row()
        with session_scope(self._session_factory) as session:
            cfg = session.get(NotificationConfig, 1)
            assert cfg is not None
            data = cfg.to_dict()
            data["smtp_configured"] = self._smtp_credentials_available()
            return data

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Update administrator notification settings in SQLite."""
        self._ensure_config_row()
        allowed_fields = {
            "enabled",
            "mode",
            "authority_emails",
            "notify_on_new_incident",
            "notify_on_unresolved",
            "notify_on_resolved",
            "notify_on_camera_offline",
            "notify_on_verification_failure",
        }
        with session_scope(self._session_factory) as session:
            cfg = session.get(NotificationConfig, 1)
            assert cfg is not None
            for key, value in updates.items():
                if key in allowed_fields and value is not None:
                    if key == "mode" and value not in ("auto", "smtp", "simulated"):
                        raise ValueError(f"Unsupported notification mode: {value!r}")
                    setattr(cfg, key, value)
            session.flush()
            data = cfg.to_dict()
            data["smtp_configured"] = self._smtp_credentials_available()
            return data

    def notify_new_incident(self, incident: dict[str, Any]) -> dict[str, Any] | None:
        """Send an initial alert for a newly detected incident."""
        cfg = self.get_config()
        if not cfg["enabled"] or not cfg["notify_on_new_incident"]:
            return None

        inc_id = str(incident["id"])
        sim_tag = " [SIMULATED FEED]" if incident.get("is_simulated") else ""
        prio_tag = " [HIGH PRIORITY]" if str(incident.get("severity", "")).lower() in ("high", "critical") else ""
        subject = (
            f"[CityScan AI]{prio_tag}{sim_tag} New Incident: {incident['category']} "
            f"at {incident['location']} ({inc_id})"
        )
        body = (
            f"Incident ID: {inc_id}\n"
            f"Camera ID: {incident['camera_id']}\n"
            f"Location: {incident['location']}\n"
            f"Category: {incident['category']}\n"
            f"Severity: {incident['severity']}\n"
            f"Confidence: {float(incident['confidence']):.2f}\n"
            f"Detected At (UTC): {incident['created_at']}\n"
            f"24h Verification Due (UTC): {incident['verification_due_at']}\n"
            f"Evidence Image: {incident['evidence_path']}\n"
            f"Simulated Source: {bool(incident.get('is_simulated'))}\n"
        )
        return self._dispatch(
            notification_type="new_incident",
            subject=subject,
            body=body,
            incident_id=inc_id,
            camera_id=str(incident["camera_id"]),
            evidence_path=str(incident.get("annotated_evidence_path") or incident["evidence_path"]),
            deduplicate_by_incident=True,
        )

    def notify_incident_assigned(
        self,
        incident: dict[str, Any],
        assigned_to: str | None,
    ) -> dict[str, Any] | None:
        """Notify authorities / assigned officer when an incident is assigned."""
        cfg = self.get_config()
        if not cfg["enabled"] or not assigned_to:
            return None
        inc_id = str(incident["id"])
        subject = f"[CityScan AI] Incident Assigned ({assigned_to}): {incident['category']} ({inc_id})"
        body = (
            f"Incident ID: {inc_id}\n"
            f"Assigned Officer / Team: {assigned_to}\n"
            f"Camera ID: {incident['camera_id']}\n"
            f"Location: {incident['location']}\n"
            f"Category: {incident['category']}\n"
            f"Severity: {incident['severity']}\n"
            f"Status: {incident['status']}\n"
            f"24h Verification Due (UTC): {incident['verification_due_at']}\n"
        )
        return self._dispatch(
            notification_type=f"incident_assigned:{assigned_to}",
            subject=subject,
            body=body,
            incident_id=inc_id,
            camera_id=str(incident["camera_id"]),
            evidence_path=str(incident.get("annotated_evidence_path") or incident.get("evidence_path") or ""),
            deduplicate_by_incident=False,
            deduplicate_cooldown_seconds=self._settings.notification_cooldown_seconds,
        )

    def generate_digest_report(self, period: str = "daily") -> dict[str, Any]:
        """Compile a structured daily (24h) or weekly (7d) cleanliness & verification report."""
        normalized = (period or "daily").strip().lower()
        days = 7 if normalized == "weekly" else 1
        now = utc_now()
        cutoff = now - timedelta(days=days)

        with session_scope(self._session_factory) as session:
            incidents = session.scalars(select(Incident)).all()
            cameras = session.scalars(select(Camera)).all()
            verifications = session.scalars(select(Verification)).all()

        recent_inc = [i for i in incidents if ensure_utc(i.created_at) >= cutoff]
        recent_ver = [v for v in verifications if ensure_utc(v.checked_at) >= cutoff]

        by_cat: dict[str, int] = {}
        for inc in recent_inc:
            by_cat[inc.category] = by_cat.get(inc.category, 0) + 1

        resolved_count = sum(1 for i in recent_inc if i.status == IncidentStatus.RESOLVED.value)
        open_count = sum(1 for i in incidents if i.status != IncidentStatus.RESOLVED.value)
        high_priority = sum(1 for i in recent_inc if str(i.severity).lower() in ("high", "critical"))

        return {
            "period": "weekly" if days == 7 else "daily",
            "window_days": days,
            "generated_at_utc": now.isoformat(),
            "cameras_total": len(cameras),
            "incidents_created": len(recent_inc),
            "incidents_resolved_in_window": resolved_count,
            "open_incidents_total": open_count,
            "high_priority_in_window": high_priority,
            "verifications_executed": len(recent_ver),
            "by_category": by_cat,
        }

    def notify_verification_result(
        self,
        incident: dict[str, Any],
        verification: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Send 24-hour verification report, unresolved alert, or resolution notice."""
        cfg = self.get_config()
        if not cfg["enabled"]:
            return None

        outcome = str(verification["outcome"])
        inc_id = str(incident["id"])

        if outcome == VerificationOutcome.APPARENTLY_RESOLVED.value:
            if not cfg["notify_on_resolved"]:
                return None
            notif_type = "incident_resolved"
            title = "24h Verification: Apparently Resolved"
        elif outcome == VerificationOutcome.STILL_PRESENT.value:
            if not cfg["notify_on_unresolved"]:
                return None
            notif_type = "unresolved_followup"
            title = "24h Verification ALERT: Issue Still Present"
        elif outcome in (
            VerificationOutcome.CAMERA_UNAVAILABLE.value,
            VerificationOutcome.UNVERIFIED.value,
            VerificationOutcome.UNCERTAIN.value,
        ):
            if not cfg["notify_on_verification_failure"]:
                return None
            notif_type = "verification_failure"
            title = f"24h Verification Notice: {outcome.replace('_', ' ').title()}"
        else:
            notif_type = "verification_report"
            title = f"24h Verification Report: {outcome}"

        subject = f"[CityScan AI] {title} - {incident['location']} ({inc_id})"
        body = (
            f"Incident ID: {inc_id}\n"
            f"Camera ID: {incident['camera_id']}\n"
            f"Location: {incident['location']}\n"
            f"Category: {incident['category']}\n"
            f"Incident Status: {incident['status']}\n"
            f"Verification Outcome: {outcome}\n"
            f"Checked At (UTC): {verification['checked_at']}\n"
            f"Frames Checked: {verification['frames_checked']}\n"
            f"Notes: {verification.get('notes') or 'N/A'}\n"
            f"Original Evidence: {incident['evidence_path']}\n"
            f"Verification Evidence: {verification.get('evidence_path') or 'Unavailable'}\n"
        )
        return self._dispatch(
            notification_type=notif_type,
            subject=subject,
            body=body,
            incident_id=inc_id,
            camera_id=str(incident["camera_id"]),
            evidence_path=verification.get("evidence_path"),
            deduplicate_cooldown_seconds=60.0,
        )

    def notify_camera_offline(
        self,
        camera_id: str,
        location: str,
        error_message: str,
    ) -> dict[str, Any] | None:
        """Send a deduplicated alert when a monitored camera goes offline."""
        cfg = self.get_config()
        if not cfg["enabled"] or not cfg["notify_on_camera_offline"]:
            return None

        subject = f"[CityScan AI] Camera Offline Alert: {camera_id} ({location})"
        body = (
            f"Camera ID: {camera_id}\n"
            f"Location: {location}\n"
            f"Status: offline\n"
            f"Detected At (UTC): {utc_now().isoformat()}\n"
            f"Error: {error_message}\n"
        )
        return self._dispatch(
            notification_type="camera_offline",
            subject=subject,
            body=body,
            incident_id=None,
            camera_id=camera_id,
            evidence_path=None,
            deduplicate_cooldown_seconds=self._settings.notification_cooldown_seconds,
        )

    def retry_failed_notifications(self) -> list[dict[str, Any]]:
        """Re-attempt previously failed notifications."""
        with session_scope(self._session_factory) as session:
            failed = session.scalars(
                select(Notification).where(Notification.delivery_status == "failed")
            ).all()
            failed_dicts = [n.to_dict() for n in failed]

        results: list[dict[str, Any]] = []
        for item in failed_dicts:
            updated = self._attempt_existing_notification(str(item["id"]))
            if updated is not None:
                results.append(updated)
        return results

    def list_notifications(
        self,
        incident_id: str | None = None,
        delivery_status: str | None = None,
    ) -> list[dict[str, Any]]:
        with session_scope(self._session_factory) as session:
            stmt = select(Notification).order_by(Notification.sent_at.desc())
            if incident_id is not None:
                stmt = stmt.where(Notification.incident_id == incident_id)
            if delivery_status is not None:
                stmt = stmt.where(Notification.delivery_status == delivery_status)
            return [n.to_dict() for n in session.scalars(stmt).all()]

    def _smtp_credentials_available(self) -> bool:
        return bool(
            self._settings.smtp_host.strip()
            and self._settings.smtp_from_email.strip()
            and self._get_recipients(self._settings.authority_emails)
        )

    @staticmethod
    def _get_recipients(raw_emails: str) -> list[str]:
        return [email.strip() for email in (raw_emails or "").split(",") if email.strip()]

    def _is_duplicate(
        self,
        *,
        notification_type: str,
        incident_id: str | None,
        camera_id: str | None,
        deduplicate_by_incident: bool,
        deduplicate_cooldown_seconds: float | None,
    ) -> bool:
        now = utc_now()
        with session_scope(self._session_factory) as session:
            stmt = select(Notification).where(
                Notification.notification_type == notification_type,
                Notification.delivery_status.in_(("sent", "simulated")),
            )
            if incident_id is not None:
                stmt = stmt.where(Notification.incident_id == incident_id)
            elif camera_id is not None:
                stmt = stmt.where(Notification.camera_id == camera_id)

            existing = session.scalars(stmt.order_by(Notification.sent_at.desc())).first()
            if existing is None:
                return False
            if deduplicate_by_incident:
                return True
            if deduplicate_cooldown_seconds is not None:
                elapsed = (now - ensure_utc(existing.sent_at)).total_seconds()
                return elapsed < deduplicate_cooldown_seconds
        return False

    def _dispatch(
        self,
        *,
        notification_type: str,
        subject: str,
        body: str,
        incident_id: str | None,
        camera_id: str | None,
        evidence_path: str | None,
        deduplicate_by_incident: bool = False,
        deduplicate_cooldown_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            if self._is_duplicate(
                notification_type=notification_type,
                incident_id=incident_id,
                camera_id=camera_id,
                deduplicate_by_incident=deduplicate_by_incident,
                deduplicate_cooldown_seconds=deduplicate_cooldown_seconds,
            ):
                logger.info(
                    "Duplicate notification suppressed: type=%s incident=%s camera=%s",
                    notification_type,
                    incident_id,
                    camera_id,
                )
                return None

            cfg = self.get_config()
            recipients = self._get_recipients(str(cfg["authority_emails"]))
            recipient_str = ", ".join(recipients) or "unconfigured"
            mode = str(cfg["mode"])

            use_smtp = False
            if mode == "smtp":
                use_smtp = True
            elif mode == "auto":
                use_smtp = self._smtp_credentials_available()

            notif_id = f"ntf-{uuid.uuid4().hex[:12]}"
            if not use_smtp:
                # Safe simulated mode: clearly labeled, never claims real email delivery
                with session_scope(self._session_factory) as session:
                    record = Notification(
                        id=notif_id,
                        incident_id=incident_id,
                        camera_id=camera_id,
                        notification_type=notification_type,
                        recipient=recipient_str,
                        subject=subject,
                        body=body,
                        sent_at=utc_now(),
                        delivery_status="simulated",
                        attempts=1,
                        last_error=None,
                        is_simulated=True,
                    )
                    session.add(record)
                    session.flush()
                    data = record.to_dict()
                logger.info(
                    "SIMULATED NOTIFICATION [%s] id=%s to=%s subject=%r",
                    notification_type,
                    notif_id,
                    recipient_str,
                    subject,
                )
                return data

            return self._send_smtp_with_retries(
                notif_id=notif_id,
                notification_type=notification_type,
                recipients=recipients,
                recipient_str=recipient_str,
                subject=subject,
                body=body,
                incident_id=incident_id,
                camera_id=camera_id,
                evidence_path=evidence_path,
            )

    def _send_smtp_with_retries(
        self,
        *,
        notif_id: str,
        notification_type: str,
        recipients: list[str],
        recipient_str: str,
        subject: str,
        body: str,
        incident_id: str | None,
        camera_id: str | None,
        evidence_path: str | None,
    ) -> dict[str, Any]:
        max_retries = max(1, self._settings.notification_max_retries)
        attempts = 0
        last_error: str | None = None
        delivered = False

        if not self._settings.smtp_host.strip() or not self._settings.smtp_from_email.strip() or not recipients:
            last_error = "SMTP credentials or recipients are missing."
            attempts = 1
        else:
            msg = self._build_email_message(
                subject=subject,
                body=body,
                recipients=recipients,
                evidence_path=evidence_path,
            )
            for attempt in range(1, max_retries + 1):
                attempts = attempt
                try:
                    self._smtp_transport(msg, self._settings)
                    delivered = True
                    last_error = None
                    break
                except Exception as exc:
                    last_error = str(exc)
                    logger.warning(
                        "SMTP notification attempt %d/%d failed for %s: %s",
                        attempt,
                        max_retries,
                        notif_id,
                        last_error,
                    )
                    if attempt < max_retries and self._settings.notification_retry_delay_seconds > 0:
                        self._sleep(self._settings.notification_retry_delay_seconds)

        status = "sent" if delivered else "failed"
        with session_scope(self._session_factory) as session:
            record = Notification(
                id=notif_id,
                incident_id=incident_id,
                camera_id=camera_id,
                notification_type=notification_type,
                recipient=recipient_str,
                subject=subject,
                body=body,
                sent_at=utc_now(),
                delivery_status=status,
                attempts=attempts,
                last_error=last_error,
                is_simulated=False,
            )
            session.add(record)
            session.flush()
            data = record.to_dict()

        if delivered:
            logger.info("SMTP notification sent id=%s type=%s to=%s", notif_id, notification_type, recipient_str)
        else:
            logger.error("SMTP notification FAILED id=%s after %d attempt(s): %s", notif_id, attempts, last_error)
        return data

    def _attempt_existing_notification(self, notif_id: str) -> dict[str, Any] | None:
        with session_scope(self._session_factory) as session:
            record = session.get(Notification, notif_id)
            if record is None:
                return None
            recipients = self._get_recipients(record.recipient)
            if not self._settings.smtp_host.strip() or not self._settings.smtp_from_email.strip() or not recipients:
                record.attempts += 1
                record.last_error = "SMTP credentials or recipients are missing."
                session.flush()
                return record.to_dict()
            msg = self._build_email_message(
                subject=record.subject,
                body=record.body,
                recipients=recipients,
                evidence_path=None,
            )
            record.attempts += 1
            try:
                self._smtp_transport(msg, self._settings)
                record.delivery_status = "sent"
                record.last_error = None
                record.sent_at = utc_now()
            except Exception as exc:
                record.delivery_status = "failed"
                record.last_error = str(exc)
            session.flush()
            return record.to_dict()

    def mark_read(self, notification_id: str, is_read: bool = True) -> dict[str, Any] | None:
        """Mark an in-app notification as read or unread."""
        with session_scope(self._session_factory) as session:
            record = session.get(Notification, notification_id)
            if record is None:
                return None
            record.is_read = bool(is_read)
            record.read_at = utc_now() if is_read else None
            session.flush()
            return record.to_dict()

    def mark_all_read(self) -> int:
        """Mark all unread notifications as read; return count updated."""
        now = utc_now()
        with session_scope(self._session_factory) as session:
            rows = session.scalars(select(Notification).where(Notification.is_read.is_(False))).all()
            for row in rows:
                row.is_read = True
                row.read_at = now
            session.flush()
            return len(rows)

    def _build_email_message(
        self,
        *,
        subject: str,
        body: str,
        recipients: list[str],
        evidence_path: str | None,
    ) -> EmailMessage:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self._settings.smtp_from_email
        msg["To"] = ", ".join(recipients)
        msg.set_content(body)

        if evidence_path:
            img_file = Path(evidence_path)
            if img_file.is_file():
                msg.add_attachment(
                    img_file.read_bytes(),
                    maintype="image",
                    subtype="jpeg",
                    filename=img_file.name,
                )
        return msg
