"""Phase 5 tests: automatic authority notifications, SMTP retries, simulated mode, and deduplication."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import Detection
from app.database.models import IncidentStatus, VerificationOutcome
from app.database.session import create_db_engine, create_session_factory, init_db
from app.services.camera_manager import CameraManager
from app.services.incident_service import IncidentService
from app.services.notification_service import NotificationService


def _make_env(
    tmp_path: Path,
    *,
    notification_mode: str = "auto",
    smtp_host: str = "",
    smtp_from: str = "",
    smtp_transport=None,
    max_retries: int = 3,
):
    db_path = tmp_path / "phase5.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        notification_mode=notification_mode,
        smtp_host=smtp_host,
        smtp_from_email=smtp_from,
        authority_emails="authority@city.gov, sanitation@city.gov",
        notification_max_retries=max_retries,
        notification_retry_delay_seconds=0.0,
        notification_cooldown_seconds=1800.0,
    )
    settings.ensure_directories()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    notif_svc = NotificationService(
        session_factory=session_factory,
        settings=settings,
        smtp_transport=smtp_transport,
        sleep_fn=lambda _s: None,
    )
    cam_mgr = CameraManager(session_factory=session_factory, settings=settings)
    inc_svc = IncidentService(
        session_factory=session_factory,
        settings=settings,
        on_incident_created=notif_svc.notify_new_incident,
    )
    return settings, engine, notif_svc, cam_mgr, inc_svc


def test_simulated_notification_mode_and_duplicate_prevention(tmp_path: Path) -> None:
    _settings, engine, notif_svc, cam_mgr, inc_svc = _make_env(tmp_path, notification_mode="auto")
    try:
        cam_mgr.register_camera("cam-01", "Market Gate", "rtsp://u:p@10.0.0.1/live", "Market Gate")
        pkt = FramePacket(
            camera_id="cam-01",
            frame=np.full((480, 640, 3), 100, dtype=np.uint8),
            captured_at=datetime.now(timezone.utc),
            source_type=SourceType.RTSP,
            is_simulated=False,
            width=640,
            height=480,
            frame_index=1,
        )
        res = inc_svc.record_detections(
            packet=pkt,
            camera_location="Market Gate",
            detections=[
                Detection(
                    category="street_litter",
                    confidence=0.86,
                    bbox=(20, 30, 120, 130),
                    label="litter",
                    severity="medium",
                )
            ],
        )
        assert res[0].created is True
        incident = res[0].incident
        # Hook sent simulated alert and transitioned incident New -> Reported
        assert incident["status"] == IncidentStatus.REPORTED.value

        history = notif_svc.list_notifications(incident_id=incident["id"])
        assert len(history) == 1
        assert history[0]["delivery_status"] == "simulated"
        assert history[0]["is_simulated"] is True
        assert history[0]["notification_type"] == "new_incident"

        # Calling notify_new_incident again for the same incident is deduplicated
        dup = notif_svc.notify_new_incident(incident)
        assert dup is None
        assert len(notif_svc.list_notifications(incident_id=incident["id"])) == 1
    finally:
        engine.dispose()


def test_smtp_delivery_retries_and_never_falsely_reports_sent(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def flaky_smtp(msg, _settings) -> None:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("SMTP transient timeout")

    settings, engine, notif_svc, cam_mgr, inc_svc = _make_env(
        tmp_path,
        notification_mode="smtp",
        smtp_host="smtp.example.local",
        smtp_from="alerts@cityscan.local",
        smtp_transport=flaky_smtp,
        max_retries=3,
    )
    try:
        cam_mgr.register_camera("cam-01", "Gate", "rtsp://u:p@10.0.0.1/live", "Gate")
        pkt = FramePacket(
            camera_id="cam-01",
            frame=np.full((480, 640, 3), 120, dtype=np.uint8),
            captured_at=datetime.now(timezone.utc),
            source_type=SourceType.RTSP,
            is_simulated=False,
            width=640,
            height=480,
            frame_index=1,
        )
        res = inc_svc.record_detections(
            packet=pkt,
            camera_location="Gate",
            detections=[
                Detection(
                    category="garbage_accumulation",
                    confidence=0.92,
                    bbox=(10, 10, 100, 100),
                    label="garbage_pile",
                    severity="high",
                )
            ],
        )
        inc = res[0].incident
        history = notif_svc.list_notifications(incident_id=inc["id"])
        assert len(history) == 1
        assert history[0]["delivery_status"] == "sent"
        assert history[0]["is_simulated"] is False
        assert history[0]["attempts"] == 3

        # Now force SMTP failure beyond max_retries -> must record "failed", never "sent"
        def always_fail(_msg, _settings) -> None:
            raise ConnectionRefusedError("SMTP server down")

        notif_svc._smtp_transport = always_fail
        ver = {
            "id": "ver-123",
            "outcome": VerificationOutcome.STILL_PRESENT.value,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "frames_checked": 3,
            "notes": "Issue remains",
            "evidence_path": inc["evidence_path"],
        }
        failed_record = notif_svc.notify_verification_result(inc, ver)
        assert failed_record is not None
        assert failed_record["delivery_status"] == "failed"
        assert failed_record["attempts"] == 3
        assert "SMTP server down" in (failed_record["last_error"] or "")

        # Retry failed notifications once SMTP recovers
        notif_svc._smtp_transport = lambda _m, _s: None
        retried = notif_svc.retry_failed_notifications()
        assert len(retried) == 1
        assert retried[0]["delivery_status"] == "sent"
    finally:
        engine.dispose()


def test_admin_notification_config_controls_and_camera_offline_dedup(tmp_path: Path) -> None:
    _settings, engine, notif_svc, _cam_mgr, _inc_svc = _make_env(tmp_path, notification_mode="simulated")
    try:
        # Camera offline deduplication
        n1 = notif_svc.notify_camera_offline("cam-02", "Bridge North", "Connection refused")
        n2 = notif_svc.notify_camera_offline("cam-02", "Bridge North", "Connection refused")
        assert n1 is not None and n1["notification_type"] == "camera_offline"
        assert n2 is None

        # Admin disables camera offline alerts and updates recipient
        updated_cfg = notif_svc.update_config(
            {
                "notify_on_camera_offline": False,
                "authority_emails": "ops@city.gov",
            }
        )
        assert updated_cfg["notify_on_camera_offline"] is False
        assert updated_cfg["authority_emails"] == "ops@city.gov"

        n3 = notif_svc.notify_camera_offline("cam-03", "East Gate", "Timeout")
        assert n3 is None
    finally:
        engine.dispose()
