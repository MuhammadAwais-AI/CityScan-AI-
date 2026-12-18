"""Phase 4 tests: incident lifecycle, persistent 24h scheduling, overdue recovery, and verification."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import BaseDetector, Detection, UnconfiguredModelDetector
from app.database.models import Incident, IncidentStatus, ScheduledJob, VerificationOutcome, ensure_utc
from app.database.session import create_db_engine, create_session_factory, init_db, session_scope
from app.services.camera_manager import CameraManager
from app.services.incident_service import IncidentService
from app.services.verification_service import VerificationScheduler, VerificationService


class _ToggleCapture:
    def __init__(self, opened: bool = True, frame: np.ndarray | None = None) -> None:
        self._opened = opened
        self._frame = frame
        self.released = False

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def read(self):
        if not self.isOpened() or self._frame is None:
            return False, None
        return True, self._frame.copy()

    def set(self, _prop, _val) -> bool:
        return False

    def release(self) -> None:
        self.released = True
        self._opened = False


class _ConfigurableDetector(BaseDetector):
    def __init__(self, detections_fn, ready: bool = True) -> None:
        self._detections_fn = detections_fn
        self._ready = ready

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def model_name(self) -> str:
        return "test-phase4"

    def detect(self, frame_packet: FramePacket) -> list[Detection]:
        return self._detections_fn(frame_packet)


def _clear_textured_frame(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(50, 210, size=(480, 640, 3), dtype=np.uint8)


def _build_env(
    tmp_path: Path,
    capture_factory=None,
    max_retries: int = 3,
    retry_interval: float = 60.0,
):
    db_path = tmp_path / "phase4.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        camera_reconnect_delay_seconds=0.0,
        camera_max_reconnect_attempts=1,
        verification_interval_hours=24.0,
        verification_retry_interval_seconds=retry_interval,
        verification_max_retries=max_retries,
        verification_sample_frames=3,
        verification_frame_delay_seconds=0.0,
    )
    settings.ensure_directories()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    cam_mgr = CameraManager(
        session_factory=session_factory,
        settings=settings,
        capture_factory=capture_factory,
        sleep_fn=lambda _s: None,
    )
    inc_svc = IncidentService(session_factory=session_factory, settings=settings)
    return settings, engine, session_factory, cam_mgr, inc_svc


def _create_sample_incident(
    inc_svc: IncidentService,
    camera_id: str = "cam-01",
    category: str = "garbage_accumulation",
) -> dict:
    pkt = FramePacket(
        camera_id=camera_id,
        frame=_clear_textured_frame(7),
        captured_at=datetime.now(timezone.utc) - timedelta(hours=25),
        source_type=SourceType.RTSP,
        is_simulated=False,
        width=640,
        height=480,
        frame_index=1,
    )
    res = inc_svc.record_detections(
        packet=pkt,
        camera_location="Station Plaza",
        detections=[
            Detection(
                category=category,
                confidence=0.89,
                bbox=(100, 120, 300, 320),
                label="garbage_pile",
                severity="high",
            )
        ],
    )
    assert len(res) == 1 and res[0].created is True
    return res[0].incident


def test_persistent_job_created_and_duplicate_prevented(tmp_path: Path) -> None:
    settings, engine, session_factory, cam_mgr, inc_svc = _build_env(tmp_path)
    try:
        cam_mgr.register_camera("cam-01", "Gate Cam", "rtsp://u:p@10.0.0.1/live", "Gate 1")
        inc = _create_sample_incident(inc_svc)
        assert inc["status"] == IncidentStatus.NEW.value

        ver_svc = VerificationService(
            session_factory=session_factory,
            camera_manager=cam_mgr,
            settings=settings,
            sleep_fn=lambda _s: None,
        )
        jobs = ver_svc.list_scheduled_jobs(incident_id=inc["id"])
        assert len(jobs) == 1
        assert jobs[0]["status"] == "pending"

        # Scheduling again must return existing active job instead of creating duplicate
        dup = ver_svc.schedule_verification(
            inc["id"],
            datetime.now(timezone.utc) + timedelta(hours=24),
        )
        assert dup["id"] == jobs[0]["id"]
        assert len(ver_svc.list_scheduled_jobs(incident_id=inc["id"])) == 1
    finally:
        engine.dispose()


def test_overdue_job_recovery_after_restart_and_still_present(tmp_path: Path) -> None:
    frame = _clear_textured_frame(11)

    def factory(_s, _t):
        return _ToggleCapture(opened=True, frame=frame)

    settings, engine, session_factory, cam_mgr, inc_svc = _build_env(tmp_path, capture_factory=factory)
    cam_mgr.register_camera("cam-01", "Gate Cam", "rtsp://u:p@10.0.0.1/live", "Gate 1")
    inc = _create_sample_incident(inc_svc)

    # Simulate an interrupted 'running' job from a previous crash/restart
    with session_scope(session_factory) as session:
        job = session.scalars(
            session.query(ScheduledJob).where(ScheduledJob.incident_id == inc["id"]).statement
        ).first()
        assert job is not None
        job.status = "running"
    engine.dispose()

    # Re-open DB on fresh instances after "restart"
    engine2 = create_db_engine(settings.database_url)
    session_factory2 = create_session_factory(engine2)
    try:
        cam_mgr2 = CameraManager(
            session_factory=session_factory2,
            settings=settings,
            capture_factory=factory,
            sleep_fn=lambda _s: None,
        )
        detector = _ConfigurableDetector(
            lambda _pkt: [
                Detection(
                    category="garbage_accumulation",
                    confidence=0.91,
                    bbox=(110, 130, 310, 330),
                    label="garbage_pile",
                    severity="high",
                )
            ]
        )
        events = []
        ver_svc = VerificationService(
            session_factory=session_factory2,
            camera_manager=cam_mgr2,
            detector=detector,
            settings=settings,
            on_verification_completed=lambda i, v: events.append((i, v)),
            sleep_fn=lambda _s: None,
        )
        results = ver_svc.run_pending_verifications()
        assert len(results) == 1
        assert results[0]["verification"]["outcome"] == VerificationOutcome.STILL_PRESENT.value
        assert results[0]["incident"]["status"] == IncidentStatus.REOPENED.value
        assert Path(results[0]["verification"]["evidence_path"]).is_file()
        assert len(events) == 1
    finally:
        cam_mgr2.disconnect_all()
        engine2.dispose()


def test_apparently_resolved_and_admin_confirm_or_reject(tmp_path: Path) -> None:
    clean_frame = _clear_textured_frame(21)

    def factory(_s, _t):
        return _ToggleCapture(opened=True, frame=clean_frame)

    settings, engine, session_factory, cam_mgr, inc_svc = _build_env(tmp_path, capture_factory=factory)
    try:
        cam_mgr.register_camera("cam-01", "Gate Cam", "rtsp://u:p@10.0.0.1/live", "Gate 1")
        inc = _create_sample_incident(inc_svc)

        detector = _ConfigurableDetector(lambda _pkt: [], ready=True)
        ver_svc = VerificationService(
            session_factory=session_factory,
            camera_manager=cam_mgr,
            detector=detector,
            settings=settings,
            sleep_fn=lambda _s: None,
        )
        results = ver_svc.run_pending_verifications()
        assert len(results) == 1
        ver = results[0]["verification"]
        updated = results[0]["incident"]
        assert ver["outcome"] == VerificationOutcome.APPARENTLY_RESOLVED.value
        assert ver["frames_checked"] == 3
        assert ver["similarity_score"] is not None
        assert updated["status"] == IncidentStatus.RESOLVED.value
        assert updated["admin_review_status"] == "pending_review"

        # Admin confirms resolution
        confirmed = ver_svc.admin_confirm_resolution(inc["id"], notes="Area verified clean.")
        assert confirmed is not None
        assert confirmed["admin_review_status"] == "confirmed"
        assert confirmed["status"] == IncidentStatus.RESOLVED.value

        # Admin later rejects resolution -> reopens and schedules a new verification job
        reopened = ver_svc.admin_reject_resolution(
            inc["id"],
            notes="Litter returned near corner.",
            reschedule_delay_seconds=60.0,
        )
        assert reopened is not None
        assert reopened["status"] == IncidentStatus.REOPENED.value
        assert reopened["admin_review_status"] == "rejected"
        pending_jobs = ver_svc.list_scheduled_jobs(status="pending", incident_id=inc["id"])
        assert len(pending_jobs) == 1
    finally:
        cam_mgr.disconnect_all()
        engine.dispose()


def test_uncertain_when_frame_too_dark_or_model_unready(tmp_path: Path) -> None:
    black_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def factory(_s, _t):
        return _ToggleCapture(opened=True, frame=black_frame)

    settings, engine, session_factory, cam_mgr, inc_svc = _build_env(tmp_path, capture_factory=factory)
    try:
        cam_mgr.register_camera("cam-01", "Gate Cam", "rtsp://u:p@10.0.0.1/live", "Gate 1")
        _create_sample_incident(inc_svc)

        # Even with a ready detector, pitch-black occluded frames must produce UNCERTAIN (never Resolved)
        ver_svc = VerificationService(
            session_factory=session_factory,
            camera_manager=cam_mgr,
            detector=_ConfigurableDetector(lambda _pkt: [], ready=True),
            settings=settings,
            sleep_fn=lambda _s: None,
        )
        results = ver_svc.run_pending_verifications()
        assert results[0]["verification"]["outcome"] == VerificationOutcome.UNCERTAIN.value
        assert results[0]["incident"]["status"] == IncidentStatus.IN_PROGRESS.value
        assert results[0]["incident"]["admin_review_status"] == "pending_review"
    finally:
        cam_mgr.disconnect_all()
        engine.dispose()


def test_camera_unavailable_retries_then_marks_unverified(tmp_path: Path) -> None:
    def broken_factory(_s, _t):
        return _ToggleCapture(opened=False)

    settings, engine, session_factory, cam_mgr, inc_svc = _build_env(
        tmp_path,
        capture_factory=broken_factory,
        max_retries=2,
        retry_interval=0.0,
    )
    try:
        cam_mgr.register_camera("cam-01", "Offline Cam", "rtsp://u:p@10.0.0.1/live", "Gate 1")
        inc = _create_sample_incident(inc_svc)

        ver_svc = VerificationService(
            session_factory=session_factory,
            camera_manager=cam_mgr,
            detector=_ConfigurableDetector(lambda _pkt: [], ready=True),
            settings=settings,
            sleep_fn=lambda _s: None,
        )

        # Attempt 1 -> CAMERA_UNAVAILABLE, job stays pending for retry
        res1 = ver_svc.run_pending_verifications()
        assert len(res1) == 1
        assert res1[0]["verification"]["outcome"] == VerificationOutcome.CAMERA_UNAVAILABLE.value
        assert res1[0]["job"]["status"] == "pending"
        assert res1[0]["incident"]["status"] != IncidentStatus.RESOLVED.value

        # Attempt 2 (max_retries=2) -> UNVERIFIED, job failed, incident Reopened (never Resolved)
        res2 = ver_svc.run_pending_verifications()
        assert len(res2) == 1
        assert res2[0]["verification"]["outcome"] == VerificationOutcome.UNVERIFIED.value
        assert res2[0]["job"]["status"] == "failed"
        assert res2[0]["incident"]["status"] == IncidentStatus.REOPENED.value
    finally:
        cam_mgr.disconnect_all()
        engine.dispose()


def test_verification_scheduler_executes_due_job_in_background(tmp_path: Path) -> None:
    clean_frame = _clear_textured_frame(33)

    def factory(_s, _t):
        return _ToggleCapture(opened=True, frame=clean_frame)

    settings, engine, session_factory, cam_mgr, inc_svc = _build_env(tmp_path, capture_factory=factory)
    try:
        cam_mgr.register_camera("cam-01", "Gate Cam", "rtsp://u:p@10.0.0.1/live", "Gate 1")
        inc = _create_sample_incident(inc_svc)

        ver_svc = VerificationService(
            session_factory=session_factory,
            camera_manager=cam_mgr,
            detector=_ConfigurableDetector(lambda _pkt: [], ready=True),
            settings=settings,
            sleep_fn=lambda _s: None,
        )
        scheduler = VerificationScheduler(ver_svc, poll_interval_seconds=0.05)
        scheduler.start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if ver_svc.list_verifications(incident_id=inc["id"]):
                break
            time.sleep(0.05)
        scheduler.stop(timeout=5.0)

        assert scheduler.is_running is False
        assert len(ver_svc.list_verifications(incident_id=inc["id"])) == 1
        assert inc_svc.get_incident(inc["id"])["status"] == IncidentStatus.RESOLVED.value
    finally:
        cam_mgr.disconnect_all()
        engine.dispose()
