"""Phase 2 tests: continuous background monitoring, sampling, incident creation, and deduplication."""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

from app.config import Settings
from app.cv_engine.camera_stream import ConnectionStatus, FramePacket
from app.cv_engine.detector import BaseDetector, Detection
from app.database.models import ensure_utc
from app.database.session import create_db_engine, create_session_factory, init_db
from app.services.camera_manager import CameraManager
from app.services.incident_service import IncidentService
from app.services.monitoring_worker import MonitoringWorker


class StubVideoCapture:
    """Thread-safe mock OpenCV VideoCapture for background monitoring tests."""

    def __init__(
        self,
        opened: bool = True,
        frames: list[tuple[bool, np.ndarray | None]] | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._opened = opened
        self._frames = list(frames or [])
        self._delay_seconds = delay_seconds
        self._index = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if not self.isOpened():
            return False, None
        if not self._frames:
            return False, None
        if self._index >= len(self._frames):
            # Repeat final frame for continuous stream simulation unless explicit failure item
            return self._frames[-1]
        item = self._frames[self._index]
        self._index += 1
        return item

    def set(self, _prop_id: int, value: float) -> bool:
        if value == 0:
            self._index = 0
            return True
        return False

    def release(self) -> None:
        self.released = True
        self._opened = False


class DeterministicTestDetector(BaseDetector):
    """Test-only detector returning preconfigured detections (never used in production)."""

    def __init__(self, detections_fn) -> None:
        self._detections_fn = detections_fn

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "test-deterministic"

    def detect(self, frame_packet: FramePacket) -> list[Detection]:
        return self._detections_fn(frame_packet)


def _setup_env(
    tmp_path: Path,
    *,
    capture_factory=None,
    sampling_interval: float = 0.05,
    cooldown_seconds: float = 300.0,
    demo_mode: bool = False,
    offline_retry_seconds: float = 0.05,
    max_reconnect_attempts: int = 2,
):
    db_path = tmp_path / "phase2_test.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        camera_sampling_interval_seconds=sampling_interval,
        camera_offline_retry_seconds=offline_retry_seconds,
        camera_reconnect_delay_seconds=0.0,
        camera_max_reconnect_attempts=max_reconnect_attempts,
        incident_cooldown_seconds=cooldown_seconds,
        demo_mode=demo_mode,
        demo_verification_interval_seconds=120.0,
        monitoring_poll_tick_seconds=0.02,
        monitoring_max_workers=4,
    )
    settings.ensure_directories()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    camera_manager = CameraManager(
        session_factory=session_factory,
        settings=settings,
        capture_factory=capture_factory,
        sleep_fn=lambda _s: None,
    )
    incident_service = IncidentService(session_factory=session_factory, settings=settings)
    return settings, engine, camera_manager, incident_service


def _create_sample_video(path: Path, frame_count: int = 4) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    assert writer.isOpened()
    for i in range(frame_count):
        frame = np.full((240, 320, 3), fill_value=30 + i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_unconfigured_detector_never_fabricates_incidents(tmp_path: Path) -> None:
    video_path = _create_sample_video(tmp_path / "clean_street.avi")
    _settings, engine, camera_manager, incident_service = _setup_env(tmp_path)
    unconfigured_settings = _settings.model_copy(
        update={"yolo_model_path": str(tmp_path / "missing_weights.pt")}
    )
    try:
        camera_manager.register_camera(
            camera_id="demo-clean",
            name="Clean Street Demo",
            source=str(video_path),
            location="Ward 1 Avenue",
        )
        worker = MonitoringWorker(
            camera_manager=camera_manager,
            incident_service=incident_service,
            settings=unconfigured_settings,
        )
        summary = worker.run_once()
        assert summary["sampled"] == 1
        assert summary["detections"] == 0
        assert summary["incidents_created"] == 0
        assert incident_service.list_incidents() == []

        stats = worker.get_stats()
        assert stats["detector_ready"] is False
        assert stats["frames_sampled"] == 1
    finally:
        camera_manager.disconnect_all()
        engine.dispose()


def test_continuous_background_worker_creates_incident_and_evidence(tmp_path: Path) -> None:
    video_path = _create_sample_video(tmp_path / "litter_street.avi")
    _settings, engine, camera_manager, incident_service = _setup_env(
        tmp_path,
        sampling_interval=0.05,
        cooldown_seconds=300.0,
    )
    try:
        camera_manager.register_camera(
            camera_id="demo-litter-01",
            name="Market Square Demo",
            source=str(video_path),
            location="Market Square West",
        )

        detector = DeterministicTestDetector(
            lambda _pkt: [
                Detection(
                    category="street_litter",
                    confidence=0.87,
                    bbox=(40, 50, 220, 190),
                    label="street_litter",
                    severity="high",
                )
            ]
        )
        worker = MonitoringWorker(
            camera_manager=camera_manager,
            incident_service=incident_service,
            detector=detector,
            settings=_settings,
        )

        worker.start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            stats = worker.get_stats()
            if stats["frames_sampled"] >= 3 and stats["incidents_created"] >= 1:
                break
            time.sleep(0.05)
        worker.stop(timeout=5.0)

        assert worker.is_running is False
        final_stats = worker.get_stats()
        assert final_stats["frames_sampled"] >= 3
        assert final_stats["incidents_created"] == 1
        assert final_stats["duplicates_suppressed"] >= 2

        incidents = incident_service.list_incidents()
        assert len(incidents) == 1
        inc = incidents[0]
        assert inc["camera_id"] == "demo-litter-01"
        assert inc["location"] == "Market Square West"
        assert inc["category"] == "street_litter"
        assert inc["severity"] == "high"
        assert inc["is_simulated"] is True
        assert inc["observation_count"] >= 3

        evidence_file = Path(str(inc["evidence_path"]))
        annotated_file = Path(str(inc["annotated_evidence_path"]))
        assert evidence_file.is_file()
        assert annotated_file.is_file()
        assert cv2.imread(str(evidence_file)) is not None

        # Verify default 24-hour verification interval
        from datetime import datetime

        created = ensure_utc(datetime.fromisoformat(str(inc["created_at"])))
        due = ensure_utc(datetime.fromisoformat(str(inc["verification_due_at"])))
        assert due - created == timedelta(hours=24)
    finally:
        engine.dispose()


def test_duplicate_prevention_cooldown_and_distinct_categories(tmp_path: Path) -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def factory(_src, _src_type):
        return StubVideoCapture(opened=True, frames=[(True, frame)])

    settings, engine, camera_manager, incident_service = _setup_env(
        tmp_path,
        capture_factory=factory,
        cooldown_seconds=300.0,
        demo_mode=True,
    )
    try:
        camera_manager.register_camera(
            camera_id="cam-rtsp-01",
            name="Junction Cam",
            source="rtsp://admin:HiddenPass@10.0.0.15:554/stream1",
            location="Central Bus Stand",
        )
        cycle = {"n": 0}

        def detect_fn(_pkt):
            cycle["n"] += 1
            if cycle["n"] <= 3:
                return [
                    Detection(
                        category="garbage_accumulation",
                        confidence=0.75 + 0.05 * cycle["n"],
                        bbox=(10, 20, 150, 160),
                        label="garbage_pile",
                        severity="high",
                    )
                ]
            return [
                Detection(
                    category="overflowing_dustbin",
                    confidence=0.81,
                    bbox=(200, 100, 320, 300),
                    label="dustbin",
                    severity="medium",
                )
            ]

        worker = MonitoringWorker(
            camera_manager=camera_manager,
            incident_service=incident_service,
            detector=DeterministicTestDetector(detect_fn),
            settings=settings,
        )

        for _ in range(4):
            worker.run_once()

        incidents = incident_service.list_incidents()
        assert len(incidents) == 2

        by_cat = {inc["category"]: inc for inc in incidents}
        assert by_cat["garbage_accumulation"]["observation_count"] == 3
        assert abs(float(by_cat["garbage_accumulation"]["confidence"]) - 0.90) < 1e-6
        assert by_cat["overflowing_dustbin"]["observation_count"] == 1
        assert by_cat["garbage_accumulation"]["is_simulated"] is False

        # Verify demo mode sets 120s verification interval
        from datetime import datetime

        created = ensure_utc(datetime.fromisoformat(str(by_cat["overflowing_dustbin"]["created_at"])))
        due = ensure_utc(
            datetime.fromisoformat(str(by_cat["overflowing_dustbin"]["verification_due_at"]))
        )
        assert due - created == timedelta(seconds=120)
    finally:
        camera_manager.disconnect_all()
        engine.dispose()


def test_slow_or_broken_camera_does_not_block_healthy_camera(tmp_path: Path) -> None:
    good_frame = np.ones((480, 640, 3), dtype=np.uint8) * 120

    def factory(source, _src_type):
        if "slow-broken" in str(source):
            return StubVideoCapture(opened=False, delay_seconds=0.1)
        return StubVideoCapture(opened=True, frames=[(True, good_frame)])

    settings, engine, camera_manager, incident_service = _setup_env(
        tmp_path,
        capture_factory=factory,
        sampling_interval=0.05,
        offline_retry_seconds=0.5,
        max_reconnect_attempts=1,
    )
    try:
        camera_manager.register_camera(
            camera_id="cam-healthy",
            name="Healthy Cam",
            source="rtsp://user:pw@10.0.0.10:554/ok",
            location="North Gate",
        )
        camera_manager.register_camera(
            camera_id="cam-broken",
            name="Broken Cam",
            source="rtsp://user:Secret99@10.0.0.11:554/slow-broken",
            location="South Gate",
        )

        detector = DeterministicTestDetector(
            lambda pkt: (
                [
                    Detection(
                        category="street_litter",
                        confidence=0.88,
                        bbox=(20, 20, 120, 120),
                        label="litter",
                    )
                ]
                if pkt.camera_id == "cam-healthy"
                else []
            )
        )
        worker = MonitoringWorker(
            camera_manager=camera_manager,
            incident_service=incident_service,
            detector=detector,
            settings=settings,
        )

        worker.start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            stats = worker.get_stats()
            if (
                stats["per_camera"].get("cam-healthy", {}).get("frames_sampled", 0) >= 3
                and stats["per_camera"].get("cam-broken", {}).get("errors", 0) >= 1
            ):
                break
            time.sleep(0.05)

        broken_cam_live = camera_manager.get_camera("cam-broken")
        assert broken_cam_live is not None
        assert broken_cam_live["connection_status"] == ConnectionStatus.OFFLINE.value
        assert "Secret99" not in (broken_cam_live["last_error"] or "")

        worker.stop(timeout=5.0)

        stats = worker.get_stats()
        assert stats["per_camera"]["cam-healthy"]["frames_sampled"] >= 3
        assert stats["per_camera"]["cam-healthy"]["incidents_created"] == 1
        assert stats["per_camera"]["cam-broken"]["errors"] >= 1

        broken_cam_stopped = camera_manager.get_camera("cam-broken")
        assert broken_cam_stopped is not None
        assert broken_cam_stopped["connection_status"] == ConnectionStatus.DISCONNECTED.value
    finally:
        engine.dispose()


def test_background_worker_reconnects_after_stream_drop(tmp_path: Path) -> None:
    f1 = np.ones((480, 640, 3), dtype=np.uint8) * 50
    f2 = np.ones((480, 640, 3), dtype=np.uint8) * 180
    attempts = {"n": 0}

    def factory(_src, _src_type):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return StubVideoCapture(opened=True, frames=[(True, f1), (False, None)])
        return StubVideoCapture(opened=True, frames=[(True, f2)])

    settings, engine, camera_manager, incident_service = _setup_env(
        tmp_path,
        capture_factory=factory,
        max_reconnect_attempts=2,
    )
    try:
        camera_manager.register_camera(
            camera_id="cam-flaky",
            name="Flaky RTSP",
            source="rtsp://op:pw@10.0.0.30:554/stream",
            location="East Bridge",
        )
        worker = MonitoringWorker(
            camera_manager=camera_manager,
            incident_service=incident_service,
            settings=settings,
        )

        res1 = worker.run_once()
        res2 = worker.run_once()
        assert res1["sampled"] == 1
        assert res2["sampled"] == 1

        health = camera_manager.get_health("cam-flaky")
        assert health is not None
        assert health.reconnect_count == 1
        assert health.connection_status == ConnectionStatus.CONNECTED.value
    finally:
        camera_manager.disconnect_all()
        engine.dispose()
