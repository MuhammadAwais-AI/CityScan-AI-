"""Phase 1 tests: camera connection, streaming, reconnection, credential safety, and DB persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from app.config import Settings
from app.cv_engine.camera_stream import (
    CameraSpec,
    CameraStream,
    ConnectionStatus,
    SourceType,
    infer_source_type,
)
from app.database.session import create_db_engine, create_session_factory, init_db
from app.logging_config import CredentialMaskingFilter
from app.security import mask_rtsp_url
from app.services.camera_manager import CameraManager


class MockVideoCapture:
    """In-memory OpenCV VideoCapture stand-in for deterministic connection/disconnect tests."""

    def __init__(
        self,
        opened: bool = True,
        frames: list[tuple[bool, np.ndarray | None]] | None = None,
    ) -> None:
        self._opened = opened
        self._frames = list(frames or [])
        self._index = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened():
            return False, None
        if self._index >= len(self._frames):
            return False, None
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


def _make_manager(
    tmp_path: Path,
    capture_factory=None,
    max_reconnect_attempts: int = 2,
) -> CameraManager:
    db_path = tmp_path / "test_phase1.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        camera_reconnect_delay_seconds=0.0,
        camera_max_reconnect_attempts=max_reconnect_attempts,
        camera_frame_width=640,
        camera_frame_height=480,
    )
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    return CameraManager(
        session_factory=session_factory,
        settings=settings,
        capture_factory=capture_factory,
        sleep_fn=lambda _s: None,
    )


def test_rtsp_credential_masking_and_log_filter(caplog) -> None:
    raw = "rtsp://admin:Super$ecret@123@192.168.1.50:554/Streaming/Channels/101"
    masked = mask_rtsp_url(raw)
    assert masked == "rtsp://admin:***@192.168.1.50:554/Streaming/Channels/101"
    assert "Super$ecret@123" not in masked

    assert mask_rtsp_url("0") == "0"
    assert mask_rtsp_url("data/uploads/street.mp4") == "data/uploads/street.mp4"

    logger = logging.getLogger("cityscan.test.masking")
    logger.addFilter(CredentialMaskingFilter())
    with caplog.at_level(logging.ERROR, logger="cityscan.test.masking"):
        logger.error("Failed connecting to %s", raw)

    assert "Super$ecret@123" not in caplog.text
    assert "***" in caplog.text


def test_source_type_inference() -> None:
    assert infer_source_type("rtsp://user:pass@10.0.0.10:554/stream") == SourceType.RTSP
    assert infer_source_type("0") == SourceType.WEBCAM
    assert infer_source_type("data/uploads/demo_street.mp4") == SourceType.SIMULATED


def test_camera_connect_read_and_resize(tmp_path: Path) -> None:
    hd_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    hd_frame[:, :] = (40, 180, 90)

    def factory(_source, _source_type):
        return MockVideoCapture(opened=True, frames=[(True, hd_frame)])

    manager = _make_manager(tmp_path, capture_factory=factory)
    cam = manager.register_camera(
        camera_id="cam-01",
        name="Market Gate North",
        source="rtsp://operator:TopSecret99@10.0.0.21:554/stream1",
        location="Main Market Gate",
        latitude=28.6139,
        longitude=77.2090,
    )
    assert "TopSecret99" not in str(cam)
    assert cam["masked_source"] == "rtsp://operator:***@10.0.0.21:554/stream1"
    assert cam["is_simulated"] is False

    assert manager.connect_camera("cam-01") is True
    packet = manager.read_frame("cam-01")
    assert packet is not None
    assert packet.camera_id == "cam-01"
    assert packet.width == 640
    assert packet.height == 480
    assert packet.is_simulated is False
    assert packet.captured_at.tzinfo is not None

    persisted = manager.get_camera("cam-01")
    assert persisted is not None
    assert persisted["connection_status"] == ConnectionStatus.CONNECTED.value
    assert persisted["last_seen"] is not None
    assert persisted["consecutive_failures"] == 0


def test_camera_disconnection_and_automatic_reconnection(tmp_path: Path) -> None:
    frame1 = np.ones((480, 640, 3), dtype=np.uint8) * 10
    frame2 = np.ones((480, 640, 3), dtype=np.uint8) * 200
    call_count = {"n": 0}

    def factory(_source, _source_type):
        call_count["n"] += 1
        if call_count["n"] == 1:
            # First session reads one frame, then drops
            return MockVideoCapture(opened=True, frames=[(True, frame1), (False, None)])
        if call_count["n"] == 2:
            # First reconnect attempt fails
            return MockVideoCapture(opened=False)
        # Second reconnect attempt succeeds
        return MockVideoCapture(opened=True, frames=[(True, frame2)])

    manager = _make_manager(tmp_path, capture_factory=factory, max_reconnect_attempts=3)
    manager.register_camera(
        camera_id="cam-reconnect",
        name="Station Road",
        source="rtsp://admin:pass123@192.168.10.12:554/live",
        location="Station Road Junction",
    )

    assert manager.connect_camera("cam-reconnect") is True
    p1 = manager.read_frame("cam-reconnect")
    assert p1 is not None and int(p1.frame[0, 0, 0]) == 10

    # Second read encounters disconnect, automatically reconnects, and delivers frame2
    p2 = manager.read_frame("cam-reconnect")
    assert p2 is not None and int(p2.frame[0, 0, 0]) == 200

    health = manager.get_health("cam-reconnect")
    assert health is not None
    assert health.reconnect_count == 1
    assert health.connection_status == ConnectionStatus.CONNECTED.value
    assert health.total_frames_read == 2


def test_camera_failure_isolation_across_multiple_cameras(tmp_path: Path) -> None:
    good_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def factory(source, _source_type):
        if "broken" in str(source):
            return MockVideoCapture(opened=False)
        return MockVideoCapture(opened=True, frames=[(True, good_frame)])

    manager = _make_manager(tmp_path, capture_factory=factory, max_reconnect_attempts=1)
    manager.register_camera(
        camera_id="cam-good",
        name="Healthy Cam",
        source="rtsp://user:pw@10.0.0.1:554/ok",
        location="Zone A",
    )
    manager.register_camera(
        camera_id="cam-bad",
        name="Broken Cam",
        source="rtsp://user:SecretPass@10.0.0.2:554/broken",
        location="Zone B",
    )

    results = manager.connect_all()
    assert results == {"cam-good": True, "cam-bad": False}

    # Reading from broken cam fails safely without affecting healthy cam
    assert manager.read_frame("cam-bad") is None
    bad_db = manager.get_camera("cam-bad")
    assert bad_db is not None
    assert bad_db["connection_status"] == ConnectionStatus.OFFLINE.value
    assert bad_db["consecutive_failures"] >= 1
    assert "SecretPass" not in (bad_db["last_error"] or "")

    good_packet = manager.read_frame("cam-good")
    assert good_packet is not None


def test_simulated_video_file_streaming_and_looping(tmp_path: Path) -> None:
    video_path = tmp_path / "sample_street.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    assert writer.isOpened()
    for idx in range(3):
        frame = np.full((240, 320, 3), fill_value=idx * 60, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    manager = _make_manager(tmp_path)
    meta = manager.register_camera(
        camera_id="demo-street-01",
        name="Simulated Street Feed",
        source=str(video_path),
        location="Demo Street Corner",
    )
    assert meta["source_type"] == SourceType.SIMULATED.value
    assert meta["is_simulated"] is True

    assert manager.connect_camera("demo-street-01") is True
    packets = [manager.read_frame("demo-street-01") for _ in range(5)]
    assert all(pkt is not None for pkt in packets)
    assert all(pkt.is_simulated is True for pkt in packets if pkt is not None)
    assert packets[0].width == 640 and packets[0].height == 480

    manager.disconnect_all()
    db_state = manager.get_camera("demo-street-01")
    assert db_state is not None
    assert db_state["connection_status"] == ConnectionStatus.DISCONNECTED.value


def test_load_cameras_from_json_with_env_expansion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CITYSCAN_CAM_PASS", "VeryHiddenPass42")
    config_file = tmp_path / "cameras.json"
    config_file.write_text(
        json.dumps(
            [
                {
                    "id": "cam-ward-04",
                    "name": "Ward 4 Bus Stop",
                    "rtsp_url": "rtsp://citycam:${CITYSCAN_CAM_PASS}@172.16.0.44:554/h264",
                    "location": "Ward 4 Bus Stop",
                    "latitude": 19.0760,
                    "longitude": 72.8777,
                }
            ]
        ),
        encoding="utf-8",
    )

    manager = _make_manager(tmp_path)
    count = manager.load_from_json_config(config_file)
    assert count == 1

    cam = manager.get_camera("cam-ward-04")
    assert cam is not None
    assert cam["masked_source"] == "rtsp://citycam:***@172.16.0.44:554/h264"
    assert "VeryHiddenPass42" not in json.dumps(cam)
