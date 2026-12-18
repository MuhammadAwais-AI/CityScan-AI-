"""Phase 3 tests: YOLO detector integration, class filtering, temporal confirmation, and device fallback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import (
    Detection,
    TemporalConfirmationFilter,
    UnconfiguredModelDetector,
    YOLODetector,
    create_detector,
    draw_detections,
    resolve_compute_device,
)
from app.database.session import create_db_engine, create_session_factory, init_db
from app.services.camera_manager import CameraManager
from app.services.incident_service import IncidentService
from app.services.monitoring_worker import MonitoringWorker


class _StubBox:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
        self.cls = np.array([cls_id], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)
        self.xyxy = np.array([xyxy], dtype=np.float32)


class _StubYOLOModel:
    def __init__(self, names: dict[int, str], boxes: list[_StubBox]) -> None:
        self.names = names
        self._boxes = boxes
        self.calls: list[dict[str, object]] = []

    def predict(self, source, conf: float, iou: float, device: str, verbose: bool = False):
        self.calls.append(
            {
                "shape": source.shape,
                "conf": conf,
                "iou": iou,
                "device": device,
                "verbose": verbose,
            }
        )
        return [SimpleNamespace(names=self.names, boxes=self._boxes)]


def _make_packet(camera_id: str = "cam-01", offset_seconds: float = 0.0) -> FramePacket:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    ts = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=offset_seconds)
    return FramePacket(
        camera_id=camera_id,
        frame=frame,
        captured_at=ts,
        source_type=SourceType.SIMULATED,
        is_simulated=True,
        width=640,
        height=480,
        frame_index=1,
    )


def test_missing_model_weights_returns_unconfigured_detector(tmp_path: Path) -> None:
    missing_weights = tmp_path / "does_not_exist.pt"
    settings = Settings(yolo_model_path=str(missing_weights))
    detector = create_detector(settings)
    assert isinstance(detector, UnconfiguredModelDetector)
    assert detector.is_ready is False
    assert detector.detect(_make_packet()) == []

    direct = YOLODetector(missing_weights)
    assert direct.is_ready is False
    assert direct.load_error is not None
    assert direct.detect(_make_packet()) == []


def test_device_resolution_falls_back_to_cpu_when_cuda_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.cv_engine.detector.get_hardware_capabilities",
        lambda: {"torch_available": True, "cuda_available": False, "device_count": 0, "device_name": None},
    )
    assert resolve_compute_device("cpu") == "cpu"
    assert resolve_compute_device("auto") == "cpu"
    assert resolve_compute_device("cuda:0") == "cpu"


def test_yolo_detector_filters_unsupported_classes_and_applies_thresholds(tmp_path: Path) -> None:
    weights_file = tmp_path / "garbage_detector.pt"
    weights_file.write_bytes(b"stub-weights")

    stub_model = _StubYOLOModel(
        names={0: "person", 1: "garbage_pile", 2: "overflowing_dustbin", 3: "car"},
        boxes=[
            _StubBox(0, 0.95, [10, 10, 100, 200]),   # unsupported class -> ignored
            _StubBox(1, 0.82, [120, 150, 300, 340]), # garbage_accumulation -> kept
            _StubBox(2, 0.55, [320, 100, 420, 300]), # below category threshold 0.70 -> dropped
            _StubBox(3, 0.91, [400, 200, 600, 400]), # unsupported class -> ignored
        ],
    )

    detector = YOLODetector(
        model_path=weights_file,
        device="cpu",
        confidence_threshold=0.45,
        confirmation_frames=1,
        category_thresholds={"overflowing_dustbin": 0.70},
        model_loader=lambda _path: stub_model,
    )
    assert detector.is_ready is True

    detections = detector.detect(_make_packet())
    assert len(detections) == 1
    assert detections[0].category == "garbage_accumulation"
    assert detections[0].severity == "high"
    assert detections[0].bbox == (120, 150, 300, 340)
    assert stub_model.calls[0]["device"] == "cpu"


def test_temporal_confirmation_reduces_single_frame_false_alerts() -> None:
    filt = TemporalConfirmationFilter(confirmation_frames=2, window_seconds=15.0)
    det = Detection(category="street_litter", confidence=0.8, bbox=(10, 10, 50, 50), label="litter")
    t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)

    # First sighting alone should not confirm
    assert filt.filter("cam-01", t0, [det]) == []
    # Second sighting within window confirms
    confirmed = filt.filter("cam-01", t0 + timedelta(seconds=5), [det])
    assert len(confirmed) == 1
    assert confirmed[0].category == "street_litter"


def test_end_to_end_monitoring_with_yolo_detector_creates_stamped_evidence(tmp_path: Path) -> None:
    # Build sample simulated video
    video_path = tmp_path / "street.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.full((240, 320, 3), 90, dtype=np.uint8))
    writer.release()

    weights_file = tmp_path / "custom_yolo.pt"
    weights_file.write_bytes(b"stub-weights")

    stub_model = _StubYOLOModel(
        names={0: "litter"},
        boxes=[_StubBox(0, 0.88, [50, 60, 200, 180])],
    )

    db_path = tmp_path / "phase3.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        yolo_model_path=str(weights_file),
        confidence_threshold=0.45,
        detection_confirmation_frames=2,
        detection_confirmation_window_seconds=30.0,
    )
    settings.ensure_directories()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    try:
        camera_manager = CameraManager(session_factory=session_factory, settings=settings)
        camera_manager.register_camera(
            camera_id="demo-yolo-01",
            name="Demo YOLO Cam",
            source=str(video_path),
            location="Main Plaza",
        )
        detector = create_detector(settings, model_loader=lambda _p: stub_model)
        assert detector.is_ready is True

        incident_service = IncidentService(session_factory=session_factory, settings=settings)
        worker = MonitoringWorker(
            camera_manager=camera_manager,
            incident_service=incident_service,
            detector=detector,
            settings=settings,
        )

        # Pass 1: initial observation -> held by temporal confirmation
        res1 = worker.run_once()
        assert res1["sampled"] == 1
        assert res1["incidents_created"] == 0

        # Pass 2: confirmed -> incident + stamped evidence created
        res2 = worker.run_once()
        assert res2["sampled"] == 1
        assert res2["incidents_created"] == 1

        incidents = incident_service.list_incidents()
        assert len(incidents) == 1
        assert incidents[0]["category"] == "street_litter"
        assert Path(str(incidents[0]["evidence_path"])).is_file()
        assert Path(str(incidents[0]["annotated_evidence_path"])).is_file()

        # Verify draw_detections stamp helper works directly
        stamped = draw_detections(
            np.zeros((240, 320, 3), dtype=np.uint8),
            [Detection(category="street_litter", confidence=0.88, bbox=(10, 30, 80, 90), label="litter")],
            camera_id="demo-yolo-01",
            captured_at=datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc),
        )
        assert stamped.shape == (240, 320, 3)
    finally:
        camera_manager.disconnect_all()
        engine.dispose()
