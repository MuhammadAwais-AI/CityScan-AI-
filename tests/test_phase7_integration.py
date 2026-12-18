"""Phase 7 integration tests: lifespan startup/shutdown, API error handling, scripts, and YOLO runtime."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import YOLODetector, get_hardware_capabilities
from app.main import create_app
from scripts.generate_demo_video import generate_sample_video
from scripts.init_db import initialize_database


class _StubBox:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
        self.cls = np.array([cls_id], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)
        self.xyxy = np.array([xyxy], dtype=np.float32)


def test_ultralytics_runtime_and_hardware_capabilities() -> None:
    import torch
    import ultralytics

    assert torch.__version__
    assert ultralytics.__version__
    caps = get_hardware_capabilities()
    assert caps["torch_available"] is True
    assert isinstance(caps["cuda_available"], bool)


def test_road_damage_and_waterlogging_class_mapping(tmp_path: Path) -> None:
    weights = tmp_path / "urban_model.pt"
    weights.write_bytes(b"stub-weights")

    stub_model = SimpleNamespace(
        names={0: "pothole", 1: "waterlogging", 2: "bicycle"},
        predict=lambda **_kw: [
            SimpleNamespace(
                names={0: "pothole", 1: "waterlogging", 2: "bicycle"},
                boxes=[
                    _StubBox(0, 0.87, [15, 25, 160, 140]),
                    _StubBox(1, 0.78, [200, 120, 420, 300]),
                    _StubBox(2, 0.96, [10, 10, 60, 80]),
                ],
            )
        ],
    )
    detector = YOLODetector(
        model_path=weights,
        device="cpu",
        confidence_threshold=0.45,
        confirmation_frames=1,
        model_loader=lambda _p: stub_model,
    )
    from datetime import datetime, timezone

    pkt = FramePacket(
        camera_id="cam-road-01",
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        captured_at=datetime.now(timezone.utc),
        source_type=SourceType.RTSP,
        is_simulated=False,
        width=640,
        height=480,
        frame_index=1,
    )
    detections = detector.detect(pkt)
    assert len(detections) == 2
    assert {d.category for d in detections} == {"road_damage", "waterlogging"}
    assert all(d.severity == "high" for d in detections)


def test_fastapi_lifespan_auto_start_and_graceful_shutdown(tmp_path: Path) -> None:
    db_path = tmp_path / "lifespan.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        yolo_model_path=str(tmp_path / "missing.pt"),
        camera_sampling_interval_seconds=0.1,
        monitoring_poll_tick_seconds=0.05,
        verification_poll_interval_seconds=0.1,
        auto_start_monitoring=True,
        admin_username="admin",
        admin_password="lifespan-password",
        auth_secret_key="lifespan-secret-key",
    )
    app = create_app(settings=settings, auto_start=True)

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["monitoring_running"] is True
        assert health["scheduler_running"] is True
        assert health["detector_ready"] is False

        runtime = app.state.runtime
        assert runtime.monitoring_worker.is_running is True
        assert runtime.verification_scheduler.is_running is True

    # After exiting lifespan context, background services must have stopped cleanly
    assert runtime.monitoring_worker.is_running is False
    assert runtime.verification_scheduler.is_running is False


def test_api_error_handling_matrix(tmp_path: Path) -> None:
    db_path = tmp_path / "errors.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="err-password",
        auth_secret_key="err-secret-key",
    )
    app = create_app(settings=settings, auto_start=False)

    with TestClient(app) as client:
        token = client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "err-password"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 422 invalid camera payload (too short id)
        assert (
            client.post(
                "/api/cameras",
                headers=headers,
                json={"id": "a", "name": "Bad", "source": "0", "location": "Loc"},
            ).status_code
            == 422
        )

        # 400 invalid source_type
        assert (
            client.post(
                "/api/cameras",
                headers=headers,
                json={
                    "id": "cam-bad-type",
                    "name": "Bad Type",
                    "source": "0",
                    "location": "Loc",
                    "source_type": "invalid_type",
                },
            ).status_code
            == 400
        )

        # 404 missing camera reconnect / preview / delete
        assert client.post("/api/cameras/missing-cam/reconnect", headers=headers).status_code == 404
        assert client.get("/api/cameras/missing-cam/preview", headers=headers).status_code == 404
        assert client.delete("/api/cameras/missing-cam", headers=headers).status_code == 404

        # 400 unsupported uploaded video extension
        bad_upload = client.post(
            "/api/uploads/video",
            headers=headers,
            files={"file": ("notes.txt", b"not a video", "text/plain")},
        )
        assert bad_upload.status_code == 400

        # 404 missing incident endpoints
        assert client.get("/api/incidents/inc-missing", headers=headers).status_code == 404
        assert (
            client.patch(
                "/api/incidents/inc-missing/status",
                headers=headers,
                json={"status": "Resolved"},
            ).status_code
            == 404
        )
        assert client.post("/api/incidents/inc-missing/confirm-resolution", headers=headers).status_code == 404
        assert client.post("/api/incidents/inc-missing/reject-resolution", headers=headers).status_code == 404
        assert client.post("/api/incidents/inc-missing/verify-now", headers=headers).status_code == 404

        # 400 invalid notification mode
        assert (
            client.put(
                "/api/notifications/config",
                headers=headers,
                json={"mode": "sms"},
            ).status_code
            == 400
        )


def test_init_db_and_demo_video_scripts(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'cli_init.db').as_posix()}"
    resolved = initialize_database(db_url)
    assert resolved == db_url
    assert (tmp_path / "cli_init.db").is_file()

    video_out = generate_sample_video(tmp_path / "demo_street.avi", frames=6, fps=5.0)
    assert video_out.is_file()
    cap = cv2.VideoCapture(str(video_out))
    assert cap.isOpened()
    ok, frame = cap.read()
    cap.release()
    assert ok is True and frame is not None and frame.shape == (480, 640, 3)


def test_camera_id_path_traversal_rejected_by_api(tmp_path: Path) -> None:
    db_path = tmp_path / "sec.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="sec-password",
        auth_secret_key="sec-secret-key",
    )
    app = create_app(settings=settings, auto_start=False)
    with TestClient(app) as client:
        token = client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "sec-password"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        resp = client.post(
            "/api/cameras",
            headers=headers,
            json={
                "id": "../../outside",
                "name": "Traversal Cam",
                "source": "0",
                "location": "Test",
            },
        )
        assert resp.status_code == 400

        video_out = generate_sample_video(tmp_path / "sample.avi", frames=2, fps=5.0)
        with video_out.open("rb") as fh:
            up_resp = client.post(
                "/api/uploads/video",
                headers=headers,
                files={"file": ("sample.avi", fh, "video/x-msvideo")},
                data={"camera_id": "../bad_id", "register_camera": "true"},
            )
        assert up_resp.status_code == 400


def test_real_ultralytics_yolo_detector_loads_and_predicts_on_cpu(tmp_path: Path) -> None:
    import torch
    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel("yolo11n.yaml", nc=1)
    model.names = {0: "garbage_pile"}
    weights_path = tmp_path / "tiny_real_yolo.pt"
    torch.save({"model": model.half()}, weights_path)

    detector = YOLODetector(
        model_path=weights_path,
        device="cpu",
        confidence_threshold=0.45,
        confirmation_frames=1,
    )
    assert detector.is_ready is True
    assert "tiny_real_yolo.pt (cpu)" in detector.model_name

    from datetime import datetime, timezone

    pkt = FramePacket(
        camera_id="cam-real-yolo",
        frame=np.zeros((480, 640, 3), dtype=np.uint8),
        captured_at=datetime.now(timezone.utc),
        source_type=SourceType.SIMULATED,
        is_simulated=True,
        width=640,
        height=480,
        frame_index=1,
    )
    result = detector.detect(pkt)
    assert isinstance(result, list)


def test_verification_does_not_teardown_connected_stream(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone

    from app.cv_engine.detector import BaseDetector, Detection
    from app.database.session import create_db_engine, create_session_factory, init_db
    from app.services.camera_manager import CameraManager
    from app.services.incident_service import IncidentService
    from app.services.verification_service import VerificationService

    connect_calls = {"n": 0}
    frame = np.random.default_rng(5).integers(50, 200, size=(480, 640, 3), dtype=np.uint8)

    class _Cap:
        def __init__(self) -> None:
            self.opened = True

        def isOpened(self) -> bool:
            return self.opened

        def read(self):
            return True, frame.copy()

        def set(self, _p, _v) -> bool:
            return False

        def release(self) -> None:
            self.opened = False

    def factory(_src, _st):
        connect_calls["n"] += 1
        return _Cap()

    db_path = tmp_path / "reuse.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        verification_sample_frames=2,
        verification_frame_delay_seconds=0.0,
    )
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    sf = create_session_factory(engine)
    try:
        cam_mgr = CameraManager(sf, settings=settings, capture_factory=factory, sleep_fn=lambda _s: None)
        cam_mgr.register_camera("cam-01", "Cam 1", "rtsp://u:p@10.0.0.1/live", "Plaza")
        assert cam_mgr.connect_camera("cam-01") is True
        assert connect_calls["n"] == 1

        inc_svc = IncidentService(sf, settings=settings)
        pkt = FramePacket(
            camera_id="cam-01",
            frame=frame,
            captured_at=datetime.now(timezone.utc) - timedelta(hours=25),
            source_type=SourceType.RTSP,
            is_simulated=False,
            width=640,
            height=480,
            frame_index=1,
        )
        inc_svc.record_detections(
            pkt,
            "Plaza",
            [Detection(category="street_litter", confidence=0.8, bbox=(10, 10, 80, 80), label="litter")],
        )

        class _NoDet(BaseDetector):
            @property
            def is_ready(self) -> bool:
                return True

            @property
            def model_name(self) -> str:
                return "no-det"

            def detect(self, frame_packet: FramePacket) -> list[Detection]:
                return []

        ver_svc = VerificationService(sf, cam_mgr, detector=_NoDet(), settings=settings, sleep_fn=lambda _s: None)
        ver_svc.run_pending_verifications()
        # Stream was already connected, so connect_camera must not have reopened it
        assert connect_calls["n"] == 1
    finally:
        cam_mgr.disconnect_all()
        engine.dispose()
