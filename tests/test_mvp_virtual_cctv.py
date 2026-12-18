"""Automated tests for Virtual CCTV, Model Discovery, Dataset Scripts, and Two-Camera MVP."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import yaml

from app.config import Settings
from app.cv_engine.camera_stream import (
    FramePacket,
    SourceType,
    VideoSourceAdapter,
    normalize_source_type,
)
from app.cv_engine.detector import YOLODetector, discover_models
from app.main import create_app
from app.runtime import AppRuntime
from scripts.test_two_virtual_cameras import create_street_test_video, run_two_camera_test
from scripts.train_detector import count_dataset_images, main as train_main
from scripts.validate_detector import main as validate_main


def _cfg(tmp_path: Path, **overrides) -> Settings:
    params = dict(
        database_url=f"sqlite:///{tmp_path / 'mvp.db'}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        cameras_config_path=str(tmp_path / "cameras.json"),
        yolo_model_path=str(tmp_path / "missing.pt"),
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="test-mvp-password",
        auth_secret_key="test-mvp-secret-key",
    )
    params.update(overrides)
    return Settings(**params)


def test_video_source_adapter_env_config_and_looping(tmp_path: Path) -> None:
    assert normalize_source_type("video") == SourceType.SIMULATED
    assert normalize_source_type("MP4") == SourceType.SIMULATED
    assert normalize_source_type("rtsp") == SourceType.RTSP
    assert normalize_source_type("webcam") == SourceType.WEBCAM

    clip = create_street_test_video(
        tmp_path / "street.mp4",
        label_text="MVP Loop Clip",
        accent_bgr=(40, 120, 220),
        frames=4,
        fps=4.0,
        width=160,
        height=120,
    )
    adapter = VideoSourceAdapter(
        camera_id="CAM_DEMO_001",
        source=str(clip),
        source_type="video",
        frame_width=320,
        frame_height=240,
        sampling_interval_seconds=0.1,
    )
    assert adapter.open() is True
    assert adapter.is_connected() is True
    # Read more frames than clip length (4) to confirm automatic looping
    frames = [adapter.read_frame() for _ in range(6)]
    assert all(pkt is not None and pkt.is_simulated is True and pkt.width == 320 and pkt.height == 240 for pkt in frames)
    adapter.close()
    assert adapter.is_connected() is False

    # Verify CAMERA_ID + CAMERA_SOURCE_TYPE=video + CAMERA_SOURCE env loading
    settings = _cfg(
        tmp_path,
        camera_id="CAM_DEMO_001",
        camera_source_type="video",
        camera_source=str(clip),
    )
    rt = AppRuntime(settings=settings)
    try:
        loaded = rt.load_configured_cameras()
        assert loaded["env_loaded"] == 1
        cam = rt.camera_manager.get_camera("CAM_DEMO_001")
        assert cam is not None
        assert cam["is_simulated"] is True
        assert cam["source_type"] == "simulated"
    finally:
        rt.shutdown()


def test_model_discovery_api_yolo_imgsz_and_demo_overview(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Create an unreadable dummy .pt file to confirm 'incompatible' reporting without crashing
    bad_pt = models_dir / "corrupt_weights.pt"
    bad_pt.write_bytes(b"not-a-valid-torch-checkpoint")

    disc = discover_models(
        models_dir=models_dir,
        configured_model_path=models_dir / "garbage_detector.pt",
        device="cpu",
        inspect_weights=True,
    )
    assert disc["discovered_count"] == 1
    assert disc["configured_model_exists"] is False
    assert disc["custom_training_required"] is True
    assert disc["models"][0]["compatible"] is False
    assert disc["models"][0]["status"] == "incompatible"

    # Verify YOLODetector passes configured yolo_imgsz into predict()
    captured_kwargs: dict[str, object] = {}

    class _MockModel:
        names = {0: "garbage_pile"}

        def predict(self, **kwargs):
            captured_kwargs.update(kwargs)
            return [SimpleNamespace(boxes=[], names=self.names)]

    bad_pt.write_bytes(b"stub")
    det = YOLODetector(bad_pt, imgsz=320, model_loader=lambda _p: _MockModel())
    assert det.get_health()["imgsz"] == 320
    pkt = FramePacket(
        camera_id="CAM_DEMO_001",
        frame=np.zeros((240, 320, 3), dtype=np.uint8),
        captured_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        source_type=SourceType.SIMULATED,
        is_simulated=True,
        width=320,
        height=240,
        frame_index=1,
    )
    det.detect_raw(pkt)
    assert captured_kwargs.get("imgsz") == 320

    # Verify GET /api/models/status & /api/overview simulated camera separation
    clip = create_street_test_video(
        tmp_path / "demo_cam.mp4",
        label_text="Demo Cam",
        accent_bgr=(40, 120, 220),
        frames=3,
    )
    settings = _cfg(
        tmp_path,
        yolo_model_path=str(tmp_path / "models" / "missing_clean.pt"),
        camera_id="CAM_DEMO_001",
        camera_source_type="video",
        camera_source=str(clip),
    )
    rt = AppRuntime(settings=settings)
    app = create_app(settings=settings, runtime=rt, auto_start=False)
    try:
        with TestClient(app) as client:
            tok = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "test-mvp-password"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            status_res = client.get("/api/models/status", headers=headers)
            assert status_res.status_code == 200
            status_body = status_res.json()
            assert status_body["status"] in ("unavailable", "incompatible")
            assert status_body["discovery"]["discovered_count"] == 1

            ov = client.get("/api/overview", headers=headers).json()
            assert ov["cameras"]["simulated"] == 1
            assert ov["cameras"]["real"] == 0
            assert ov["demo_mode"] is True
            assert ov["demo_cameras_active"] == 1
    finally:
        rt.shutdown()


def test_cleanliness_dataset_config_and_training_guards() -> None:
    root = Path(__file__).resolve().parent.parent
    ds_yaml = root / "datasets" / "cityscan_urban" / "dataset.yaml"
    assert ds_yaml.is_file()
    parsed = yaml.safe_load(ds_yaml.read_text(encoding="utf-8"))
    assert parsed["nc"] == 5
    assert parsed["names"] == {
        0: "litter",
        1: "garbage_pile",
        2: "overflowing_bin",
        3: "pothole",
        4: "road_crack",
    }
    counts = count_dataset_images(ds_yaml.parent)
    assert counts["train"] == 0 and counts["val"] == 0
    assert train_main(["--check-only"]) == 0
    assert train_main([]) == 2  # fails cleanly without empty fake training
    assert validate_main([]) == 2  # fails cleanly without missing weights


def test_two_virtual_cameras_isolation_and_metrics() -> None:
    report = run_two_camera_test(duration_seconds=1.2)
    assert report["cam1_incident_count"] >= 1
    assert report["cam2_incident_count"] >= 1
    assert report["disconnect_isolation_verified"]["cam1_recovered"] is True
    assert report["evidence_files_exist"] is True
    assert report["verifications_executed"] >= 2
    assert report["cameras"]["CAM_DEMO_001"]["is_simulated"] is True
    assert report["cameras"]["CAM_DEMO_002"]["is_simulated"] is True


def test_marking_incident_resolved_schedules_24h_post_resolution_verification(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from app.cv_engine.detector import Detection
    from app.database.models import ensure_utc

    settings = _cfg(tmp_path, demo_mode=False, verification_interval_hours=24.0)
    rt = AppRuntime(settings=settings)
    try:
        rt.camera_manager.register_camera(
            camera_id="CAM_RES_01",
            name="Resolution Check Cam",
            source="demo.mp4",
            location="Main Street",
        )
        pkt = FramePacket(
            camera_id="CAM_RES_01",
            frame=np.full((120, 160, 3), 90, dtype=np.uint8),
            captured_at=datetime.now(timezone.utc),
            source_type=SourceType.SIMULATED,
            is_simulated=True,
            width=160,
            height=120,
            frame_index=1,
        )
        res = rt.incident_service.record_detections(
            pkt,
            "Main Street",
            [Detection(category="garbage_pile", confidence=0.87, bbox=(10, 10, 60, 60), label="garbage_pile")],
        )
        inc_id = res[0].incident["id"]

        # Transition incident to Resolved -> verification_due_at and pending job shift to ~24h from resolved_at
        updated = rt.incident_service.update_status(inc_id, "Resolved", admin_notes="Area swept by crew.")
        assert updated is not None
        assert updated["status"] == "Resolved"
        assert updated["resolved_at"] is not None
        resolved_dt = ensure_utc(datetime.fromisoformat(updated["resolved_at"]))
        due_dt = ensure_utc(datetime.fromisoformat(updated["verification_due_at"]))
        delta_hours = (due_dt - resolved_dt).total_seconds() / 3600.0
        assert 23.99 <= delta_hours <= 24.01
        jobs = rt.verification_service.list_scheduled_jobs(status="pending", incident_id=inc_id)
        assert len(jobs) == 1
    finally:
        rt.shutdown()


def test_camera_free_image_and_video_upload_and_garbage_dataset_prep(tmp_path: Path) -> None:
    import cv2
    import io
    from scripts.prepare_garbage_dataset import inspect_dataset, split_raw_folder

    # 1. Unconfigured detector image upload returns 0 detections honestly
    settings = _cfg(tmp_path)
    rt = AppRuntime(settings=settings)
    app = create_app(settings=settings, runtime=rt, auto_start=False)
    sample_img = np.full((180, 240, 3), 100, dtype=np.uint8)
    ok_jpg, jpg_buf = cv2.imencode(".jpg", sample_img)
    assert ok_jpg

    try:
        with TestClient(app) as client:
            tok = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "test-mvp-password"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            res_unconf = client.post(
                "/api/uploads/image",
                headers=headers,
                files={"file": ("street.jpg", io.BytesIO(jpg_buf.tobytes()), "image/jpeg")},
                data={"camera_id": "SIM_IMG_01", "location": "Sector 2", "create_incident": "true"},
            )
            assert res_unconf.status_code == 200
            body_unconf = res_unconf.json()
            assert body_unconf["is_simulated"] is True
            assert body_unconf["feed_label"] == "SIMULATED"
            assert body_unconf["detector_ready"] is False
            assert body_unconf["detections_count"] == 0
            assert body_unconf["created_incidents"] == []
            assert body_unconf["annotated_image_data_url"].startswith("data:image/jpeg;base64,")

            # 2. Multi-video upload extracts frame metadata + registers simulated streams
            v1 = create_street_test_video(tmp_path / "feed1.mp4", label_text="FEED 1", accent_bgr=(30, 120, 210), frames=5)
            up_vid = client.post(
                "/api/uploads/video",
                headers=headers,
                files={"file": ("feed1.mp4", io.BytesIO(v1.read_bytes()), "video/mp4")},
                data={"camera_id": "CAM_VID_1", "camera_name": "Sim Vid 1", "location": "Zone A"},
            )
            assert up_vid.status_code == 201
            vid_body = up_vid.json()
            assert vid_body["video_info"]["readable"] is True
            assert vid_body["video_info"]["frame_count"] >= 5
            assert vid_body["camera"]["is_simulated"] is True
    finally:
        rt.shutdown()

    # 3. Configured detector image upload creates annotated preview + incident + alert
    dummy_weights = tmp_path / "garbage_detector.pt"
    dummy_weights.write_bytes(b"stub")

    class _Box:
        def __init__(self) -> None:
            self.cls = np.array([0], dtype=np.float32)
            self.conf = np.array([0.92], dtype=np.float32)
            self.xyxy = np.array([[20, 30, 140, 150]], dtype=np.float32)

    class _GarbModel:
        names = {0: "garbage_pile"}

        def predict(self, **_kwargs):
            return [SimpleNamespace(names=self.names, boxes=[_Box()])]

    det = YOLODetector(dummy_weights, model_loader=lambda _p: _GarbModel())
    rt2 = AppRuntime(settings=_cfg(tmp_path / "r2", yolo_model_path=str(dummy_weights)), detector=det)
    app2 = create_app(settings=rt2.settings, runtime=rt2, auto_start=False)
    try:
        with TestClient(app2) as client2:
            tok2 = client2.post(
                "/api/auth/login",
                json={"username": "admin", "password": "test-mvp-password"},
            ).json()["access_token"]
            h2 = {"Authorization": f"Bearer {tok2}"}
            res_det = client2.post(
                "/api/uploads/image",
                headers=h2,
                files={"file": ("garb.jpg", io.BytesIO(jpg_buf.tobytes()), "image/jpeg")},
                data={"camera_id": "SIM_IMG_02", "location": "Alley 9", "create_incident": "true"},
            )
            assert res_det.status_code == 200
            b2 = res_det.json()
            assert b2["detector_ready"] is True
            assert b2["detections_count"] == 1
            assert b2["detections"][0]["category"] == "garbage_accumulation"
            assert len(b2["created_incidents"]) == 1
            assert b2["created_incidents"][0]["is_simulated"] is True
    finally:
        rt2.shutdown()

    # 4. Garbage dataset validation & splitting helper
    raw_img_dir = tmp_path / "raw_imgs"
    raw_lbl_dir = tmp_path / "raw_lbls"
    ds_dir = tmp_path / "ds_garbage"
    raw_img_dir.mkdir()
    raw_lbl_dir.mkdir()
    for idx in range(5):
        cv2.imwrite(str(raw_img_dir / f"sample_{idx}.jpg"), sample_img)
        (raw_lbl_dir / f"sample_{idx}.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    split_res = split_raw_folder(raw_images=raw_img_dir, raw_labels=raw_lbl_dir, dataset_dir=ds_dir, val_ratio=0.2)
    assert split_res["train_copied"] == 4
    assert split_res["val_copied"] == 1
    rep = inspect_dataset(ds_dir, num_classes=1)
    assert rep["ready_to_train"] is True
    assert rep["validation_errors"] == []
