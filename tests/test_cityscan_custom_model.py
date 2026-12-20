"""Comprehensive tests for custom CityScanDetector integration, APIs, CCTV, issues, and dashboard."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import Detection, draw_detections
from app.detection.cityscan_detector import CityScanDetector
from app.main import create_app
from app.runtime import AppRuntime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_MODEL_PATH = PROJECT_ROOT / "models" / "cityscan_detector_v2.pt"
SAMPLE_MP4_PATH = PROJECT_ROOT / "data" / "test_videos" / "city_test_1.mp4"


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    params = dict(
        database_url=f"sqlite:///{(tmp_path / 'cityscan_test.db').as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        cameras_config_path=str(tmp_path / "cameras.json"),
        yolo_model_path=str(REAL_MODEL_PATH),
        cv_device="auto",
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="test-custom-password",
        auth_secret_key="test-custom-secret-key",
    )
    params.update(overrides)
    return Settings(**params)


class _StubBox:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
        self.cls = np.array([cls_id], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)
        self.xyxy = np.array([xyxy], dtype=np.float32)


class _StubTwoClassModel:
    names = {0: "garbage", 1: "pothole"}

    def __init__(self, boxes: list[_StubBox] | None = None, sequence: list[list[_StubBox]] | None = None) -> None:
        self._boxes = boxes or []
        self._sequence = sequence
        self._idx = 0
        self.calls = 0

    def predict(self, **_kwargs):
        self.calls += 1
        if self._sequence is not None:
            if self._idx < len(self._sequence):
                current = self._sequence[self._idx]
            else:
                current = []
            self._idx += 1
            return [SimpleNamespace(names=self.names, boxes=current)]
        return [SimpleNamespace(names=self.names, boxes=self._boxes)]


@pytest.fixture(scope="module")
def real_detector() -> CityScanDetector:
    assert REAL_MODEL_PATH.is_file(), f"Custom weights missing at {REAL_MODEL_PATH}"
    return CityScanDetector(model_path=REAL_MODEL_PATH, device="auto", confidence_threshold=0.25, imgsz=640)


def test_01_real_model_loading(real_detector: CityScanDetector) -> None:
    assert real_detector.is_ready is True
    assert real_detector.load_error is None
    assert real_detector.load_time_seconds >= 0.0
    health = real_detector.get_health()
    assert health["ready"] is True
    assert health["is_cleanliness_specialized"] is True
    assert health["num_classes"] == 2
    assert health["model_size_mb"] is not None and health["model_size_mb"] > 1.0


def test_02_real_model_class_names(real_detector: CityScanDetector) -> None:
    assert real_detector.class_names == {0: "garbage", 1: "pothole"}


def test_03_single_pothole_image_pipeline(tmp_path: Path) -> None:
    stub = _StubTwoClassModel(boxes=[_StubBox(1, 0.87, [80, 100, 260, 240])])
    det = CityScanDetector(model_path=REAL_MODEL_PATH, model_loader=lambda _p: stub)
    img = np.full((360, 480, 3), 110, dtype=np.uint8)
    result = det.detect_image(img, camera_id="POTHOLE_TEST")
    assert result["success"] is True
    assert result["total_detections"] == 1
    assert result["pothole_count"] == 1
    assert result["garbage_count"] == 0
    assert result["detections"][0]["class_name"] == "pothole"
    assert result["detections"][0]["category"] == "road_damage"
    assert result["detections"][0]["confidence_pct"] == 87.0
    assert result["annotated_image"] is not None
    assert result["annotated_image"].shape == img.shape


def test_04_single_garbage_image_pipeline(tmp_path: Path) -> None:
    stub = _StubTwoClassModel(boxes=[_StubBox(0, 0.79, [120, 140, 320, 310])])
    det = CityScanDetector(model_path=REAL_MODEL_PATH, model_loader=lambda _p: stub)
    img = np.full((360, 480, 3), 110, dtype=np.uint8)
    result = det.detect_image(img, camera_id="GARBAGE_TEST")
    assert result["success"] is True
    assert result["total_detections"] == 1
    assert result["pothole_count"] == 0
    assert result["garbage_count"] == 1
    assert result["detections"][0]["class_name"] == "garbage"
    assert result["detections"][0]["category"] == "garbage_accumulation"
    assert result["detections"][0]["confidence_pct"] == 79.0


def test_05_real_model_image_with_no_objects(real_detector: CityScanDetector) -> None:
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = real_detector.detect_image(blank, camera_id="EMPTY_FRAME_TEST", conf=0.25)
    assert result["success"] is True
    assert result["total_detections"] == 0
    assert result["pothole_count"] == 0
    assert result["garbage_count"] == 0
    assert result["detections"] == []
    assert result["inference_ms"] > 0


def test_06_invalid_and_missing_image_handling(real_detector: CityScanDetector, tmp_path: Path) -> None:
    # Missing file
    res_missing = real_detector.detect_image(tmp_path / "nope.jpg")
    assert res_missing["success"] is False
    assert "not found" in res_missing["error"].lower()

    # Unsupported extension
    txt_file = tmp_path / "bad.txt"
    txt_file.write_text("not an image", encoding="utf-8")
    res_ext = real_detector.detect_image(txt_file)
    assert res_ext["success"] is False
    assert "unsupported" in res_ext["error"].lower()

    # Corrupted JPEG bytes
    corrupt_jpg = tmp_path / "corrupt.jpg"
    corrupt_jpg.write_bytes(b"\xff\xd8\xffcorrupted-bytes")
    res_corrupt = real_detector.detect_image(corrupt_jpg)
    assert res_corrupt["success"] is False

    # Empty numpy array
    res_empty = real_detector.detect_image(np.array([], dtype=np.uint8))
    assert res_empty["success"] is False

    # Missing weights on direct load
    unloaded = CityScanDetector(model_path=tmp_path / "missing_weights.pt")
    assert unloaded.is_ready is False
    res_unloaded = unloaded.detect_image(np.zeros((100, 100, 3), dtype=np.uint8))
    assert res_unloaded["success"] is False


def test_07_real_model_prerecorded_mp4_processing(real_detector: CityScanDetector, tmp_path: Path) -> None:
    assert SAMPLE_MP4_PATH.is_file(), f"Sample MP4 missing at {SAMPLE_MP4_PATH}"
    out_video = tmp_path / "processed_real.mp4"
    ev_dir = tmp_path / "ev_real"
    summary = real_detector.process_video(
        SAMPLE_MP4_PATH,
        camera_id="SIM_REAL_MP4",
        output_video_path=out_video,
        evidence_dir=ev_dir,
        sample_every_n_frames=6,
        max_frames=6,
        resize_width=640,
        resize_height=480,
    )
    assert summary.frames_processed == 6
    assert summary.is_simulated is True
    assert summary.processing_fps > 0
    assert summary.avg_inference_ms > 0
    assert summary.peak_rss_mb > 0
    assert summary.output_video_path is not None
    assert Path(summary.output_video_path).is_file()
    assert Path(summary.output_video_path).stat().st_size > 0


def test_08_simulated_cctv_annotated_preview_and_status(tmp_path: Path) -> None:
    stub = _StubTwoClassModel(boxes=[_StubBox(0, 0.91, [40, 60, 180, 200])])
    det = CityScanDetector(model_path=REAL_MODEL_PATH, model_loader=lambda _p: stub)
    settings = _make_settings(tmp_path)
    rt = AppRuntime(settings=settings, detector=det)
    try:
        rt.camera_manager.register_camera(
            camera_id="SIM_CCTV_01",
            name="Simulated Street Cam",
            source=str(SAMPLE_MP4_PATH),
            source_type=SourceType.SIMULATED,
            location="Sector 1 Simulated",
            is_active=True,
        )
        res = rt.monitoring_worker.run_once()
        assert res["sampled"] == 1
        assert res["detections"] == 1
        preview_bytes = rt.camera_manager.get_preview_jpeg("SIM_CCTV_01")
        assert preview_bytes is not None
        decoded = cv2.imdecode(np.frombuffer(preview_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.size > 0
    finally:
        rt.shutdown()


def test_09_bounding_box_rendering() -> None:
    base = np.zeros((300, 400, 3), dtype=np.uint8)
    dets = [
        Detection(category="road_damage", confidence=0.84, bbox=(20, 50, 140, 160), label="pothole"),
        Detection(category="garbage_accumulation", confidence=0.73, bbox=(200, 80, 350, 220), label="garbage"),
    ]
    out = draw_detections(
        base,
        dets,
        camera_id="SIM_CAM [SIMULATED CCTV]",
        captured_at=datetime(2026, 12, 19, 6, 0, 0, tzinfo=timezone.utc),
        extra_label="Pothole:1 Garbage:1",
    )
    assert out.shape == base.shape
    # Ensure banner and boxes actually modified pixels
    assert int(np.count_nonzero(out != base)) > 500


def test_10_11_12_13_video_api_episodes_issues_evidence_dedup_and_dashboard(tmp_path: Path) -> None:
    # Sequence of 5 sampled frames: persistent pothole across frames 1-3 (1 episode),
    # garbage appearing in frames 2-3 (1 episode) -> expect NO double inference!
    seq = [
        [_StubBox(1, 0.88, [50, 50, 180, 170])],
        [_StubBox(1, 0.86, [52, 52, 182, 172]), _StubBox(0, 0.81, [240, 100, 380, 260])],
        [_StubBox(1, 0.84, [55, 50, 185, 170]), _StubBox(0, 0.82, [242, 102, 382, 262])],
        [],
        [],
    ]
    stub = _StubTwoClassModel(sequence=seq)
    det = CityScanDetector(model_path=REAL_MODEL_PATH, model_loader=lambda _p: stub)
    settings = _make_settings(tmp_path, incident_cooldown_seconds=300.0)
    rt = AppRuntime(settings=settings, detector=det)
    app = create_app(settings=settings, runtime=rt, auto_start=False)

    try:
        with TestClient(app) as client:
            tok = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "test-custom-password"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            # Process prerecorded MP4 via API (5 sampled frames)
            resp = client.post(
                "/api/uploads/video/process",
                headers=headers,
                files={"file": ("city_test_1.mp4", io.BytesIO(SAMPLE_MP4_PATH.read_bytes()), "video/mp4")},
                data={
                    "camera_id": "SIM_VID_API",
                    "location": "Test Ave",
                    "sample_every_n_frames": "1",
                    "max_frames": "5",
                    "create_incidents": "true",
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["is_simulated"] is True
            assert body["feed_label"] == "SIMULATED CCTV"
            assert body["frames_processed"] == 5
            assert body["pothole_detections"] == 3
            assert body["garbage_detections"] == 2
            assert body["unique_event_episodes"] == 2
            assert body["pothole_episodes"] == 1
            assert body["garbage_episodes"] == 1
            assert stub.calls == 5  # Verified: NO redundant second-pass inference on evidence!
            assert len(body["incidents_created"]) == 2
            assert body["processed_video_url"] is not None

            # Evidence images (both clean original & annotated) exist on disk
            for inc in body["incidents_created"]:
                assert Path(inc["evidence_path"]).is_file()
                assert Path(inc["annotated_evidence_path"]).is_file()

            # Duplicate incident prevention: re-sending the exact same detection within cooldown suppresses it
            pkt = FramePacket(
                camera_id="SIM_VID_API",
                frame=np.zeros((240, 320, 3), dtype=np.uint8),
                captured_at=datetime.now(timezone.utc),
                source_type=SourceType.SIMULATED,
                is_simulated=True,
                width=320,
                height=240,
                frame_index=99,
            )
            dup_res = rt.incident_service.record_detections(
                pkt,
                "Test Ave",
                [Detection(category="road_damage", confidence=0.80, bbox=(50, 50, 180, 170), label="pothole")],
            )
            assert len(dup_res) == 1
            assert dup_res[0].created is False
            assert dup_res[0].reason == "cooldown_duplicate_suppressed"

            # Issue status workflow: Under review -> Assigned -> Resolved (never auto-resolved)
            inc_id = body["incidents_created"][0]["id"]
            for st in ("Under review", "Assigned", "Resolved"):
                patch = client.patch(
                    f"/api/incidents/{inc_id}/status",
                    headers=headers,
                    json={"status": st, "admin_notes": f"Moved to {st}"},
                )
                assert patch.status_code == 200
                assert patch.json()["status"] == st

            # Dashboard statistics use real DB data (not fabricated)
            ov = client.get("/api/overview", headers=headers).json()
            assert ov["incidents"]["total"] == 2
            assert ov["incidents"]["resolved"] == 1
            assert ov["incidents"]["pending"] == 1
            assert ov["incidents"]["potholes"] == 1
            assert ov["incidents"]["garbage"] == 1
            assert ov["detections"]["total_count"] == 2
            assert ov["detections"]["pothole_count"] == 1
            assert ov["detections"]["garbage_count"] == 1
            assert ov["detections"]["model_ready"] is True
            assert ov["detections"]["class_names"] == {"0": "garbage", "1": "pothole"}
            assert ov["detections"]["num_classes"] == 2
            assert len(ov["recent_detections"]) == 2
            assert ov["recent_detections"][0]["model_name"].startswith("yolo:cityscan_detector_v2.pt")
    finally:
        rt.shutdown()
