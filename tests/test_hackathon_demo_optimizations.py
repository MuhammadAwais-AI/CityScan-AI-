"""Regression tests for CityScan AI hackathon-demo optimizations."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.detection.cityscan_detector import CityScanDetector
from app.main import create_app
from app.runtime import AppRuntime
from app.services.verification_service import compare_evidence_frames, is_non_streamable_source

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_MODEL_PATH = PROJECT_ROOT / "models" / "cityscan_detector_v2.pt"


def _settings(tmp_path: Path, **overrides) -> Settings:
    params = dict(
        database_url=f"sqlite:///{(tmp_path / 'hack_demo.db').as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        cameras_config_path=str(tmp_path / "cameras.json"),
        yolo_model_path=str(REAL_MODEL_PATH),
        cv_device="cpu",
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="hack-demo-password-123",
        auth_secret_key="hack-demo-secret-key",
        incident_cooldown_seconds=300.0,
    )
    params.update(overrides)
    return Settings(**params)


class _Box:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
        self.cls = np.array([cls_id], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)
        self.xyxy = np.array([xyxy], dtype=np.float32)


class _StubModel:
    names = {0: "pothole", 1: "garbage"}

    def __init__(self) -> None:
        self.boxes: list[_Box] = []

    def predict(self, **_kwargs):
        return [SimpleNamespace(names=self.names, boxes=self.boxes)]


def _jpg(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def _login(client: TestClient) -> dict[str, str]:
    res = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "hack-demo-password-123"},
    )
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_is_non_streamable_source() -> None:
    assert is_non_streamable_source("data/uploads/image_tests/sample.jpg") is True
    assert is_non_streamable_source("C:/x/y.PNG") is True
    assert is_non_streamable_source("manual://MANUAL_01") is True
    assert is_non_streamable_source("") is True
    assert is_non_streamable_source("data/test_videos/city_test_1.mp4") is False
    assert is_non_streamable_source("rtsp://user:pass@127.0.0.1:8554/stream") is False


def test_background_similarity_allows_cleaned_defect_and_rejects_different_scene(tmp_path: Path) -> None:
    street = np.zeros((480, 640, 3), dtype=np.uint8)
    street[:200, :] = [180, 165, 150]   # sky/building
    street[200:260, :] = [120, 120, 118]  # sidewalk
    street[260:, :] = [75, 76, 80]       # asphalt road
    cv2.rectangle(street, (40, 360), (140, 380), (220, 220, 220), -1)

    before = street.copy()
    # Add a high-contrast colorful garbage pile inside the bounding box
    before[180:360, 200:420] = [10, 220, 250]
    after_cleaned = street.copy()
    # Completely different scene
    wrong_scene = np.full((480, 640, 3), (20, 210, 20), dtype=np.uint8)

    orig_path = tmp_path / "before.jpg"
    cv2.imwrite(str(orig_path), before)
    bbox_json = "[[200, 180, 420, 360]]"

    cleaned_sim = compare_evidence_frames(orig_path, after_cleaned, bbox_json)
    wrong_sim = compare_evidence_frames(orig_path, wrong_scene, bbox_json)

    assert cleaned_sim is not None and cleaned_sim >= 0.85
    assert wrong_sim is not None and wrong_sim < 0.60


def test_demo_workflow_persistence_scheduler_skip_csv_filters_and_before_after_upload(tmp_path: Path) -> None:
    stub = _StubModel()
    det = CityScanDetector(model_path=REAL_MODEL_PATH, model_loader=lambda _p: stub)
    cfg = _settings(tmp_path)
    rt = AppRuntime(settings=cfg, detector=det)
    app = create_app(settings=cfg, runtime=rt, auto_start=False)

    rng = np.random.default_rng(11)
    scene = rng.integers(75, 165, size=(480, 640, 3), dtype=np.uint8)
    before_img = scene.copy()
    before_img[150:320, 180:380] = [15, 200, 240]

    try:
        with TestClient(app) as client:
            h = _login(client)

            # 1. Create incident from static image upload
            stub.boxes = [_Box(0, 0.91, [180, 150, 380, 320])]
            up = client.post(
                "/api/uploads/image",
                headers=h,
                files={"file": ("pothole.jpg", io.BytesIO(_jpg(before_img)), "image/jpeg")},
                data={"camera_id": "SIM_IMG_DEMO", "location": "Demo Ave", "create_incident": "true"},
            )
            assert up.status_code == 200
            inc = up.json()["created_incidents"][0]
            inc_id = inc["id"]
            assert inc["severity"] == "critical"
            assert inc["department_id"] == "dept-roads"

            # 2. Scheduler skips static-image source instead of failing with camera_unavailable
            past = datetime.now(timezone.utc) - timedelta(hours=25)
            ran = rt.verification_service.run_pending_verifications(now=past + timedelta(hours=48))
            assert ran == []
            assert rt.incident_service.get_incident(inc_id)["verification_outcome"] == "pending"

            # 3. Direct verify-now gives clear guidance (400) for static-image cameras
            vn = client.post(f"/api/incidents/{inc_id}/verify-now", headers=h)
            assert vn.status_code == 400
            assert "before/after" in vn.json()["detail"].lower()

            # 4. Assign team & verify team_name enrichment
            teams = client.get("/api/teams?department_id=dept-roads", headers=h).json()
            team_id = teams[0]["id"]
            assigned = client.patch(
                f"/api/incidents/{inc_id}/assign",
                headers=h,
                json={"team_id": team_id, "department_id": "dept-roads", "assigned_to": "Crew Alpha"},
            )
            assert assigned.status_code == 200
            detail = client.get(f"/api/incidents/{inc_id}", headers=h).json()
            assert detail["incident"]["team_name"] == teams[0]["name"]
            assert detail["incident"]["is_manual_upload_source"] is True

            # 5. Simulated 24h verification with both before_file and after file
            stub.boxes = []
            ver = client.post(
                f"/api/incidents/{inc_id}/verify-upload",
                headers=h,
                files={
                    "before_file": ("before.jpg", io.BytesIO(_jpg(before_img)), "image/jpeg"),
                    "file": ("after.jpg", io.BytesIO(_jpg(scene)), "image/jpeg"),
                },
                data={"evidence_source": "admin_upload_demo", "notes": "Patched road"},
            )
            assert ver.status_code == 200
            vbody = ver.json()
            assert vbody["verification"]["outcome"] == "apparently_resolved"
            assert vbody["before_evidence_path"] is not None
            assert vbody["before_annotated_path"] is not None

            # 6. Mark Verified Resolved and create a Rejected incident -> verify /api/overview counts
            upd = client.patch(
                f"/api/incidents/{inc_id}/status",
                headers=h,
                json={"status": "Verified Resolved"},
            )
            assert upd.status_code == 200
            man = client.post(
                "/api/incidents/manual",
                headers=h,
                json={"camera_id": "MANUAL_REJ", "location": "False Alarm St", "category": "street_litter"},
            ).json()
            client.patch(f"/api/incidents/{man['id']}/status", headers=h, json={"status": "Rejected"})

            ov = client.get("/api/overview", headers=h).json()
            assert ov["incidents"]["resolved"] == 1
            assert ov["incidents"]["rejected"] == 1
            assert ov["incidents"]["pending"] == 0

            # 7. CSV export respects team_id and search query q
            csv_res = client.get(f"/api/incidents/report/export?format=csv&team_id={team_id}&q=Demo", headers=h)
            assert csv_res.status_code == 200
            rows = list(csv.DictReader(io.StringIO(csv_res.text)))
            assert len(rows) == 1
            assert rows[0]["id"] == inc_id

            # 8. Save custom detection threshold
            thr = client.put(
                "/api/settings/thresholds",
                headers=h,
                json={"confidence_threshold": 0.62, "iou_threshold": 0.42, "incident_cooldown_seconds": 120},
            )
            assert thr.status_code == 200
    finally:
        rt.shutdown()

    # 9. Restart runtime against same SQLite DB -> verify persisted thresholds reload
    stub2 = _StubModel()
    det2 = CityScanDetector(model_path=REAL_MODEL_PATH, model_loader=lambda _p: stub2)
    rt2 = AppRuntime(settings=_settings(tmp_path), detector=det2)
    try:
        assert rt2.settings.confidence_threshold == 0.62
        assert rt2.settings.iou_threshold == 0.42
        assert rt2.settings.incident_cooldown_seconds == 120.0
        assert rt2.detector._conf == 0.62
    finally:
        rt2.shutdown()
