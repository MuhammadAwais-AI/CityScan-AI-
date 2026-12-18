"""Phase 6 & 7 tests: FastAPI dashboard API, auth, security, and full end-to-end workflow."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.cv_engine.detector import YOLODetector
from app.database.models import IncidentStatus, ScheduledJob, VerificationOutcome
from app.database.session import session_scope
from app.main import create_app
from app.runtime import AppRuntime


class _Box:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
        self.cls = np.array([cls_id], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)
        self.xyxy = np.array([xyxy], dtype=np.float32)


class _DynamicSceneModel:
    """Stub YOLO model: detects litter initially, then clean after `cleaned` flag is flipped."""

    def __init__(self) -> None:
        self.names = {0: "garbage_pile"}
        self.cleaned = False

    def predict(self, source, conf: float, iou: float, device: str, verbose: bool = False):
        boxes = [] if self.cleaned else [_Box(0, 0.91, [80, 90, 260, 240])]
        return [SimpleNamespace(names=self.names, boxes=boxes)]


def _make_sample_video(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    assert writer.isOpened()
    rng = np.random.default_rng(42)
    for _ in range(4):
        writer.write(rng.integers(60, 200, size=(240, 320, 3), dtype=np.uint8))
    writer.release()
    return path


def _make_runtime(tmp_path: Path, model_stub: _DynamicSceneModel | None = None):
    db_path = tmp_path / "e2e.db"
    weights = tmp_path / "garbage_detector.pt"
    weights.write_bytes(b"stub-weights")

    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        yolo_model_path=str(weights),
        confidence_threshold=0.45,
        detection_confirmation_frames=2,
        detection_confirmation_window_seconds=30.0,
        camera_sampling_interval_seconds=0.05,
        monitoring_poll_tick_seconds=0.02,
        verification_poll_interval_seconds=0.05,
        verification_frame_delay_seconds=0.0,
        verification_sample_frames=3,
        incident_cooldown_seconds=300.0,
        demo_mode=True,
        demo_verification_interval_seconds=120.0,
        notification_mode="simulated",
        admin_username="admin",
        admin_password="strong-test-password",
        auth_secret_key="test-hmac-secret-key",
        auto_start_monitoring=False,
    )
    detector = None
    if model_stub is not None:
        detector = YOLODetector(
            model_path=weights,
            confidence_threshold=0.45,
            confirmation_frames=2,
            confirmation_window_seconds=30.0,
            model_loader=lambda _p: model_stub,
        )
    runtime = AppRuntime(settings=settings, detector=detector)
    return settings, runtime


def test_dashboard_auth_and_camera_credential_protection(tmp_path: Path) -> None:
    _settings, runtime = _make_runtime(tmp_path, _DynamicSceneModel())
    app = create_app(settings=runtime.settings, runtime=runtime, auto_start=False)
    try:
        with TestClient(app) as client:
            # Public endpoints
            assert client.get("/").status_code == 200
            assert client.get("/static/styles.css").status_code == 200
            assert client.get("/static/app.js").status_code == 200
            assert client.get("/api/health").json()["status"] == "ok"

            # Protected routes reject unauthenticated access
            assert client.get("/api/overview").status_code == 401
            assert client.get("/api/cameras").status_code == 401
            assert client.post("/api/auth/login", json={"username": "admin", "password": "wrong"}).status_code == 401

            # Login succeeds
            login = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "strong-test-password"},
            )
            assert login.status_code == 200
            token = login.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            assert client.get("/api/auth/me", headers=headers).json()["username"] == "admin"

            # Register RTSP camera with embedded password; API must never return password
            cam_resp = client.post(
                "/api/cameras",
                headers=headers,
                json={
                    "id": "cam-ward-9",
                    "name": "Ward 9 Corner",
                    "source": "rtsp://operator:UltraSecretPwd@10.0.0.9:554/stream1",
                    "location": "Ward 9 Market",
                    "latitude": 28.6139,
                    "longitude": 77.2090,
                    "connect_now": False,
                },
            )
            assert cam_resp.status_code == 201
            assert "UltraSecretPwd" not in cam_resp.text
            assert cam_resp.json()["masked_source"] == "rtsp://operator:***@10.0.0.9:554/stream1"

            # Path traversal check on evidence endpoint
            assert client.get(
                "/api/evidence/file",
                params={"path": "../../.env.example"},
                headers=headers,
            ).status_code == 404

            # Delete camera
            assert client.delete("/api/cameras/cam-ward-9", headers=headers).status_code == 200
            assert client.delete("/api/cameras/cam-ward-9", headers=headers).status_code == 404
    finally:
        runtime.shutdown()


def test_complete_end_to_end_workflow_through_api_and_workers(tmp_path: Path) -> None:
    model_stub = _DynamicSceneModel()
    _settings, runtime = _make_runtime(tmp_path, model_stub)
    video_path = _make_sample_video(tmp_path / "street_demo.avi")
    app = create_app(settings=runtime.settings, runtime=runtime, auto_start=False)

    try:
        with TestClient(app) as client:
            token = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "strong-test-password"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # 1. Upload simulated street video & register camera
            with video_path.open("rb") as fh:
                up = client.post(
                    "/api/uploads/video",
                    headers=headers,
                    files={"file": ("street_demo.avi", fh, "video/x-msvideo")},
                    data={
                        "camera_id": "demo-street-01",
                        "camera_name": "Demo Street Cam",
                        "location": "Hackathon Ward 1",
                        "latitude": "28.6139",
                        "longitude": "77.2090",
                        "register_camera": "true",
                    },
                )
            assert up.status_code == 201
            assert up.json()["camera"]["is_simulated"] is True

            # 2. Start continuous monitoring -> AI detects garbage -> incident + alert + 24h job created
            assert client.post("/api/monitoring/start", headers=headers).status_code == 200
            deadline = time.monotonic() + 4.0
            incidents = []
            while time.monotonic() < deadline:
                incidents = client.get("/api/incidents", headers=headers).json()
                if (
                    len(incidents) >= 1
                    and incidents[0]["status"] == IncidentStatus.REPORTED.value
                    and runtime.monitoring_worker.get_stats()["frames_sampled"] >= 3
                ):
                    break
                time.sleep(0.05)

            assert len(incidents) == 1
            inc = incidents[0]
            assert inc["category"] == "garbage_accumulation"
            assert inc["status"] == IncidentStatus.REPORTED.value
            assert inc["is_simulated"] is True

            # Verify preview & evidence serving work
            assert client.get(f"/api/cameras/demo-street-01/preview", headers=headers).status_code == 200
            assert (
                client.get("/api/evidence/file", params={"path": inc["evidence_path"]}, headers=headers).status_code
                == 200
            )

            # Verify initial authority alert recorded
            notifs = client.get("/api/notifications", params={"incident_id": inc["id"]}, headers=headers).json()
            assert len(notifs) == 1
            assert notifs[0]["notification_type"] == "new_incident"

            # 3. Simulate street cleaned + advance scheduled job due time so scheduler executes verification
            model_stub.cleaned = True
            with session_scope(runtime.session_factory) as session:
                job = session.query(ScheduledJob).filter_by(incident_id=inc["id"]).first()
                assert job is not None
                job.scheduled_at = datetime.now(timezone.utc) - timedelta(seconds=1)

            deadline = time.monotonic() + 4.0
            ver_data = {}
            detail = {}
            while time.monotonic() < deadline:
                ver_data = client.get("/api/verifications", params={"incident_id": inc["id"]}, headers=headers).json()
                if ver_data.get("history"):
                    detail = client.get(f"/api/incidents/{inc['id']}", headers=headers).json()
                    notif_types = {n["notification_type"] for n in detail.get("notifications", [])}
                    if {"new_incident", "incident_resolved"}.issubset(notif_types):
                        break
                time.sleep(0.05)

            assert len(ver_data["history"]) == 1
            assert ver_data["history"][0]["outcome"] == VerificationOutcome.APPARENTLY_RESOLVED.value

            # 4. Incident detail reflects Resolved + resolution notification sent
            assert detail["incident"]["status"] == IncidentStatus.RESOLVED.value
            notif_types = {n["notification_type"] for n in detail["notifications"]}
            assert {"new_incident", "incident_resolved"}.issubset(notif_types)

            # 5. Overview, System Health, and CSV/JSON reports
            overview = client.get("/api/overview", headers=headers).json()
            assert overview["cameras"]["total"] == 1
            assert overview["incidents"]["resolved"] == 1

            sys_health = client.get("/api/system/health", headers=headers).json()
            assert sys_health["worker"]["is_running"] is True
            assert sys_health["scheduler_running"] is True

            csv_resp = client.get("/api/incidents/report/export", params={"format": "csv"}, headers=headers)
            assert csv_resp.status_code == 200
            assert inc["id"] in csv_resp.text

            # 6. Admin reject resolution -> reopens incident
            rej = client.post(
                f"/api/incidents/{inc['id']}/reject-resolution",
                headers=headers,
                json={"notes": "Manual inspection spotted remaining bags."},
            )
            assert rej.status_code == 200
            assert rej.json()["status"] == IncidentStatus.REOPENED.value

            # 7. Stop monitoring cleanly
            stop_resp = client.post("/api/monitoring/stop", headers=headers).json()
            assert stop_resp["monitoring_running"] is False
            assert stop_resp["scheduler_running"] is False
    finally:
        runtime.shutdown()
