"""End-to-end tests (Tests A-I) for the department-ready CityScan AI platform."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.detection.cityscan_detector import CityScanDetector
from app.main import create_app
from app.runtime import AppRuntime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_MODEL_PATH = PROJECT_ROOT / "models" / "cityscan_detector_v2.pt"


def _settings(tmp_path: Path, **overrides) -> Settings:
    params = dict(
        database_url=f"sqlite:///{(tmp_path / 'dept_platform.db').as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        cameras_config_path=str(tmp_path / "cameras.json"),
        yolo_model_path=str(REAL_MODEL_PATH),
        cv_device="auto",
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="dept-strong-password-123",
        auth_secret_key="dept-secret-key-for-testing-only",
        incident_cooldown_seconds=300.0,
    )
    params.update(overrides)
    return Settings(**params)


class _Box:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
        self.cls = np.array([cls_id], dtype=np.float32)
        self.conf = np.array([conf], dtype=np.float32)
        self.xyxy = np.array([xyxy], dtype=np.float32)


class _SwitchableStubModel:
    names = {0: "pothole", 1: "garbage"}

    def __init__(self) -> None:
        self.boxes: list[_Box] = []

    def predict(self, **_kwargs):
        return [SimpleNamespace(names=self.names, boxes=self.boxes)]


def _login(client: TestClient, username: str, password: str) -> dict[str, str]:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _jpg_bytes(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def test_tests_a_through_f_and_i_end_to_end(tmp_path: Path) -> None:
    stub = _SwitchableStubModel()
    det = CityScanDetector(model_path=REAL_MODEL_PATH, model_loader=lambda _p: stub)
    cfg = _settings(tmp_path)
    rt = AppRuntime(settings=cfg, detector=det)
    app = create_app(settings=cfg, runtime=rt, auto_start=False)

    # Create a textured mid-brightness scene so frame quality and similarity checks are realistic
    rng = np.random.default_rng(42)
    scene_img = rng.integers(80, 170, size=(480, 640, 3), dtype=np.uint8)
    dark_img = np.zeros((480, 640, 3), dtype=np.uint8)
    different_scene = np.empty((480, 640, 3), dtype=np.uint8)
    different_scene[:, :, 0] = rng.integers(0, 30, size=(480, 640), dtype=np.uint8)
    different_scene[:, :, 1] = rng.integers(180, 240, size=(480, 640), dtype=np.uint8)
    different_scene[:, :, 2] = rng.integers(0, 30, size=(480, 640), dtype=np.uint8)

    try:
        with TestClient(app) as client:
            h = _login(client, "admin", "dept-strong-password-123")

            # Verify default municipal departments seeded
            depts = client.get("/api/departments", headers=h).json()
            dept_ids = {d["id"] for d in depts}
            assert {"dept-sanitation", "dept-roads", "dept-municipal", "dept-inspection", "dept-admin"}.issubset(dept_ids)

            # TEST A: Pothole detection -> auto-routes to Road Maintenance, severity rule, evidence saved
            stub.boxes = [_Box(0, 0.90, [100, 100, 400, 360])]  # large box -> critical
            res_a = client.post(
                "/api/uploads/image",
                headers=h,
                files={"file": ("pothole.jpg", io.BytesIO(_jpg_bytes(scene_img)), "image/jpeg")},
                data={"camera_id": "SIM_ROAD_01", "location": "Main Blvd", "create_incident": "true"},
            )
            assert res_a.status_code == 200
            body_a = res_a.json()
            assert body_a["pothole_count"] == 1
            assert len(body_a["created_incidents"]) == 1
            pothole_inc = body_a["created_incidents"][0]
            assert pothole_inc["department_id"] == "dept-roads"
            assert pothole_inc["detection_class"] == "pothole"
            assert pothole_inc["severity"] == "critical"
            assert pothole_inc["affected_area_pct"] > 12.0
            assert Path(pothole_inc["evidence_path"]).is_file()
            assert Path(pothole_inc["annotated_evidence_path"]).is_file()

            # TEST D: Duplicate prevention on repeated pothole image
            res_dup = client.post(
                "/api/uploads/image",
                headers=h,
                files={"file": ("pothole2.jpg", io.BytesIO(_jpg_bytes(scene_img)), "image/jpeg")},
                data={"camera_id": "SIM_ROAD_01", "location": "Main Blvd", "create_incident": "true"},
            )
            assert res_dup.status_code == 200
            assert res_dup.json()["created_incidents"] == []

            # TEST B: Garbage detection -> auto-routes to Sanitation Department
            stub.boxes = [_Box(1, 0.82, [120, 120, 260, 260])]
            res_b = client.post(
                "/api/uploads/image",
                headers=h,
                files={"file": ("garbage.jpg", io.BytesIO(_jpg_bytes(scene_img)), "image/jpeg")},
                data={"camera_id": "SIM_SAN_01", "location": "Market Gate", "create_incident": "true"},
            )
            assert res_b.status_code == 200
            garbage_inc = res_b.json()["created_incidents"][0]
            assert garbage_inc["department_id"] == "dept-sanitation"
            assert garbage_inc["detection_class"] == "garbage"

            # TEST C: Clean road -> zero detections, zero incidents
            stub.boxes = []
            res_c = client.post(
                "/api/uploads/image",
                headers=h,
                files={"file": ("clean.jpg", io.BytesIO(_jpg_bytes(scene_img)), "image/jpeg")},
                data={"camera_id": "SIM_CLEAN_01", "location": "Clean Ave", "create_incident": "true"},
            )
            assert res_c.status_code == 200
            assert res_c.json()["total_detections"] == 0
            assert res_c.json()["created_incidents"] == []

            # TEST E: Create department & team, assign garbage incident, verify workload
            new_dept = client.post(
                "/api/departments",
                headers=h,
                json={"code": "DRAIN", "name": "Drainage & Flood Control"},
            )
            assert new_dept.status_code == 201
            new_team = client.post(
                "/api/teams",
                headers=h,
                json={"department_id": "dept-sanitation", "name": "Rapid Sweep Unit", "zone": "Market"},
            )
            assert new_team.status_code == 201
            team_id = new_team.json()["id"]
            assign_res = client.patch(
                f"/api/incidents/{garbage_inc['id']}/assign",
                headers=h,
                json={
                    "assigned_to": "Rapid Sweep Unit",
                    "department_id": "dept-sanitation",
                    "team_id": team_id,
                    "notes": "Dispatched team",
                },
            )
            assert assign_res.status_code == 200
            assert assign_res.json()["team_id"] == team_id
            wl = client.get("/api/departments/workload", headers=h).json()
            assert any(t["id"] == team_id and t["workload"]["active"] == 1 for t in wl["teams"])

            # TEST F1: Demo verification with issue still detected -> Not Resolved / reopened
            stub.boxes = [_Box(0, 0.85, [100, 100, 400, 360])]
            v1 = client.post(
                f"/api/incidents/{pothole_inc['id']}/verify-upload",
                headers=h,
                files={"file": ("still_bad.jpg", io.BytesIO(_jpg_bytes(scene_img)), "image/jpeg")},
                data={"evidence_source": "admin_upload_demo", "notes": "Still cracked"},
            )
            assert v1.status_code == 200
            assert v1.json()["evidence_label"] == "ADMIN UPLOADED — DEMO MODE"
            assert v1.json()["verification"]["outcome"] == "still_present"
            assert v1.json()["incident"]["status"] == "Reopened"

            # TEST F2: Dark/unusable image -> Unable to Verify (never falsely resolved)
            stub.boxes = []
            v2 = client.post(
                f"/api/incidents/{pothole_inc['id']}/verify-upload",
                headers=h,
                files={"file": ("dark.jpg", io.BytesIO(_jpg_bytes(dark_img)), "image/jpeg")},
            )
            assert v2.status_code == 200
            assert v2.json()["verification"]["outcome"] == "unverified"
            assert v2.json()["incident"]["status"] != "Resolved"

            # TEST F3: Different scene (low similarity) -> uncertain (never falsely resolved)
            v3 = client.post(
                f"/api/incidents/{pothole_inc['id']}/verify-upload",
                headers=h,
                files={"file": ("wrong_cam.jpg", io.BytesIO(_jpg_bytes(different_scene)), "image/jpeg")},
            )
            assert v3.status_code == 200
            assert v3.json()["verification"]["outcome"] == "uncertain"

            # TEST F4: Same scene, no detections -> apparently_resolved (pending review)
            v4 = client.post(
                f"/api/incidents/{pothole_inc['id']}/verify-upload",
                headers=h,
                files={"file": ("fixed.jpg", io.BytesIO(_jpg_bytes(scene_img)), "image/jpeg")},
            )
            assert v4.status_code == 200
            assert v4.json()["verification"]["outcome"] == "apparently_resolved"
            assert v4.json()["incident"]["admin_review_status"] == "pending_review"

            # Manual confirm -> Resolved
            conf_res = client.post(f"/api/incidents/{pothole_inc['id']}/confirm-resolution", headers=h, json={"notes": "Inspected OK"})
            assert conf_res.status_code == 200
            assert conf_res.json()["status"] == "Resolved"

            # In-app notification read/unread
            notifs = client.get("/api/notifications/in-app", headers=h).json()
            assert notifs["unread_count"] >= 1
            read_all = client.post("/api/notifications/mark-all-read", headers=h).json()
            assert read_all["updated_count"] >= 1

            # Threshold settings save & read
            thr_save = client.put(
                "/api/settings/thresholds",
                headers=h,
                json={"confidence_threshold": 0.55, "iou_threshold": 0.40, "incident_cooldown_seconds": 180},
            )
            assert thr_save.status_code == 200
            assert client.get("/api/settings/thresholds", headers=h).json()["confidence_threshold"] == 0.55

            # Manual incident creation & edit
            man = client.post(
                "/api/incidents/manual",
                headers=h,
                json={"camera_id": "MANUAL_01", "location": "Park Rd", "category": "road_damage", "severity": "high"},
            )
            assert man.status_code == 201
            edit_res = client.patch(
                f"/api/incidents/{man.json()['id']}",
                headers=h,
                json={"severity": "critical", "admin_notes": "Escalated manually"},
            )
            assert edit_res.status_code == 200
            assert edit_res.json()["severity"] == "critical"

            # Search & filter incidents
            filtered = client.get("/api/incidents?severity=critical&q=Park", headers=h).json()
            assert len(filtered) == 1

            # System health includes disk telemetry
            sh = client.get("/api/system/health", headers=h).json()
            assert "disk" in sh and sh["disk"]["total_gb"] > 0

            # TEST I: Reporting (PDF, Excel XLSX, CSV, JSON, Analytics)
            analytics = client.get("/api/analytics/summary", headers=h).json()
            assert analytics["totals"]["total_incidents"] == 3
            assert "by_department" in analytics["charts"]
            assert "verification_outcomes" in analytics["charts"]

            pdf_res = client.get("/api/incidents/report/export?format=pdf", headers=h)
            assert pdf_res.status_code == 200
            assert pdf_res.headers["content-type"] == "application/pdf"
            assert pdf_res.content.startswith(b"%PDF-1.4")

            xlsx_res = client.get("/api/incidents/report/export?format=xlsx", headers=h)
            assert xlsx_res.status_code == 200
            with zipfile.ZipFile(io.BytesIO(xlsx_res.content)) as zf:
                assert "xl/worksheets/sheet1.xml" in zf.namelist()

            csv_res = client.get("/api/incidents/report/export?format=csv", headers=h)
            assert csv_res.status_code == 200
            assert "affected_area_pct" in csv_res.text
            assert "dept-strong-password-123" not in csv_res.text
    finally:
        rt.shutdown()


def test_tests_g_and_h_persistence_and_rbac_security(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    # Run 1: create department, user with inspection_officer role, manual incident
    rt1 = AppRuntime(settings=cfg)
    app1 = create_app(settings=cfg, runtime=rt1, auto_start=False)
    try:
        with TestClient(app1) as c1:
            # Unauthorized access blocked
            assert c1.get("/api/incidents").status_code == 401
            assert c1.post("/api/auth/login", json={"username": "admin", "password": "wrong"}).status_code == 401

            admin_h = _login(c1, "admin", "dept-strong-password-123")
            # Invalid upload format rejected
            bad_up = c1.post(
                "/api/uploads/image",
                headers=admin_h,
                files={"file": ("script.exe", io.BytesIO(b"MZbad"), "application/octet-stream")},
            )
            assert bad_up.status_code == 400

            # Create inspection_officer and viewer
            assert c1.post(
                "/api/users",
                headers=admin_h,
                json={"username": "inspector1", "password": "insp-password-1", "role": "inspection_officer"},
            ).status_code == 201
            assert c1.post(
                "/api/users",
                headers=admin_h,
                json={"username": "viewer1", "password": "view-password-1", "role": "viewer"},
            ).status_code == 201
            assert c1.post(
                "/api/incidents/manual",
                headers=admin_h,
                json={"camera_id": "PERSIST_01", "location": "Station Rd", "category": "garbage_accumulation"},
            ).status_code == 201

            # RBAC checks
            viewer_h = _login(c1, "viewer1", "view-password-1")
            assert viewer_h
            assert c1.post(
                "/api/incidents/manual",
                headers=viewer_h,
                json={"camera_id": "X1", "location": "X", "category": "road_damage"},
            ).status_code == 403
            insp_h = _login(c1, "inspector1", "insp-password-1")
            assert c1.get("/api/users", headers=insp_h).status_code == 403

            # Deactivate viewer -> login fails
            assert c1.patch("/api/users/viewer1/status", headers=admin_h, json={"is_active": False}).status_code == 200
            assert c1.post("/api/auth/login", json={"username": "viewer1", "password": "view-password-1"}).status_code == 401

            # Password reset for inspector1
            assert c1.post("/api/users/inspector1/reset-password", headers=admin_h, json={"new_password": "new-insp-password"}).status_code == 200
            assert c1.post("/api/auth/login", json={"username": "inspector1", "password": "insp-password-1"}).status_code == 401
            assert _login(c1, "inspector1", "new-insp-password")
    finally:
        rt1.shutdown()

    # Run 2 (simulated restart): verify full DB persistence
    rt2 = AppRuntime(settings=cfg)
    app2 = create_app(settings=cfg, runtime=rt2, auto_start=False)
    try:
        with TestClient(app2) as c2:
            admin_h2 = _login(c2, "admin", "dept-strong-password-123")
            incs = c2.get("/api/incidents", headers=admin_h2).json()
            assert any(i["camera_id"] == "PERSIST_01" for i in incs)
            users = {u["username"]: u for u in c2.get("/api/users", headers=admin_h2).json()}
            assert "inspector1" in users and users["viewer1"]["is_active"] is False
            depts = c2.get("/api/departments", headers=admin_h2).json()
            assert len(depts) >= 5
    finally:
        rt2.shutdown()
