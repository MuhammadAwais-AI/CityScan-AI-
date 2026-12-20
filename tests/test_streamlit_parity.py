"""End-to-end feature-parity tests for Streamlit Cloud app and shared backend helpers."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import Detection
from app.database.models import Camera, IncidentStatus
from app.database.session import session_scope
from app.runtime import AppRuntime
from app.security import hash_password
from app.services.auth_service import (
    ADMIN_ROLES,
    OPERATOR_ROLES,
    VERIFIER_ROLES,
    VIEWER_ROLES,
    authenticate_credentials,
    has_role,
    verify_session_token,
)
from app.services.report_service import (
    compute_analytics_summary,
    generate_csv_report,
    generate_pdf_report,
    generate_xlsx_report,
)


def _make_runtime(tmp_path: Path, *, use_real_model: bool = False) -> AppRuntime:
    model_path = (
        Path(__file__).resolve().parent.parent / "models" / "cityscan_detector_v2.pt"
        if use_real_model
        else tmp_path / "missing.pt"
    )
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'test_parity.db').as_posix()}",
        evidence_dir=(tmp_path / "evidence").as_posix(),
        uploads_dir=(tmp_path / "uploads").as_posix(),
        cameras_config_path=(tmp_path / "cameras.json").as_posix(),
        yolo_model_path=model_path.as_posix(),
        yolo_model_profile="cleanliness_custom",
        yolo_allow_coco_fallback=False,
        cv_device="cpu",
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        demo_mode=True,
        admin_username="admin",
        admin_password="test-strong-password",
        auth_secret_key="test-secret-key-for-parity",
    )
    return AppRuntime(settings=settings)


def test_auth_service_login_rbac_and_audit(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    try:
        # Wrong password fails honestly
        bad = authenticate_credentials(rt, "admin", "wrong-password")
        assert not bad.authenticated
        assert bad.access_token == ""

        # Valid admin login issues verifiable token
        ok = authenticate_credentials(rt, "admin", "test-strong-password")
        assert ok.authenticated
        assert ok.role == "admin"
        payload = verify_session_token(rt, ok.access_token)
        assert payload is not None
        assert payload["sub"] == "admin"
        assert has_role(payload, ADMIN_ROLES)
        assert has_role(payload, OPERATOR_ROLES)
        assert has_role(payload, VERIFIER_ROLES)
        assert has_role(payload, VIEWER_ROLES)

        # Forged token rejected
        assert verify_session_token(rt, "forged.token") is None

        # Create viewer user and verify RBAC restrictions
        rt.user_repo.upsert_user(
            username="viewer1",
            password_hash=hash_password("viewerpass123"),
            role_name="viewer",
            is_active=True,
        )
        v_ok = authenticate_credentials(rt, "viewer1", "viewerpass123")
        assert v_ok.authenticated
        v_payload = verify_session_token(rt, v_ok.access_token)
        assert has_role(v_payload, VIEWER_ROLES)
        assert not has_role(v_payload, ADMIN_ROLES)
        assert not has_role(v_payload, OPERATOR_ROLES)
        assert not has_role(v_payload, VERIFIER_ROLES)

        # Deactivated user blocked
        rt.user_repo.set_active("viewer1", False)
        v_blocked = authenticate_credentials(rt, "viewer1", "viewerpass123")
        assert not v_blocked.authenticated

        # Audit logs recorded login_failed and login_success
        logs = rt.audit_repo.list_logs(limit=20)
        actions = {row["action"] for row in logs}
        assert "login_failed" in actions
        assert "login_success" in actions
    finally:
        rt.shutdown()


def test_camera_management_add_edit_preserves_rtsp_secret_and_delete(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    try:
        raw_url = "rtsp://camuser:SuperSecret123@192.168.1.50:554/stream1"
        created = rt.camera_manager.register_camera(
            camera_id="cam-rtsp-01",
            name="Market Gate North",
            source=raw_url,
            location="Main Market",
            source_type=SourceType.RTSP,
            camera_group="zone-a",
            latitude=28.6139,
            longitude=77.2090,
            is_active=True,
            ingestion_backend="opencv",
            sampling_interval_seconds=5.0,
        )
        assert "SuperSecret123" not in created["masked_source"]
        assert "***" in created["masked_source"]
        assert created["is_simulated"] is False

        # Edit metadata WITHOUT replacing RTSP URL -> must preserve raw password!
        updated = rt.camera_manager.update_camera(
            "cam-rtsp-01",
            name="Market Gate North v2",
            source=None,
            location="Main Market Updated",
            camera_group="zone-b",
            latitude=28.6200,
            longitude=77.2100,
            update_coordinates=True,
            sampling_interval_seconds=10.0,
        )
        assert updated is not None
        assert updated["name"] == "Market Gate North v2"
        assert updated["camera_group"] == "zone-b"
        assert updated["sampling_interval_seconds"] == 10.0
        assert "SuperSecret123" not in updated["masked_source"]

        with session_scope(rt.session_factory) as session:
            db_cam = session.get(Camera, "cam-rtsp-01")
            assert db_cam is not None
            assert db_cam.rtsp_url == raw_url  # Raw credential preserved!

        # Replace RTSP URL explicitly
        replaced = rt.camera_manager.update_camera(
            "cam-rtsp-01",
            source="rtsp://admin:NewPass456@10.0.0.8:554/live",
        )
        assert replaced is not None
        assert "NewPass456" not in replaced["masked_source"]
        assert "10.0.0.8" in replaced["masked_source"]

        # Invalid ID rejected
        with pytest.raises(ValueError):
            rt.camera_manager.register_camera(
                camera_id="../bad",
                name="Bad",
                source="0",
                location="Nowhere",
            )

        # Delete removes camera
        assert rt.camera_manager.remove_camera("cam-rtsp-01") is True
        assert rt.camera_manager.get_camera("cam-rtsp-01") is None
        assert rt.camera_manager.remove_camera("cam-rtsp-01") is False
    finally:
        rt.shutdown()


def test_incidents_verification_stats_and_exports(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    try:
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        cv2.rectangle(frame, (40, 40), (140, 140), (30, 80, 200), -1)
        pkt = FramePacket(
            camera_id="SIM_IMG_01",
            frame=frame,
            captured_at=datetime.now(timezone.utc),
            source_type=SourceType.SIMULATED,
            is_simulated=True,
            width=320,
            height=240,
            frame_index=1,
        )
        img_path = tmp_path / "uploads" / "sample.jpg"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_path), frame)
        rt.camera_manager.register_camera(
            camera_id="SIM_IMG_01",
            name="Simulated Image",
            source=img_path.as_posix(),
            location="Ward 4 Road",
            source_type=SourceType.SIMULATED,
            is_active=False,
        )
        assert rt.verification_service.is_manual_upload_camera("SIM_IMG_01") is True

        dets = [
            Detection(
                category="road_damage",
                label="pothole",
                confidence=0.88,
                severity="high",
                bbox=(40, 40, 140, 140),
            )
        ]
        results = rt.incident_service.record_detections(pkt, "Ward 4 Road", dets)
        assert len(results) == 1 and results[0].created
        inc_id = results[0].incident["id"]

        # Original + annotated evidence images exist and load through storage service
        orig_path = results[0].incident["evidence_path"]
        ann_path = results[0].incident["annotated_evidence_path"]
        assert Path(orig_path).is_file()
        assert Path(ann_path).is_file()
        assert rt.storage_service.read_evidence_bytes(orig_path) is not None
        assert rt.storage_service.read_evidence_bytes(ann_path) is not None

        # Update severity, status, department, team, assignee + notification
        rt.incident_service.update_incident(
            inc_id,
            severity="critical",
            department_id="dept-roads",
            team_id="team-road-1",
            assigned_to="Crew Lead A",
            admin_notes="Dispatch immediately",
        )
        updated = rt.incident_service.update_status(
            inc_id, IncidentStatus.IN_PROGRESS.value, admin_notes="Team en route"
        )
        assert updated is not None
        assert updated["severity"] == "critical"
        assert updated["status"] == IncidentStatus.IN_PROGRESS.value
        assert updated["assigned_to"] == "Crew Lead A"
        rt.notification_service.notify_incident_assigned(updated, "Crew Lead A")
        notifs = rt.notification_service.list_notifications(incident_id=inc_id)
        assert len(notifs) >= 1

        # Simulated 24h verification with uploaded before/after frames
        ver_res = rt.verification_service.verify_with_uploaded_evidence(
            incident_id=inc_id,
            frame=frame,
            before_frame=frame,
            evidence_source="admin_upload_demo",
            notes="After repair test photo",
            actor="admin",
        )
        assert ver_res is not None
        assert ver_res["evidence_label"] == "ADMIN UPLOADED — DEMO MODE"
        assert ver_res["verification"]["outcome"] in (
            "apparently_resolved",
            "still_present",
            "uncertain",
            "unverified",
        )

        # Admin confirm resolution
        confirmed = rt.verification_service.admin_confirm_resolution(inc_id, notes="Verified clean")
        assert confirmed is not None
        assert confirmed["status"] == IncidentStatus.RESOLVED.value

        # Analytics summary + CSV / XLSX / PDF export
        incidents = rt.incident_service.list_incidents()
        depts = rt.dept_repo.list_departments()
        dept_names = {str(d["id"]): str(d["name"]) for d in depts}
        summary = compute_analytics_summary(
            incidents=incidents,
            cameras=rt.camera_manager.list_cameras(),
            jobs=rt.verification_service.list_scheduled_jobs(),
            verifications=rt.verification_service.list_verifications(),
            departments=depts,
            detection_stats=rt.incident_repo.count_detection_stats(),
        )
        assert summary["totals"]["total_incidents"] == 1

        csv_text = generate_csv_report(incidents, dept_names=dept_names)
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(rows) == 1
        assert rows[0]["id"] == inc_id
        assert rows[0]["severity"] == "critical"
        assert rows[0]["assigned_to"] == "Crew Lead A"

        xlsx_bytes = generate_xlsx_report(incidents, dept_names=dept_names)
        assert len(xlsx_bytes) > 500

        pdf_bytes = generate_pdf_report(
            title="CityScan AI Test",
            subtitle="Test export",
            summary=summary,
            incidents=incidents,
            dept_names=dept_names,
        )
        assert pdf_bytes.startswith(b"%PDF")
    finally:
        rt.shutdown()


def test_real_yolo_model_loads_without_fabricating(tmp_path: Path) -> None:
    model_file = Path(__file__).resolve().parent.parent / "models" / "cityscan_detector_v2.pt"
    if not model_file.is_file():
        pytest.skip("cityscan_detector_v2.pt not present")
    rt = _make_runtime(tmp_path, use_real_model=True)
    try:
        assert rt.detector.is_ready
        classes = getattr(rt.detector, "class_names", {})
        assert classes == {0: "garbage", 1: "pothole"}
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        pkt = FramePacket(
            camera_id="SIM_BLANK",
            frame=blank,
            captured_at=datetime.now(timezone.utc),
            source_type=SourceType.SIMULATED,
            is_simulated=True,
            width=640,
            height=480,
            frame_index=1,
        )
        dets = rt.detector.detect_raw(pkt)
        assert isinstance(dets, list)
        assert len(dets) == 0
    finally:
        rt.shutdown()


def test_streamlit_apptest_login_rbac_and_all_tabs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "apptest.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "test-strong-password")
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-for-apptest")
    monkeypatch.setenv("CV_DEVICE", "cpu")
    monkeypatch.setenv("DEMO_MODE", "true")

    # Seed viewer account in isolated temp DB
    rt_seed = _make_runtime(tmp_path, use_real_model=False)
    rt_seed.shutdown()
    seed_settings = Settings(
        database_url=f"sqlite:///{db_file.as_posix()}",
        evidence_dir=(tmp_path / "evidence").as_posix(),
        uploads_dir=(tmp_path / "uploads").as_posix(),
        yolo_model_path=(tmp_path / "missing.pt").as_posix(),
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="test-strong-password",
        auth_secret_key="test-secret-key-for-apptest",
    )
    rt = AppRuntime(settings=seed_settings)
    rt.user_repo.upsert_user(
        username="viewer_test",
        password_hash=hash_password("viewerpass123"),
        role_name="viewer",
        is_active=True,
    )
    rt.camera_manager.register_camera(
        camera_id="cam-geo-01",
        name="Geo RTSP Cam",
        source="rtsp://user:secret@127.0.0.1:554/stream1",
        location="City Center",
        source_type=SourceType.RTSP,
        latitude=28.6139,
        longitude=77.2090,
        is_active=False,
    )
    rt.incident_service.create_manual_incident(
        camera_id="cam-geo-01",
        location="City Center",
        category="road_damage",
        severity="high",
        is_simulated=True,
    )
    rt.shutdown()

    st.cache_resource.clear()
    try:
        at = AppTest.from_file(
            str(Path(__file__).resolve().parent.parent / "streamlit_app.py"),
            default_timeout=45,
        )
        # 1. Unauthenticated view shows login gate only (no tabs exposed)
        at.run()
        assert not at.exception
        assert len(at.tabs) == 0
        assert any("Sign In" in t.value for t in at.title)

        # 2. Wrong password rejected
        at.text_input[0].input("admin")
        at.text_input[1].input("wrongpass")
        at.button[0].click().run()
        assert not at.exception
        assert len(at.tabs) == 0
        assert any("Invalid" in e.value for e in at.error)

        # 3. Valid viewer login unlocks 6 tabs (NO Admin Dashboard tab!)
        at.text_input[0].input("viewer_test")
        at.text_input[1].input("viewerpass123")
        at.button[0].click().run()
        assert not at.exception
        tab_labels = [t.label for t in at.tabs]
        assert any("Overview" in lbl for lbl in tab_labels)
        assert any("Live Monitoring" in lbl for lbl in tab_labels)
        assert any("Camera Management" in lbl for lbl in tab_labels)
        assert any("Evidence Gallery" in lbl for lbl in tab_labels)
        assert any("Manage & Assign" in lbl for lbl in tab_labels)
        assert any("24h Verification" in lbl for lbl in tab_labels)
        assert not any("Admin Dashboard" in lbl for lbl in tab_labels)

        # 4. Sign out returns to login gate
        sign_out_btn = [b for b in at.sidebar.button if "Sign Out" in b.label][0]
        sign_out_btn.click().run()
        assert not at.exception
        assert len(at.tabs) == 0

        # 5. Valid admin login unlocks ALL 7 tabs including protected Admin Dashboard
        at.text_input[0].input("admin")
        at.text_input[1].input("test-strong-password")
        at.button[0].click().run()
        assert not at.exception
        admin_tabs = [t.label for t in at.tabs]
        assert any("Admin Dashboard" in lbl for lbl in admin_tabs)
        # No raw RTSP secret leaked anywhere in rendered markdown/caption/text
        rendered_text = " ".join(
            [m.value for m in at.markdown] + [c.value for c in at.caption]
        )
        assert "user:secret@" not in rendered_text
    finally:
        st.cache_resource.clear()
