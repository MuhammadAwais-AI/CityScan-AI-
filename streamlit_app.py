"""Streamlit entry point for CityScan AI with full FastAPI feature parity.

Reuses the existing trained YOLO model (models/cityscan_detector_v2.pt), SQLite/PostgreSQL
database, AppRuntime, CameraManager, IncidentService, VerificationService,
NotificationService, auth_service, and report_service without duplicating backend
business logic or modifying the FastAPI API server.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cityscan_detector_v2.pt"
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "cityscan.db"
EVIDENCE_DIR = DATA_DIR / "evidence"
UPLOADS_DIR = DATA_DIR / "uploads"

# Ensure Linux-compatible relative runtime paths before importing app settings/runtime
os.environ.setdefault("DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}")
os.environ.setdefault("EVIDENCE_DIR", EVIDENCE_DIR.as_posix())
os.environ.setdefault("UPLOADS_DIR", UPLOADS_DIR.as_posix())
os.environ.setdefault("YOLO_MODEL_PATH", MODEL_PATH.as_posix())
os.environ.setdefault("YOLO_MODEL_PROFILE", "cleanliness_custom")
os.environ.setdefault("YOLO_ALLOW_COCO_FALLBACK", "false")
os.environ.setdefault("CV_DEVICE", "cpu")
os.environ.setdefault("REDIS_ENABLED", "false")
os.environ.setdefault("STORAGE_BACKEND", "local")
os.environ.setdefault("AUTO_START_MONITORING", "false")
os.environ.setdefault("DEMO_MODE", "true")

from app.config import Settings
from app.cv_engine.camera_stream import ConnectionStatus, FramePacket, SourceType
from app.cv_engine.detector import draw_detections, get_hardware_capabilities
from app.cv_engine.ingestion import IngestionBackend, generate_mediamtx_config
from app.database.models import IncidentStatus, ensure_utc
from app.detection.cityscan_detector import CityScanDetector, stream_process_video
from app.runtime import AppRuntime
from app.security import RateLimiter, hash_password
from app.services.auth_service import (
    ADMIN_ROLES,
    OPERATOR_ROLES,
    VERIFIER_ROLES,
    authenticate_credentials,
    has_role,
    log_audit_event,
    verify_session_token,
)
from app.services.incident_service import RESOLVED_INCIDENT_STATUSES
from app.services.report_service import (
    compute_analytics_summary,
    generate_csv_report,
    generate_pdf_report,
    generate_xlsx_report,
)

SEVERITY_COLORS = {
    "critical": "🔴 CRITICAL",
    "high": "🟠 HIGH",
    "medium": "🟡 MEDIUM",
    "low": "⚪ LOW",
}
SEVERITY_OPTIONS = ["low", "medium", "high", "critical"]
ALL_STATUSES = [s.value for s in IncidentStatus]
CATEGORY_OPTIONS = [
    "road_damage",
    "garbage_accumulation",
    "street_litter",
    "overflowing_dustbin",
    "waterlogging",
    "visible_smoke",
    "visible_dust_cloud",
]
ALLOWED_IMAGE_EXTS = ["jpg", "jpeg", "png", "bmp", "webp"]
ALLOWED_VIDEO_EXTS = ["mp4", "avi", "mov", "mkv", "webm"]
INGESTION_BACKENDS = [b.value for b in IngestionBackend]
ROLE_OPTIONS = [
    "admin",
    "super_admin",
    "department_admin",
    "operator",
    "department_operator",
    "inspection_officer",
    "viewer",
]


def _get_config_value(key: str, default: str = "") -> str:
    """Read configuration from environment variables first, then Streamlit secrets."""
    env_val = os.environ.get(key)
    if env_val is not None and str(env_val).strip() != "":
        return str(env_val).strip()
    try:
        secret_val = st.secrets.get(key)
        if secret_val is not None and str(secret_val).strip() != "":
            return str(secret_val).strip()
    except Exception:
        pass
    return default


def _ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_existing_path(raw_path: str | None) -> Path | None:
    """Resolve stored evidence paths cleanly on both Linux Cloud and Windows."""
    if not raw_path:
        return None
    normalized = str(raw_path).replace("\\", "/")
    candidate = Path(normalized)
    if candidate.is_file():
        return candidate
    rel_candidate = BASE_DIR / normalized.lstrip("./")
    if rel_candidate.is_file():
        return rel_candidate
    return None


def _load_image_display(rt: AppRuntime, raw_path: str | None) -> str | bytes | None:
    """Return a displayable image path or bytes via local disk or storage service."""
    resolved = _resolve_existing_path(raw_path)
    if resolved is not None:
        return str(resolved)
    if not raw_path:
        return None
    try:
        found = rt.storage_service.read_evidence_bytes(str(raw_path))
        if found is not None:
            return found[0]
    except Exception:
        pass
    return None


def _bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _decode_image_upload(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return None
    return frame


def _resize_frame(frame: np.ndarray, width: int = 640, height: int = 480) -> np.ndarray:
    if frame.shape[1] != width or frame.shape[0] != height:
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return frame


def _format_ts(iso_val: str | None) -> str:
    if not iso_val:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_val).replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return str(iso_val)


def _format_countdown(seconds: int) -> str:
    if seconds <= 0:
        return f"OVERDUE ({abs(seconds)}s)"
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins}m {secs}s"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def _camera_badge(cam: dict[str, Any]) -> str:
    stype = str(cam.get("source_type") or "").lower()
    masked = str(cam.get("masked_source") or "").lower()
    if masked.startswith("manual://") or masked.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        return "MANUAL / IMAGE UPLOAD (SIMULATED)"
    if stype == "rtsp":
        return "LIVE RTSP"
    if stype == "webcam":
        return "LIVE WEBCAM"
    return "SIMULATED VIDEO"


def _is_actual_live_camera(cam: dict[str, Any]) -> bool:
    return not bool(cam.get("is_simulated")) and str(cam.get("source_type") or "").lower() in (
        "rtsp",
        "webcam",
    )


def _extract_video_metadata(video_path: Path) -> dict[str, Any]:
    """Read basic video properties and first-frame readability without loading entire clip."""
    cap = cv2.VideoCapture(str(video_path))
    info: dict[str, Any] = {"readable": False}
    if not cap.isOpened():
        return info
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            info = {
                "readable": True,
                "frame_count": frame_count,
                "fps": round(fps, 2),
                "duration_seconds": round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else None,
                "width": int(w),
                "height": int(h),
                "is_simulated": True,
            }
    finally:
        cap.release()
    return info


@st.cache_resource(show_spinner="Loading CityScan AI runtime and YOLO model...")
def get_runtime() -> AppRuntime:
    """Construct and cache a single shared AppRuntime + YOLO model per server process."""
    _ensure_dirs()
    db_url = _get_config_value("DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}")
    cv_device = _get_config_value("CV_DEVICE", "cpu")
    demo_mode_raw = _get_config_value("DEMO_MODE", "true").lower()
    demo_mode = demo_mode_raw in ("1", "true", "yes", "on")
    smtp_port_raw = _get_config_value("SMTP_PORT", "587")
    try:
        smtp_port = int(smtp_port_raw)
    except ValueError:
        smtp_port = 587

    settings = Settings(
        database_url=db_url,
        evidence_dir=EVIDENCE_DIR.as_posix(),
        uploads_dir=UPLOADS_DIR.as_posix(),
        cameras_config_path=(BASE_DIR / "cameras.json").as_posix(),
        yolo_model_path=_get_config_value("YOLO_MODEL_PATH", MODEL_PATH.as_posix()),
        yolo_model_profile=_get_config_value("YOLO_MODEL_PROFILE", "cleanliness_custom"),
        yolo_allow_coco_fallback=False,
        cv_device=cv_device,
        redis_enabled=False,
        storage_backend=_get_config_value("STORAGE_BACKEND", "local"),
        auto_start_monitoring=False,
        demo_mode=demo_mode,
        admin_username=_get_config_value("ADMIN_USERNAME", "admin"),
        admin_password=_get_config_value("ADMIN_PASSWORD", "cityscan-admin"),
        auth_secret_key=_get_config_value(
            "AUTH_SECRET_KEY", "change-this-cityscan-secret-key-before-deployment"
        ),
        smtp_host=_get_config_value("SMTP_HOST", ""),
        smtp_port=smtp_port,
        smtp_username=_get_config_value("SMTP_USERNAME", ""),
        smtp_password=_get_config_value("SMTP_PASSWORD", ""),
        smtp_from_email=_get_config_value("SMTP_FROM_EMAIL", ""),
        authority_emails=_get_config_value("AUTHORITY_EMAILS", "municipal-control@example.local"),
    )
    runtime = AppRuntime(settings=settings)
    # Sync DB camera definitions into memory without blocking on unreachable RTSP streams
    try:
        runtime.camera_manager.sync_streams_from_db()
    except Exception:
        pass
    return runtime


@st.cache_resource
def get_login_rate_limiter() -> RateLimiter:
    return RateLimiter()


def _get_active_session(rt: AppRuntime) -> dict[str, object] | None:
    """Validate and return the currently signed-in session token payload, if any."""
    token = st.session_state.get("cityscan_access_token")
    payload = verify_session_token(rt, token)
    if payload is None and token:
        # Token expired or invalidated — clear stale session state
        st.session_state.pop("cityscan_access_token", None)
        st.session_state.pop("cityscan_user", None)
        st.session_state.pop("cityscan_role", None)
    return payload


def _logout_user(rt: AppRuntime, user_payload: dict[str, object] | None) -> None:
    log_audit_event(rt, user_payload, "logout", "auth")
    for k in ("cityscan_access_token", "cityscan_user", "cityscan_role"):
        st.session_state.pop(k, None)
    st.rerun()


def _enriched_incidents(rt: AppRuntime, **filters: Any) -> list[dict[str, Any]]:
    items = rt.incident_service.list_incidents(**filters)
    cams_by_id = {str(c["id"]): c for c in rt.camera_manager.list_cameras()}
    dept_map = {str(d["id"]): str(d["name"]) for d in rt.dept_repo.list_departments()}
    team_map = {str(t["id"]): str(t["name"]) for t in rt.dept_repo.list_teams()}
    for inc in items:
        cam = cams_by_id.get(str(inc["camera_id"]))
        inc["latitude"] = cam["latitude"] if cam else None
        inc["longitude"] = cam["longitude"] if cam else None
        inc["camera_name"] = cam["name"] if cam else inc["camera_id"]
        inc["camera_source_type"] = cam["source_type"] if cam else "simulated"
        inc["department_name"] = dept_map.get(
            str(inc.get("department_id") or ""), inc.get("department_id") or "Unassigned"
        )
        inc["team_name"] = team_map.get(str(inc.get("team_id") or ""), "—")
    return items


def _ensure_camera(rt: AppRuntime, camera_id: str, location: str, source_label: str) -> None:
    if rt.camera_manager.get_camera(camera_id) is None:
        rt.camera_manager.register_camera(
            camera_id=camera_id,
            name=f"Simulated Upload ({camera_id})",
            source=source_label,
            source_type=SourceType.SIMULATED,
            location=location,
            is_active=False,
        )


def _render_login_gate(rt: AppRuntime) -> None:
    """Protect the entire Command Center behind the backend RBAC login flow."""
    st.title("🏙️ CityScan AI — Command Center Sign In")
    st.caption(
        "Protected smart-city cleanliness & road-damage monitoring dashboard. "
        "Sign in with your administrator or operator credentials."
    )

    col_spacer_l, col_form, col_spacer_r = st.columns([1.2, 1.8, 1.2])
    with col_form:
        with st.container(border=True):
            det_health = rt.detector.get_health()
            if det_health.get("ready"):
                classes = ", ".join((getattr(rt.detector, "class_names", {}) or {}).values())
                st.success(f"YOLO Model Loaded · Classes: `{classes or 'None loaded'}`")
            else:
                st.warning("YOLO model weights unavailable — 0 detections will be returned honestly.")

            with st.form("cityscan_login_form", clear_on_submit=False):
                username = st.text_input("Username", placeholder="admin")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

            if submitted:
                limiter = get_login_rate_limiter()
                allowed, retry_after = limiter.allow(
                    "streamlit:login",
                    limit=rt.settings.login_rate_limit_per_minute,
                    window_seconds=60.0,
                )
                if not allowed:
                    st.error(f"Too many login attempts. Please wait {retry_after}s and try again.")
                else:
                    auth = authenticate_credentials(rt, username, password)
                    if auth.authenticated:
                        st.session_state["cityscan_access_token"] = auth.access_token
                        st.session_state["cityscan_user"] = auth.username
                        st.session_state["cityscan_role"] = auth.role
                        st.rerun()
                    else:
                        st.error(auth.error or "Authentication failed.")

            st.caption(
                "Configure `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and `AUTH_SECRET_KEY` "
                "via environment variables or Streamlit Cloud Secrets."
            )

    st.divider()
    st.info(
        "**Honesty Note:** CityScan AI runs your real trained `models/cityscan_detector_v2.pt` model. "
        "Without physical RTSP/webcam feeds attached, all uploaded images, videos, and before/after "
        "verification checks are explicitly marked `SIMULATED` or `ADMIN UPLOADED — DEMO MODE`."
    )


def _render_sidebar(rt: AppRuntime, user_payload: dict[str, object]) -> None:
    username = str(user_payload.get("sub") or "unknown")
    role = str(user_payload.get("role") or "viewer")
    exp_ts = user_payload.get("exp")

    st.sidebar.title("🏙️ CityScan AI")
    st.sidebar.caption("Smart-City Pothole & Garbage Command Center")

    with st.sidebar.container(border=True):
        st.markdown(f"**Signed in:** `{username}`")
        st.markdown(f"**Role:** `{role.upper()}`")
        if exp_ts:
            exp_dt = datetime.fromtimestamp(int(exp_ts), tz=timezone.utc)
            st.caption(f"Session expires: {exp_dt.strftime('%Y-%m-%d %H:%M UTC')}")
        if st.button("Sign Out", width="stretch"):
            _logout_user(rt, user_payload)

    det_health = rt.detector.get_health()
    if det_health.get("ready"):
        st.sidebar.success("YOLO Model Ready")
    else:
        st.sidebar.error("YOLO Model Unavailable")
        if det_health.get("load_error"):
            st.sidebar.caption(str(det_health["load_error"]))

    class_names = getattr(rt.detector, "class_names", {}) or {}
    st.sidebar.markdown(
        f"""
        **Model:** `models/cityscan_detector_v2.pt`  
        **Device:** `{det_health.get('device', 'cpu')}`  
        **Size:** `{det_health.get('model_size_mb') or 'N/A'} MB`  
        **Classes:** `{', '.join(class_names.values()) if class_names else 'None loaded'}`  
        **Conf / IoU:** `{rt.settings.confidence_threshold:.2f}` / `{rt.settings.iou_threshold:.2f}`  
        **Cooldown:** `{int(rt.settings.incident_cooldown_seconds)}s`
        """
    )
    if has_role(user_payload, ADMIN_ROLES):
        st.sidebar.caption("Adjust & persist thresholds under **Admin Dashboard → Thresholds**.")

    st.sidebar.divider()
    st.sidebar.info(
        "**HONEST FEED STATUS**\n\n"
        "Actual RTSP/webcam feeds and uploaded/simulated inputs are strictly separated. "
        "No fake live camera activity is displayed. All detections come directly from "
        "`models/cityscan_detector_v2.pt`."
    )
    st.sidebar.caption(
        "Persistence note: Streamlit Community Cloud uses ephemeral local disk unless "
        "`DATABASE_URL` points to PostgreSQL. Export CSV reports regularly."
    )


def _render_overview(rt: AppRuntime) -> None:
    incidents = _enriched_incidents(rt)
    cameras = rt.camera_manager.list_cameras()
    jobs = rt.verification_service.list_scheduled_jobs()
    verifications = rt.verification_service.list_verifications()
    depts = rt.dept_repo.list_departments()
    teams = rt.dept_repo.list_teams()
    det_stats = rt.incident_repo.count_detection_stats()
    recent_dets = rt.incident_repo.list_detections(limit=15)

    summary = compute_analytics_summary(
        incidents=incidents,
        cameras=cameras,
        jobs=jobs,
        verifications=verifications,
        departments=depts,
        detection_stats=det_stats,
    )

    resolved_count = sum(1 for i in incidents if i["status"] in RESOLVED_INCIDENT_STATUSES)
    rejected_count = sum(1 for i in incidents if i["status"] == IncidentStatus.REJECTED.value)
    reopened_count = sum(1 for i in incidents if i["status"] == IncidentStatus.REOPENED.value)
    active_count = len(incidents) - resolved_count - rejected_count
    pothole_count = max(
        summary["pothole_metrics"]["total_incidents"],
        int(det_stats.get("pothole_count", 0)),
    )
    garbage_count = max(
        summary["garbage_metrics"]["total_incidents"],
        int(det_stats.get("garbage_count", 0)),
    )
    avg_conf = float(det_stats.get("avg_confidence", 0.0) or 0.0) * 100.0

    real_cams = sum(1 for c in cameras if _is_actual_live_camera(c))
    sim_cams = len(cameras) - real_cams
    connected_cams = sum(
        1 for c in cameras if c.get("connection_status") == ConnectionStatus.CONNECTED.value
    )
    pending_jobs = sum(1 for j in jobs if j["status"] in ("pending", "running"))

    if real_cams == 0:
        st.info(
            "📡 **No physical RTSP/webcam cameras configured.** "
            "Statistics below reflect real YOLO detections from uploaded/simulated inputs only."
        )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Detected Potholes", pothole_count)
    c2.metric("Detected Garbage", garbage_count)
    c3.metric("Total Incidents", len(incidents))
    c4.metric("Active", active_count)
    c5.metric("Resolved", resolved_count)
    c6.metric("Avg Confidence", f"{avg_conf:.1f}%")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Reopened", reopened_count)
    k2.metric("Total Cameras", len(cameras))
    k3.metric("Real (RTSP/Webcam)", real_cams)
    k4.metric("Simulated Sources", sim_cams)
    k5.metric("Connected Now", connected_cams)
    k6.metric("Pending 24h Checks", pending_jobs)

    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        st.subheader("By Category")
        by_cat = summary["charts"]["by_category"]
        if by_cat:
            st.bar_chart(by_cat)
        else:
            st.caption("No incident category data yet.")
    with ch2:
        st.subheader("By Status")
        by_status = summary["charts"]["by_status"]
        if by_status:
            st.bar_chart(by_status)
        else:
            st.caption("No status data yet.")
    with ch3:
        st.subheader("By Severity")
        by_sev: dict[str, int] = {}
        for i in incidents:
            s_key = str(i.get("severity") or "unknown").upper()
            by_sev[s_key] = by_sev.get(s_key, 0) + 1
        if by_sev:
            st.bar_chart(by_sev)
        else:
            st.caption("No severity data yet.")

    wl_left, wl_right = st.columns(2)
    with wl_left:
        st.subheader("Department Workload")
        dept_rows = summary["department_performance"]
        if dept_rows:
            st.dataframe(
                [
                    {
                        "Department": r["department_name"],
                        "Total": r["total"],
                        "Active": r["active"],
                        "Resolved": r["resolved"],
                        "Critical": r["critical"],
                        "Resolution %": r["resolution_rate_pct"],
                    }
                    for r in dept_rows
                ],
                width="stretch",
                hide_index=True,
            )
    with wl_right:
        st.subheader("Operational Team Workload")
        team_counts: dict[str, dict[str, int]] = {
            str(t["id"]): {"active": 0, "resolved": 0, "total": 0} for t in teams
        }
        for inc in incidents:
            tid = inc.get("team_id")
            if tid and str(tid) in team_counts:
                team_counts[str(tid)]["total"] += 1
                if inc["status"] in RESOLVED_INCIDENT_STATUSES:
                    team_counts[str(tid)]["resolved"] += 1
                elif inc["status"] != IncidentStatus.REJECTED.value:
                    team_counts[str(tid)]["active"] += 1
        if teams:
            st.dataframe(
                [
                    {
                        "Team": t["name"],
                        "Zone": t["zone"],
                        "Total": team_counts[str(t["id"])]["total"],
                        "Active": team_counts[str(t["id"])]["active"],
                        "Resolved": team_counts[str(t["id"])]["resolved"],
                    }
                    for t in teams
                ],
                width="stretch",
                hide_index=True,
            )

    geo_points = [
        {"lat": float(i["latitude"]), "lon": float(i["longitude"])}
        for i in incidents
        if i.get("latitude") is not None and i.get("longitude") is not None
    ]
    if geo_points:
        st.subheader("Geo-Tagged Incident Map")
        st.map(geo_points)

    st.subheader("Recent Detections")
    if recent_dets:
        st.dataframe(
            [
                {
                    "Detection ID": d["id"],
                    "Incident ID": d.get("incident_id") or "—",
                    "Camera": d.get("camera_id") or "—",
                    "Label": d.get("label") or d.get("category"),
                    "Category": d.get("category"),
                    "Confidence": f"{float(d.get('confidence', 0.0)) * 100:.1f}%",
                    "Severity": str(d.get("severity") or "").upper(),
                    "Detected (UTC)": _format_ts(d.get("detected_at")),
                }
                for d in recent_dets
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No raw detection records stored yet.")

    hdr_l, hdr_r = st.columns([3, 1])
    hdr_l.subheader("Incident History")
    dept_names = {str(d["id"]): str(d["name"]) for d in depts}
    csv_all = generate_csv_report(incidents, dept_names=dept_names)
    hdr_r.download_button(
        f"Export All CSV ({len(incidents)})",
        data=csv_all,
        file_name="cityscan_incidents_all.csv",
        mime="text/csv",
        width="stretch",
    )

    if incidents:
        st.dataframe(
            [
                {
                    "Incident ID": i["id"],
                    "Class": i.get("detection_class") or i["category"],
                    "Severity": str(i["severity"]).upper(),
                    "Confidence": f"{float(i['confidence']) * 100:.1f}%",
                    "Location": i["location"],
                    "Camera": i["camera_id"],
                    "Department": i["department_name"],
                    "Team": i["team_name"],
                    "Assignee": i.get("assigned_to") or "Unassigned",
                    "Status": i["status"],
                    "Source": "SIMULATED" if i.get("is_simulated") else "LIVE",
                    "Created (UTC)": _format_ts(i["created_at"]),
                }
                for i in incidents
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No incidents yet. Open **Live Monitoring** to upload an image/video or connect a camera.")


def _run_camera_capture_detect(
    rt: AppRuntime,
    cam: dict[str, Any],
    user_payload: dict[str, object],
    conf_override: float | None = None,
) -> None:
    """Attempt an honest single-frame capture & YOLO detection on a streamable camera."""
    cam_id = str(cam["id"])
    if rt.verification_service.is_manual_upload_camera(cam_id):
        st.warning(
            f"`{cam_id}` is a static image / manual entry source — it has no video stream. "
            "Use the Image Upload tab instead."
        )
        return

    with st.spinner(f"Connecting to `{cam_id}` and capturing frame..."):
        packet = rt.camera_manager.read_frame(cam_id, auto_reconnect=True)

    if packet is None:
        updated = rt.camera_manager.get_camera(cam_id) or cam
        st.error(
            f"Unable to read a live frame from `{cam_id}`. "
            f"Status: `{updated.get('connection_status')}` · Error: `{updated.get('last_error') or 'Stream unavailable'}`"
        )
        return

    prev_conf = getattr(rt.detector, "_conf", None)
    if conf_override is not None and prev_conf is not None:
        rt.detector._conf = conf_override
    try:
        t0 = cv2.getTickCount()
        detections = rt.detector.detect_raw(packet) if rt.detector.is_ready else []
        infer_ms = round((cv2.getTickCount() - t0) / max(1.0, cv2.getTickFrequency()) * 1000.0, 1)
    except Exception as exc:
        st.error(f"YOLO inference error on `{cam_id}`: {exc}")
        return
    finally:
        if conf_override is not None and prev_conf is not None:
            rt.detector._conf = prev_conf

    potholes = sum(
        1 for d in detections if "pothole" in d.label.lower() or d.category == "road_damage"
    )
    garbage = sum(
        1
        for d in detections
        if "garbage" in d.label.lower()
        or "litter" in d.label.lower()
        or d.category in ("garbage_accumulation", "street_litter", "overflowing_dustbin")
    )
    badge = _camera_badge(cam)
    annotated = draw_detections(
        packet.frame,
        detections,
        camera_id=f"{cam_id} [{badge}]",
        captured_at=packet.captured_at,
        extra_label=f"Pothole:{potholes} Garbage:{garbage}",
    )
    ok_enc, buf = cv2.imencode(".jpg", annotated)
    if ok_enc:
        rt.camera_manager.update_annotated_preview(cam_id, buf.tobytes())

    c1, c2 = st.columns(2)
    c1.image(_bgr_to_rgb(packet.frame), caption=f"Captured Frame ({badge})", width="stretch")
    c2.image(
        _bgr_to_rgb(annotated),
        caption=f"YOLO Output · {len(detections)} det(s) · {infer_ms} ms",
        width="stretch",
    )
    if detections:
        res = rt.incident_service.record_detections(packet, str(cam["location"]), detections)
        created = [r.incident for r in res if r.created]
        if created:
            st.success("Created incident(s): " + ", ".join(f"**{i['id']}**" for i in created))
        suppressed = sum(1 for r in res if not r.created)
        if suppressed:
            st.info(f"{suppressed} duplicate detection(s) suppressed within cooldown.")
    else:
        st.info("0 detections on captured frame (honest YOLO result).")
    log_audit_event(
        rt,
        user_payload,
        "camera_frame_detect",
        "camera",
        cam_id,
        {"detections": len(detections), "simulated": bool(cam.get("is_simulated"))},
    )


def _render_live_monitoring_tab(rt: AppRuntime, user_payload: dict[str, object]) -> None:
    st.subheader("Live Monitoring & Frame Detection")
    st.caption(
        "Strictly distinguishes **LIVE RTSP/WEBCAM** feeds from **SIMULATED / UPLOADED** sources. "
        "No fake live camera activity or synthetic frames are generated."
    )
    can_operate = has_role(user_payload, OPERATOR_ROLES)

    if not rt.detector.is_ready:
        st.error(
            "YOLO weights not loaded at `models/cityscan_detector_v2.pt`. "
            "CityScan AI returns 0 detections honestly instead of fabricating results."
        )

    tab_feeds, tab_img, tab_vid = st.tabs(
        [
            "📡 Camera Feeds Grid",
            "🖼️ Image Upload Detection (SIMULATED)",
            "🎬 Prerecorded Video Detection (SIMULATED CCTV)",
        ]
    )

    with tab_feeds:
        cameras = rt.camera_manager.list_cameras()
        real_cams = [c for c in cameras if _is_actual_live_camera(c)]
        sim_cams = [c for c in cameras if not _is_actual_live_camera(c)]
        connected_real = [
            c for c in real_cams if c.get("connection_status") == ConnectionStatus.CONNECTED.value
        ]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Registered Cameras", len(cameras))
        m2.metric("Actual RTSP / Webcam", len(real_cams))
        m3.metric("Simulated / Upload Sources", len(sim_cams))
        m4.metric("Live Connected Now", len(connected_real))

        if not cameras:
            st.info(
                "No cameras registered yet. Add an RTSP/webcam camera in **Camera Management**, "
                "or upload an image/prerecorded video in the adjacent tabs."
            )
        elif not connected_real:
            st.warning(
                "No physical RTSP or webcam camera is currently connected. "
                "Showing honest stored connection states — use **Test Connect / Capture** below "
                "only when a reachable stream or video file exists."
            )

        capture_conf = None
        if can_operate:
            capture_conf = st.slider(
                "Confidence threshold for this detection run",
                min_value=0.15,
                max_value=0.90,
                value=float(rt.settings.confidence_threshold),
                step=0.05,
                key="live_capture_conf",
            )

        for cam in cameras:
            cam_id = str(cam["id"])
            badge = _camera_badge(cam)
            status_val = str(cam.get("connection_status") or "disconnected").upper()
            is_live = _is_actual_live_camera(cam)
            with st.container(border=True):
                h_l, h_r = st.columns([2.4, 1.6])
                with h_l:
                    icon = "🟢" if status_val == "CONNECTED" else ("🟡" if not is_live else "🔴")
                    st.markdown(f"#### {icon} {cam['name']} (`{cam_id}`)")
                    st.markdown(f"**Feed Type:** `{badge}` · **Status:** `{status_val}` · **Active:** `{cam['is_active']}`")
                    st.caption(
                        f"Location: {cam['location']} | Group: {cam.get('camera_group', 'default')} | "
                        f"Backend: `{cam.get('ingestion_backend', 'opencv')}` | "
                        f"Source: `{cam.get('masked_source')}` | "
                        f"Last Seen: {_format_ts(cam.get('last_seen'))}"
                    )
                    if cam.get("last_error"):
                        st.caption(f"Last Error: `{cam['last_error']}` (failures: {cam.get('consecutive_failures', 0)})")
                with h_r:
                    preview = rt.camera_manager.get_preview_jpeg(cam_id)
                    if preview:
                        st.image(preview, caption=f"Latest cached frame ({badge})", width="stretch")
                    else:
                        st.caption("No live frame captured yet.")

                if can_operate:
                    is_manual = rt.verification_service.is_manual_upload_camera(cam_id)
                    b1, b2, b3 = st.columns(3)
                    if b1.button(
                        "Reconnect / Test",
                        key=f"live_conn_{cam_id}",
                        disabled=is_manual,
                        width="stretch",
                    ):
                        ok = rt.camera_manager.connect_camera(cam_id)
                        log_audit_event(rt, user_payload, "reconnect_camera", "camera", cam_id, {"connected": ok})
                        if ok:
                            st.success(f"Connected to `{cam_id}`.")
                        else:
                            updated = rt.camera_manager.get_camera(cam_id) or {}
                            st.error(f"Connection failed: {updated.get('last_error') or 'unreachable'}")
                        st.rerun()
                    if b2.button(
                        "Capture & Detect Frame",
                        key=f"live_cap_{cam_id}",
                        disabled=is_manual,
                        type="primary",
                        width="stretch",
                    ):
                        _run_camera_capture_detect(rt, cam, user_payload, conf_override=capture_conf)
                    if b3.button(
                        "Disconnect",
                        key=f"live_disc_{cam_id}",
                        disabled=is_manual,
                        width="stretch",
                    ):
                        rt.camera_manager.disconnect_camera(cam_id)
                        st.info(f"Disconnected `{cam_id}`.")
                        st.rerun()
                else:
                    st.caption("Sign in as Operator or Admin to connect or capture frames.")

    with tab_img:
        if not can_operate:
            st.warning("Operator or Admin role is required to upload images and create incidents.")
        else:
            img_conf = st.slider(
                "Confidence Threshold (Image Run)",
                min_value=0.15,
                max_value=0.90,
                value=float(rt.settings.confidence_threshold),
                step=0.05,
                key="img_run_conf",
            )
            with st.form("image_detect_form", clear_on_submit=False):
                uploaded = st.file_uploader(
                    "Upload a street image (.jpg, .jpeg, .png, .bmp, .webp)",
                    type=ALLOWED_IMAGE_EXTS,
                    key="img_uploader",
                )
                c1, c2, c3 = st.columns([1.2, 1.8, 1])
                camera_id = c1.text_input("Source / Camera ID", value="SIM_IMAGE_TEST")
                location = c2.text_input("Location Label", value="Uploaded Street Frame")
                create_incident = c3.checkbox("Auto-create incident", value=True)
                submitted = st.form_submit_button("Run YOLO Detection", type="primary")

            if submitted:
                if uploaded is None:
                    st.warning("Please upload an image file first.")
                else:
                    frame = _decode_image_upload(uploaded.getvalue())
                    if frame is None:
                        st.error("Unable to decode the uploaded image.")
                    else:
                        frame = _resize_frame(
                            frame,
                            rt.settings.camera_frame_width,
                            rt.settings.camera_frame_height,
                        )
                        now = datetime.now(timezone.utc)
                        cam_id = (camera_id or "SIM_IMAGE_TEST").strip()
                        loc = (location or "Uploaded Street Frame").strip()
                        packet = FramePacket(
                            camera_id=cam_id,
                            frame=frame,
                            captured_at=now,
                            source_type=SourceType.SIMULATED,
                            is_simulated=True,
                            width=frame.shape[1],
                            height=frame.shape[0],
                            frame_index=1,
                        )

                        prev_conf = getattr(rt.detector, "_conf", None)
                        if prev_conf is not None:
                            rt.detector._conf = img_conf
                        try:
                            t0 = cv2.getTickCount()
                            detections = rt.detector.detect_raw(packet) if rt.detector.is_ready else []
                            infer_ms = round(
                                (cv2.getTickCount() - t0) / max(1.0, cv2.getTickFrequency()) * 1000.0,
                                1,
                            )
                        except Exception as exc:
                            st.error(f"YOLO image inference error: {exc}")
                            detections = []
                            infer_ms = 0.0
                        finally:
                            if prev_conf is not None:
                                rt.detector._conf = prev_conf

                        potholes = sum(
                            1
                            for d in detections
                            if "pothole" in d.label.lower() or d.category == "road_damage"
                        )
                        garbage = sum(
                            1
                            for d in detections
                            if "garbage" in d.label.lower()
                            or "litter" in d.label.lower()
                            or d.category in ("garbage_accumulation", "street_litter", "overflowing_dustbin")
                        )

                        annotated = draw_detections(
                            packet.frame,
                            detections,
                            camera_id=f"{cam_id} [SIMULATED]",
                            captured_at=now,
                            extra_label=f"Pothole:{potholes} Garbage:{garbage}",
                        )

                        col_o, col_a = st.columns(2)
                        with col_o:
                            st.markdown("**Original Input** `SIMULATED`")
                            st.image(_bgr_to_rgb(packet.frame), width="stretch")
                        with col_a:
                            st.markdown("**YOLO Annotated Output**")
                            st.image(_bgr_to_rgb(annotated), width="stretch")

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Total Detections", len(detections))
                        m2.metric("Potholes", potholes)
                        m3.metric("Garbage", garbage)
                        m4.metric("Inference Time", f"{infer_ms} ms")

                        log_audit_event(
                            rt,
                            user_payload,
                            "image_inference_test",
                            "upload_image",
                            cam_id,
                            {"detections": len(detections), "confidence_used": img_conf},
                        )

                        if not detections:
                            st.info(
                                f"0 detections at confidence ≥ {img_conf:.2f} (honest YOLO result — "
                                "no detections fabricated)."
                            )
                        else:
                            st.markdown("#### Detected Objects")
                            st.dataframe(
                                [
                                    {
                                        "Class": d.label,
                                        "Category": d.category,
                                        "Confidence": f"{float(d.confidence) * 100:.1f}%",
                                        "Severity (Model Default)": str(d.severity).upper(),
                                        "BBox [x1, y1, x2, y2]": str(list(d.bbox)),
                                    }
                                    for d in detections
                                ],
                                width="stretch",
                                hide_index=True,
                            )

                            if create_incident:
                                preview_dir = UPLOADS_DIR / "image_tests"
                                preview_dir.mkdir(parents=True, exist_ok=True)
                                orig_file = preview_dir / f"{cam_id}_{uuid.uuid4().hex[:8]}_orig.jpg"
                                cv2.imwrite(str(orig_file), packet.frame)
                                _ensure_camera(rt, cam_id, loc, orig_file.as_posix())
                                results = rt.incident_service.record_detections(packet, loc, detections)
                                created = [r.incident for r in results if r.created]
                                suppressed = [r for r in results if not r.created]
                                if created:
                                    for inc in created:
                                        st.success(
                                            f"Incident created: **{inc['id']}** | "
                                            f"Severity: **{str(inc['severity']).upper()}** | "
                                            f"Department: `{inc['department_id']}` | "
                                            f"Status: **{inc['status']}**"
                                        )
                                if suppressed:
                                    st.warning(
                                        f"{len(suppressed)} duplicate alert(s) suppressed within cooldown window "
                                        f"(observation count incremented on existing incident)."
                                    )

    with tab_vid:
        if not can_operate:
            st.warning("Operator or Admin role is required to upload videos and run detection.")
        else:
            st.caption(
                "Processes prerecorded clips frame-by-frame with streaming memory bounds. "
                "On free-tier cloud CPU, keep clips short or increase frame stride."
            )
            vid_conf = st.slider(
                "Confidence Threshold (Video Run)",
                min_value=0.15,
                max_value=0.90,
                value=float(rt.settings.confidence_threshold),
                step=0.05,
                key="vid_run_conf",
            )
            with st.form("video_detect_form", clear_on_submit=False):
                vid_file = st.file_uploader(
                    "Upload prerecorded video (.mp4, .avi, .mov, .mkv, .webm)",
                    type=ALLOWED_VIDEO_EXTS,
                    key="vid_uploader",
                )
                c1, c2, c3, c4 = st.columns([1.1, 1.5, 0.8, 0.8])
                vid_cam = c1.text_input("Camera ID", value="SIM_VIDEO_01")
                vid_loc = c2.text_input("Location", value="Uploaded Street Clip")
                stride = c3.number_input("Every N frames", min_value=1, max_value=60, value=5)
                max_frames = c4.number_input("Max frames", min_value=5, max_value=180, value=40)
                o1, o2 = st.columns(2)
                vid_create_inc = o1.checkbox("Create deduplicated incidents from episodes", value=True)
                vid_register_cam = o2.checkbox("Register video as a SIMULATED camera", value=False)
                vid_submit = st.form_submit_button("Process Video", type="primary")

            if vid_submit:
                if vid_file is None:
                    st.warning("Please upload a video file first.")
                elif not rt.detector.is_ready:
                    st.error("YOLO model is not ready.")
                else:
                    safe_name = Path(vid_file.name).name
                    suffix = Path(safe_name).suffix.lower() or ".mp4"
                    cam_id = (vid_cam or "SIM_VIDEO_01").strip()
                    loc = (vid_loc or "Uploaded Street Clip").strip()
                    ev_dir = EVIDENCE_DIR / cam_id
                    ev_dir.mkdir(parents=True, exist_ok=True)
                    cleanup_src = not vid_register_cam
                    if vid_register_cam:
                        saved_src = UPLOADS_DIR / safe_name
                        saved_src.write_bytes(vid_file.getvalue())
                        tmp_src = saved_src
                    else:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                            tmp_in.write(vid_file.getvalue())
                            tmp_src = Path(tmp_in.name)

                    try:
                        vid_meta = _extract_video_metadata(tmp_src)
                        if vid_meta.get("readable"):
                            st.caption(
                                f"Video Metadata: `{vid_meta['width']}×{vid_meta['height']}` · "
                                f"`{vid_meta['fps']} FPS` · `{vid_meta['frame_count']} frames` · "
                                f"Duration: `{vid_meta.get('duration_seconds')}s` · Label: `SIMULATED CCTV`"
                            )
                        if vid_register_cam:
                            rt.camera_manager.register_camera(
                                camera_id=cam_id,
                                name=f"Simulated Video ({cam_id})",
                                source=tmp_src.as_posix(),
                                location=loc,
                                source_type=SourceType.SIMULATED,
                                is_active=True,
                            )
                            log_audit_event(
                                rt,
                                user_payload,
                                "register_simulated_video_camera",
                                "camera",
                                cam_id,
                                {"file": safe_name},
                            )

                        out_dir = UPLOADS_DIR / "processed"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        out_vid = out_dir / f"{cam_id}_{uuid.uuid4().hex[:6]}.mp4"

                        prev_conf = getattr(rt.detector, "_conf", None)
                        if prev_conf is not None:
                            rt.detector._conf = vid_conf
                        summary = None
                        try:
                            with st.spinner("Running YOLO inference on sampled video frames..."):
                                summary = (
                                    rt.detector.process_video(
                                        tmp_src,
                                        camera_id=cam_id,
                                        output_video_path=out_vid,
                                        evidence_dir=ev_dir,
                                        sample_every_n_frames=int(stride),
                                        max_frames=int(max_frames),
                                        resize_width=rt.settings.camera_frame_width,
                                        resize_height=rt.settings.camera_frame_height,
                                    )
                                    if isinstance(rt.detector, CityScanDetector)
                                    else stream_process_video(
                                        rt.detector,
                                        tmp_src,
                                        camera_id=cam_id,
                                        output_video_path=out_vid,
                                        evidence_dir=ev_dir,
                                        sample_every_n_frames=int(stride),
                                        max_frames=int(max_frames),
                                        resize_width=rt.settings.camera_frame_width,
                                        resize_height=rt.settings.camera_frame_height,
                                    )
                                )
                        except Exception as exc:
                            st.error(f"YOLO video inference error: {exc}")
                        finally:
                            if prev_conf is not None:
                                rt.detector._conf = prev_conf

                        if summary is None:
                            return

                        v1, v2, v3, v4 = st.columns(4)
                        v1.metric("Frames Processed", summary.frames_processed)
                        v2.metric("Total Detections", summary.total_detections)
                        v3.metric("Unique Episodes", summary.unique_event_episodes)
                        v4.metric("Processing FPS", f"{summary.processing_fps:.2f}")

                        st.caption(
                            f"Pothole detections: {summary.pothole_detections} | "
                            f"Garbage detections: {summary.garbage_detections} | "
                            f"Avg latency: {summary.avg_inference_ms} ms | "
                            f"P95 latency: {summary.p95_inference_ms} ms | "
                            f"Peak RAM: {summary.peak_rss_mb} MB | Label: `SIMULATED CCTV`"
                        )

                        log_audit_event(
                            rt,
                            user_payload,
                            "video_inference_process",
                            "upload_video",
                            cam_id,
                            {"frames": summary.frames_processed, "detections": summary.total_detections},
                        )

                        if summary.episodes:
                            st.markdown("#### Annotated Episode Keyframes")
                            cols = st.columns(min(3, len(summary.episodes)))
                            for idx, ep in enumerate(summary.episodes[:6]):
                                img_obj = _load_image_display(rt, ep.evidence_path)
                                if img_obj is not None:
                                    cols[idx % len(cols)].image(
                                        img_obj,
                                        caption=f"Frame #{ep.frame_index} — {', '.join(ep.categories)}",
                                        width="stretch",
                                    )

                            if vid_create_inc:
                                if not vid_register_cam:
                                    _ensure_camera(rt, cam_id, loc, f"manual://{cam_id}")
                                created_list: list[dict[str, Any]] = []
                                for ep in summary.episodes[:5]:
                                    pkt_ev = FramePacket(
                                        camera_id=cam_id,
                                        frame=ep.frame,
                                        captured_at=ep.captured_at,
                                        source_type=SourceType.SIMULATED,
                                        is_simulated=True,
                                        width=ep.frame.shape[1],
                                        height=ep.frame.shape[0],
                                        frame_index=ep.frame_index,
                                    )
                                    res_list = rt.incident_service.record_detections(
                                        pkt_ev, loc, ep.detections
                                    )
                                    created_list.extend(r.incident for r in res_list if r.created)
                                if created_list:
                                    st.success(
                                        f"Created {len(created_list)} incident(s): "
                                        + ", ".join(f"**{i['id']}**" for i in created_list)
                                    )
                        else:
                            st.info(
                                "No potholes or garbage detected in sampled video frames (honest YOLO result)."
                            )

                        if summary.output_video_path and Path(summary.output_video_path).is_file():
                            out_path = Path(summary.output_video_path)
                            st.download_button(
                                "Download Annotated Video",
                                data=out_path.read_bytes(),
                                file_name=out_path.name,
                                mime="video/mp4"
                                if out_path.suffix.lower() == ".mp4"
                                else "video/x-msvideo",
                            )
                    finally:
                        if cleanup_src:
                            tmp_src.unlink(missing_ok=True)


def _render_camera_management_tab(rt: AppRuntime, user_payload: dict[str, object]) -> None:
    st.subheader("Camera Management & RTSP Configuration")
    st.caption(
        "Manage live RTSP CCTV cameras, local webcams, and simulated video sources. "
        "Embedded RTSP credentials are always masked in tables and logs."
    )
    can_operate = has_role(user_payload, OPERATOR_ROLES)
    cameras = rt.camera_manager.list_cameras()

    if cameras:
        st.dataframe(
            [
                {
                    "ID": c["id"],
                    "Name": c["name"],
                    "Type": _camera_badge(c),
                    "Masked Source": c.get("masked_source"),
                    "Location": c["location"],
                    "Group": c.get("camera_group", "default"),
                    "Backend": c.get("ingestion_backend", "opencv"),
                    "Interval (s)": c.get("sampling_interval_seconds"),
                    "Active": c["is_active"],
                    "Status": str(c.get("connection_status") or "disconnected").upper(),
                    "Lat": c.get("latitude"),
                    "Lon": c.get("longitude"),
                    "Last Error": c.get("last_error") or "—",
                }
                for c in cameras
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No cameras configured yet. Add your first camera below.")

    if not can_operate:
        st.warning("Operator or Admin role is required to add, edit, or delete cameras.")
        return

    sub_add, sub_edit, sub_ops = st.tabs(["➕ Add Camera", "✏️ Edit Camera", "🔌 Connect / Delete / Health"])

    with sub_add:
        with st.form("add_camera_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            cam_id = c1.text_input("Camera ID *", placeholder="cam-market-01")
            cam_name = c2.text_input("Camera Name *", placeholder="Market Gate North")
            cam_type = c3.selectbox("Source Type", ["rtsp", "webcam", "simulated"])

            cam_source = st.text_input(
                "RTSP URL / Webcam Index / Video Path *",
                placeholder="rtsp://user:password@192.168.1.50:554/stream1  (or 0, or ./data/uploads/demo.mp4)",
            )
            l1, l2, l3 = st.columns([2, 1, 1])
            cam_loc = l1.text_input("Location *", placeholder="Main Market Gate")
            cam_group = l2.text_input("Group", value="default")
            cam_backend = l3.selectbox("Ingestion Backend", INGESTION_BACKENDS, index=0)

            p1, p2, p3, p4 = st.columns(4)
            cam_lat = p1.text_input("Latitude (optional)", placeholder="28.6139")
            cam_lon = p2.text_input("Longitude (optional)", placeholder="77.2090")
            cam_interval = p3.number_input("Sampling Interval (s)", min_value=0.5, max_value=300.0, value=5.0)
            cam_fps = p4.number_input("Target FPS", min_value=0.1, max_value=30.0, value=1.0)

            f1, f2 = st.columns(2)
            cam_active = f1.checkbox("Active", value=True)
            cam_connect_now = f2.checkbox("Test connection immediately after adding", value=False)
            add_btn = st.form_submit_button("Add Camera", type="primary")

        if add_btn:
            if not cam_id.strip() or not cam_name.strip() or not cam_source.strip() or not cam_loc.strip():
                st.error("Camera ID, Name, Source/RTSP URL, and Location are required.")
            else:
                try:
                    lat_val = float(cam_lat) if cam_lat.strip() else None
                    lon_val = float(cam_lon) if cam_lon.strip() else None
                    created = rt.camera_manager.register_camera(
                        camera_id=cam_id.strip(),
                        name=cam_name.strip(),
                        source=cam_source.strip(),
                        location=cam_loc.strip(),
                        source_type=cam_type,
                        camera_group=cam_group.strip() or "default",
                        latitude=lat_val,
                        longitude=lon_val,
                        is_active=cam_active,
                        target_fps=float(cam_fps),
                        sampling_interval_seconds=float(cam_interval),
                        ingestion_backend=cam_backend,
                    )
                    log_audit_event(
                        rt,
                        user_payload,
                        "register_camera",
                        "camera",
                        str(created["id"]),
                        {"source_type": created["source_type"], "location": created["location"]},
                    )
                    if cam_connect_now:
                        ok = rt.camera_manager.connect_camera(str(created["id"]))
                        if ok:
                            st.success(f"Camera `{created['id']}` added and connected!")
                        else:
                            updated = rt.camera_manager.get_camera(str(created["id"])) or {}
                            st.warning(
                                f"Camera `{created['id']}` added, but connection test failed: "
                                f"{updated.get('last_error') or 'unreachable'}"
                            )
                    else:
                        st.success(f"Camera `{created['id']}` saved.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with sub_edit:
        if not cameras:
            st.info("No cameras to edit.")
        else:
            cam_map = {str(c["id"]): c for c in cameras}
            edit_id = st.selectbox(
                "Select Camera to Edit",
                options=list(cam_map.keys()),
                format_func=lambda cid: f"{cid} — {cam_map[cid]['name']} ({cam_map[cid]['source_type']})",
                key="edit_cam_select",
            )
            cur = cam_map[edit_id]
            st.caption(f"Current masked source: `{cur.get('masked_source')}`")

            with st.form(f"edit_camera_form_{edit_id}"):
                e1, e2, e3 = st.columns(3)
                e_name = e1.text_input("Camera Name", value=str(cur["name"]))
                cur_type = str(cur.get("source_type") or "rtsp")
                type_opts = ["rtsp", "webcam", "simulated"]
                e_type = e2.selectbox(
                    "Source Type",
                    type_opts,
                    index=type_opts.index(cur_type) if cur_type in type_opts else 0,
                )
                cur_backend = str(cur.get("ingestion_backend") or "opencv")
                e_backend = e3.selectbox(
                    "Ingestion Backend",
                    INGESTION_BACKENDS,
                    index=INGESTION_BACKENDS.index(cur_backend) if cur_backend in INGESTION_BACKENDS else 0,
                )
                e_source = st.text_input(
                    "Replace RTSP / Source URL (leave blank to preserve existing credentials)",
                    value="",
                    placeholder="Leave empty to keep current URL unchanged",
                )
                el1, el2 = st.columns([2, 1])
                e_loc = el1.text_input("Location", value=str(cur["location"]))
                e_group = el2.text_input("Group", value=str(cur.get("camera_group") or "default"))

                ep1, ep2, ep3, ep4 = st.columns(4)
                e_lat = ep1.text_input(
                    "Latitude",
                    value="" if cur.get("latitude") is None else str(cur["latitude"]),
                )
                e_lon = ep2.text_input(
                    "Longitude",
                    value="" if cur.get("longitude") is None else str(cur["longitude"]),
                )
                e_interval = ep3.number_input(
                    "Sampling Interval (s)",
                    min_value=0.5,
                    max_value=300.0,
                    value=float(cur.get("sampling_interval_seconds") or 5.0),
                )
                e_fps = ep4.number_input(
                    "Target FPS",
                    min_value=0.1,
                    max_value=30.0,
                    value=float(cur.get("target_fps") or 1.0),
                )
                e_active = st.checkbox("Active", value=bool(cur.get("is_active", True)))
                save_cam = st.form_submit_button("Save Camera Changes", type="primary")

            if save_cam:
                try:
                    lat_val = float(e_lat) if e_lat.strip() else None
                    lon_val = float(e_lon) if e_lon.strip() else None
                    updated = rt.camera_manager.update_camera(
                        edit_id,
                        name=e_name.strip(),
                        source=e_source.strip() or None,
                        source_type=e_type,
                        location=e_loc.strip(),
                        camera_group=e_group.strip() or "default",
                        latitude=lat_val,
                        longitude=lon_val,
                        update_coordinates=True,
                        is_active=e_active,
                        target_fps=float(e_fps),
                        sampling_interval_seconds=float(e_interval),
                        ingestion_backend=e_backend,
                    )
                    if updated is None:
                        st.error("Camera not found.")
                    else:
                        log_audit_event(
                            rt,
                            user_payload,
                            "update_camera",
                            "camera",
                            edit_id,
                            {"source_replaced": bool(e_source.strip()), "source_type": e_type},
                        )
                        st.success(f"Updated camera `{edit_id}`.")
                        st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with sub_ops:
        if not cameras:
            st.info("No cameras registered.")
        else:
            cam_map = {str(c["id"]): c for c in cameras}
            op_id = st.selectbox(
                "Select Camera",
                options=list(cam_map.keys()),
                format_func=lambda cid: f"{cid} — {cam_map[cid]['name']}",
                key="ops_cam_select",
            )
            op_cam = cam_map[op_id]
            is_manual = rt.verification_service.is_manual_upload_camera(op_id)

            b1, b2 = st.columns(2)
            if b1.button("Test Connection / Reconnect", disabled=is_manual, width="stretch"):
                ok = rt.camera_manager.connect_camera(op_id)
                log_audit_event(rt, user_payload, "reconnect_camera", "camera", op_id, {"connected": ok})
                if ok:
                    st.success(f"Connected to `{op_id}`.")
                else:
                    ref = rt.camera_manager.get_camera(op_id) or {}
                    st.error(f"Connection failed: {ref.get('last_error') or 'unreachable'}")
            if b2.button("Disconnect", disabled=is_manual, width="stretch"):
                rt.camera_manager.disconnect_camera(op_id)
                st.info(f"Disconnected `{op_id}`.")

            st.divider()
            st.markdown("#### Delete Camera")
            st.warning(
                f"Deleting `{op_id}` removes it from the registry and cascades deletion of its "
                "linked incidents/history in the database."
            )
            confirm_del = st.checkbox(f"I confirm deleting camera `{op_id}`", key=f"confirm_del_{op_id}")
            if st.button("Delete Camera", disabled=not confirm_del, type="secondary"):
                removed = rt.camera_manager.remove_camera(op_id)
                if removed:
                    log_audit_event(rt, user_payload, "delete_camera", "camera", op_id)
                    st.success(f"Deleted camera `{op_id}`.")
                    st.rerun()
                else:
                    st.error(f"Camera `{op_id}` not found.")

            st.divider()
            st.markdown("#### Camera Health History")
            history = rt.camera_repo.list_health_history(camera_id=op_id, limit=25)
            if history:
                st.dataframe(
                    [
                        {
                            "Recorded (UTC)": _format_ts(h.get("recorded_at")),
                            "Status": str(h.get("connection_status") or "").upper(),
                            "Backend": h.get("active_backend"),
                            "Failures": h.get("consecutive_failures"),
                            "Dropped Frames": h.get("dropped_frames"),
                            "Error": h.get("last_error") or "—",
                        }
                        for h in history
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No connection health transitions recorded for this camera yet.")

    if has_role(user_payload, ADMIN_ROLES) and cameras:
        with st.expander("MediaMTX Relay YAML Preview (Admin)"):
            st.code(generate_mediamtx_config(cameras), language="yaml")


def _render_gallery_tab(rt: AppRuntime) -> None:
    st.subheader("Original & Annotated Evidence Gallery")
    depts = rt.dept_repo.list_departments()
    teams = rt.dept_repo.list_teams()
    cameras = rt.camera_manager.list_cameras()

    f1, f2, f3, f4, f5 = st.columns(5)
    search_q = f1.text_input("Search ID / Location", value="")
    status_filter = f2.selectbox("Status", ["All"] + ALL_STATUSES)
    cat_filter = f3.selectbox("Category", ["All"] + CATEGORY_OPTIONS)
    sev_filter = f4.selectbox("Severity", ["All"] + SEVERITY_OPTIONS)
    dept_options = {"All": None, **{d["name"]: d["id"] for d in depts}}
    dept_choice = f5.selectbox("Department", list(dept_options.keys()))

    g1, g2, g3, g4, g5 = st.columns([1.2, 1.1, 1.0, 1.0, 1.0])
    team_options = {"All": None, **{f"{t['name']} ({t['zone']})": t["id"] for t in teams}}
    team_choice = g1.selectbox("Team", list(team_options.keys()))
    cam_options = {"All": None, **{f"{c['id']} ({c['name']})": c["id"] for c in cameras}}
    cam_choice = g2.selectbox("Camera", list(cam_options.keys()))
    source_filter = g3.selectbox("Feed Source", ["All", "SIMULATED", "LIVE"])
    start_date = g4.date_input("From Date", value=None, key="gal_start")
    end_date = g5.date_input("To Date", value=None, key="gal_end")

    v_col, exp1, exp2, exp3, exp4 = st.columns([2.2, 0.7, 0.7, 0.7, 0.7])
    view_mode = v_col.radio(
        "Evidence View",
        ["Side-by-Side", "Annotated Only", "Original Only"],
        horizontal=True,
    )

    items = _enriched_incidents(
        rt,
        camera_id=cam_options[cam_choice],
        status=None if status_filter == "All" else status_filter,
        category=None if cat_filter == "All" else cat_filter,
        severity=None if sev_filter == "All" else sev_filter,
        department_id=dept_options[dept_choice],
        team_id=team_options[team_choice],
        query=search_q.strip() or None,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
    )
    if source_filter == "SIMULATED":
        items = [i for i in items if bool(i.get("is_simulated"))]
    elif source_filter == "LIVE":
        items = [i for i in items if not bool(i.get("is_simulated"))]

    dept_names = {str(d["id"]): str(d["name"]) for d in depts}
    csv_data = generate_csv_report(items, dept_names=dept_names)
    json_data = json.dumps(
        {"generated_at": datetime.now(timezone.utc).isoformat(), "count": len(items), "incidents": items},
        indent=2,
    )
    exp1.download_button(
        "CSV",
        data=csv_data,
        file_name="cityscan_report.csv",
        mime="text/csv",
        width="stretch",
    )
    exp2.download_button(
        "JSON",
        data=json_data,
        file_name="cityscan_report.json",
        mime="application/json",
        width="stretch",
    )
    try:
        xlsx_data = generate_xlsx_report(items, dept_names=dept_names)
        exp3.download_button(
            "XLSX",
            data=xlsx_data,
            file_name="cityscan_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    except Exception:
        exp3.button("XLSX", disabled=True, width="stretch")
    try:
        summary = compute_analytics_summary(
            incidents=items,
            cameras=cameras,
            jobs=rt.verification_service.list_scheduled_jobs(),
            verifications=rt.verification_service.list_verifications(),
            departments=depts,
            detection_stats=rt.incident_repo.count_detection_stats(),
        )
        pdf_data = generate_pdf_report(
            title="CityScan AI — Municipal Incident & Verification Report",
            subtitle=f"Filtered Incidents: {len(items)}",
            summary=summary,
            incidents=items,
            dept_names=dept_names,
        )
        exp4.download_button(
            "PDF",
            data=pdf_data,
            file_name="cityscan_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    except Exception:
        exp4.button("PDF", disabled=True, width="stretch")

    if not items:
        st.info("No incidents match the current filters.")
        return

    for inc in items:
        orig_obj = _load_image_display(rt, inc.get("evidence_path"))
        ann_obj = _load_image_display(rt, inc.get("annotated_evidence_path")) or orig_obj
        sev_label = SEVERITY_COLORS.get(str(inc["severity"]).lower(), str(inc["severity"]).upper())
        src_badge = "SIMULATED" if inc.get("is_simulated") else "LIVE"
        with st.container(border=True):
            st.markdown(
                f"**`{inc['id']}`** · {inc.get('detection_class') or inc['category']} · "
                f"{sev_label} · **{inc['status']}** · `{src_badge}`"
            )
            st.caption(
                f"Location: {inc['location']} | Source: {inc['camera_id']} | "
                f"Confidence: {float(inc['confidence']) * 100:.1f}% | "
                f"2D Area: {inc.get('affected_area_pct') if inc.get('affected_area_pct') is not None else '—'}% | "
                f"Dept: {inc['department_name']} | Team: {inc['team_name']} | "
                f"Assignee: {inc.get('assigned_to') or 'Unassigned'} | "
                f"Detected: {_format_ts(inc['created_at'])}"
            )
            if view_mode == "Side-by-Side":
                c_o, c_a = st.columns(2)
                if orig_obj is not None:
                    c_o.image(orig_obj, caption="Original Frame", width="stretch")
                else:
                    c_o.caption("Original evidence file unavailable.")
                if ann_obj is not None:
                    c_a.image(ann_obj, caption="YOLO Annotated Output", width="stretch")
                else:
                    c_a.caption("Annotated evidence file unavailable.")
            elif view_mode == "Annotated Only" and ann_obj is not None:
                st.image(ann_obj, caption="YOLO Annotated Output", width=520)
            elif view_mode == "Original Only" and orig_obj is not None:
                st.image(orig_obj, caption="Original Frame", width=520)

            vers = rt.verification_service.list_verifications(incident_id=str(inc["id"]))
            if vers:
                latest = vers[0]
                v_img = _load_image_display(
                    rt, latest.get("annotated_evidence_path") or latest.get("evidence_path")
                )
                with st.expander(
                    f"Latest Verification: {latest['outcome']} ({latest['evidence_source']})"
                ):
                    st.caption(latest.get("comparison_result") or latest.get("notes") or "")
                    if v_img is not None:
                        st.image(v_img, caption="After Verification Evidence", width=420)

    st.subheader(f"Filtered Incident History ({len(items)})")
    st.dataframe(
        [
            {
                "ID": i["id"],
                "Source": i["camera_id"],
                "Feed": "SIMULATED" if i.get("is_simulated") else "LIVE",
                "Location": i["location"],
                "Class": i.get("detection_class") or i["category"],
                "Severity": str(i["severity"]).upper(),
                "Confidence": f"{float(i['confidence']) * 100:.1f}%",
                "Department": i["department_name"],
                "Team": i["team_name"],
                "Assignee": i.get("assigned_to") or "Unassigned",
                "Status": i["status"],
                "Verification": i["verification_outcome"],
                "Created (UTC)": _format_ts(i["created_at"]),
            }
            for i in items
        ],
        width="stretch",
        hide_index=True,
    )


def _render_manage_tab(rt: AppRuntime, user_payload: dict[str, object]) -> None:
    st.subheader("Incident Management, Lifecycle & Team Assignment")
    can_operate = has_role(user_payload, OPERATOR_ROLES)
    depts = rt.dept_repo.list_departments()
    teams = rt.dept_repo.list_teams()

    if can_operate:
        with st.expander("➕ Create Manual Incident (Marked SIMULATED)"):
            with st.form("manual_incident_form", clear_on_submit=True):
                mc1, mc2, mc3 = st.columns(3)
                m_cam = mc1.text_input("Camera / Source ID", value="MANUAL_ADMIN")
                m_loc = mc2.text_input("Location *", placeholder="Sector 4 Main Road")
                m_cat = mc3.selectbox("Category", CATEGORY_OPTIONS)
                md1, md2, md3 = st.columns(3)
                m_sev = md1.selectbox("Severity", SEVERITY_OPTIONS, index=1)
                d_opts = {d["name"]: d["id"] for d in depts}
                m_dept_name = md2.selectbox("Department", list(d_opts.keys()))
                m_cls = md3.text_input("Detection Class Label", value="manual_report")
                m_notes = st.text_area("Notes", height=70)
                m_submit = st.form_submit_button("Create Manual Incident", type="primary")
            if m_submit:
                if not m_loc.strip():
                    st.error("Location is required.")
                else:
                    cid = (m_cam or "MANUAL_ADMIN").strip()
                    _ensure_camera(rt, cid, m_loc.strip(), f"manual://{cid}")
                    inc_new = rt.incident_service.create_manual_incident(
                        camera_id=cid,
                        location=m_loc.strip(),
                        category=m_cat,
                        severity=m_sev,
                        department_id=d_opts.get(m_dept_name),
                        detection_class=m_cls.strip() or m_cat,
                        admin_notes=m_notes or None,
                        is_simulated=True,
                    )
                    log_audit_event(
                        rt,
                        user_payload,
                        "create_manual_incident",
                        "incident",
                        str(inc_new["id"]),
                        {"category": m_cat, "severity": m_sev},
                    )
                    st.success(f"Created manual incident **{inc_new['id']}**.")
                    st.rerun()

    incidents = _enriched_incidents(rt)
    if not incidents:
        st.info("No incidents available yet. Detect an issue in **Live Monitoring** first.")
        return

    labels = {
        i["id"]: f"{i['id']} — {i.get('detection_class') or i['category']} ({str(i['severity']).upper()}, {i['status']})"
        for i in incidents
    }
    selected_id = st.selectbox(
        "Select Incident to Manage",
        options=list(labels.keys()),
        format_func=lambda iid: labels[iid],
    )
    inc = next(i for i in incidents if i["id"] == selected_id)

    orig_obj = _load_image_display(rt, inc.get("evidence_path"))
    ann_obj = _load_image_display(rt, inc.get("annotated_evidence_path")) or orig_obj
    col1, col2 = st.columns(2)
    if orig_obj is not None:
        col1.image(orig_obj, caption="Original Evidence", width="stretch")
    if ann_obj is not None:
        col2.image(ann_obj, caption="YOLO Annotated Evidence", width="stretch")

    st.divider()
    if not can_operate:
        st.warning("Operator or Admin role is required to modify incidents or assign teams.")
    else:
        d_map = {d["name"]: d["id"] for d in depts}
        d_names = ["Unassigned"] + list(d_map.keys())
        cur_d_name = next((d["name"] for d in depts if d["id"] == inc.get("department_id")), "Unassigned")
        chosen_dept_name = st.selectbox(
            "Department",
            d_names,
            index=d_names.index(cur_d_name),
            key=f"manage_dept_{selected_id}",
        )
        chosen_dept_id = d_map.get(chosen_dept_name)

        avail_teams = [t for t in teams if not chosen_dept_id or t["department_id"] == chosen_dept_id]
        t_map = {f"{t['name']} ({t['zone']})": t["id"] for t in avail_teams}
        t_names = ["None"] + list(t_map.keys())
        cur_t_name = next(
            (f"{t['name']} ({t['zone']})" for t in avail_teams if t["id"] == inc.get("team_id")),
            "None",
        )

        with st.form(f"manage_form_{selected_id}"):
            a1, a2, a3 = st.columns(3)
            cur_sev = str(inc["severity"]).lower()
            new_sev = a1.selectbox(
                "Severity",
                SEVERITY_OPTIONS,
                index=SEVERITY_OPTIONS.index(cur_sev) if cur_sev in SEVERITY_OPTIONS else 1,
            )
            cur_status = str(inc["status"])
            new_status = a2.selectbox(
                "Status",
                ALL_STATUSES,
                index=ALL_STATUSES.index(cur_status) if cur_status in ALL_STATUSES else 0,
            )
            new_assignee = a3.text_input("Assignee / Crew Lead", value=inc.get("assigned_to") or "")

            l1, l2 = st.columns(2)
            chosen_team_name = l1.selectbox("Operational Team", t_names, index=t_names.index(cur_t_name))
            chosen_team_id = t_map.get(chosen_team_name)
            new_location = l2.text_input("Location", value=str(inc.get("location") or ""))

            notes = st.text_area("Admin Notes", value=inc.get("admin_notes") or "", height=75)
            rej_reason = st.text_input(
                "Rejection Reason (if rejecting)", value=inc.get("rejection_reason") or ""
            )
            save_btn = st.form_submit_button("Save Updates & Assignment", type="primary")

        if save_btn:
            assignee_clean = new_assignee.strip() or None
            updated = rt.incident_service.update_incident(
                selected_id,
                severity=new_sev,
                department_id=chosen_dept_id,
                team_id=chosen_team_id,
                assigned_to=assignee_clean,
                location=new_location.strip() or None,
                admin_notes=notes,
                rejection_reason=rej_reason or None,
            )
            if new_status != cur_status:
                updated = rt.incident_service.update_status(selected_id, new_status, admin_notes=notes)
            elif (
                (assignee_clean != inc.get("assigned_to") or chosen_team_id != inc.get("team_id"))
                and (assignee_clean or chosen_team_id)
                and cur_status in ("Detected", "New", "Reported")
            ):
                updated = rt.incident_service.assign_incident(
                    selected_id,
                    assigned_to=assignee_clean,
                    department_id=chosen_dept_id,
                    team_id=chosen_team_id,
                    notes=notes,
                )
            if updated and assignee_clean and assignee_clean != inc.get("assigned_to"):
                try:
                    rt.notification_service.notify_incident_assigned(updated, assignee_clean)
                except Exception:
                    pass
            log_audit_event(
                rt,
                user_payload,
                "manage_incident",
                "incident",
                selected_id,
                {
                    "severity": new_sev,
                    "status": new_status,
                    "department_id": chosen_dept_id,
                    "team_id": chosen_team_id,
                    "assigned_to": assignee_clean,
                },
            )
            st.success(f"Updated incident **{selected_id}**.")
            st.rerun()

        b1, b2 = st.columns(2)
        if b1.button("✅ Confirm Resolution", width="stretch"):
            rt.verification_service.admin_confirm_resolution(
                selected_id, notes=notes or "Confirmed by admin."
            )
            log_audit_event(rt, user_payload, "confirm_resolution", "incident", selected_id)
            st.success(f"Resolution confirmed for {selected_id}.")
            st.rerun()
        if b2.button("↩️ Reject & Reopen", width="stretch"):
            rt.verification_service.admin_reject_resolution(
                selected_id, notes=notes or rej_reason or "Reopened for rework."
            )
            log_audit_event(rt, user_payload, "reject_resolution", "incident", selected_id)
            st.warning(f"Incident {selected_id} reopened and verification rescheduled.")
            st.rerun()

    st.divider()
    d_tab1, d_tab2, d_tab3, d_tab4 = st.tabs(
        ["Verifications", "Detections", "Notifications", "Scheduled Jobs & Evidence"]
    )
    with d_tab1:
        vers = rt.verification_service.list_verifications(incident_id=selected_id)
        if vers:
            st.dataframe(
                [
                    {
                        "Verification ID": v["id"],
                        "Source": v["evidence_source"],
                        "Outcome": v["outcome"],
                        "Before→After Dets": (
                            f"{v.get('original_detection_count') if v.get('original_detection_count') is not None else '—'}"
                            f" → {v.get('new_detection_count') if v.get('new_detection_count') is not None else '—'}"
                        ),
                        "Similarity": f"{float(v['similarity_score']):.2f}"
                        if v.get("similarity_score") is not None
                        else "—",
                        "Result": v.get("comparison_result") or v.get("notes") or "",
                        "Checked (UTC)": _format_ts(v["checked_at"]),
                    }
                    for v in vers
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No verification history for this incident.")
    with d_tab2:
        dets = rt.incident_repo.list_detections(incident_id=selected_id)
        if dets:
            st.dataframe(
                [
                    {
                        "ID": d["id"],
                        "Label": d.get("label"),
                        "Category": d.get("category"),
                        "Confidence": f"{float(d.get('confidence', 0.0)) * 100:.1f}%",
                        "Severity": str(d.get("severity") or "").upper(),
                        "Detected (UTC)": _format_ts(d.get("detected_at")),
                    }
                    for d in dets
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No raw detections linked to this incident.")
    with d_tab3:
        notifs = rt.notification_service.list_notifications(incident_id=selected_id)
        if notifs:
            st.dataframe(
                [
                    {
                        "ID": n["id"],
                        "Subject": n.get("subject"),
                        "Channel": n.get("channel"),
                        "Status": n.get("delivery_status"),
                        "Recipient": n.get("recipient"),
                        "Created (UTC)": _format_ts(n.get("created_at")),
                    }
                    for n in notifs
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No notifications logged for this incident.")
    with d_tab4:
        jobs = rt.verification_service.list_scheduled_jobs(incident_id=selected_id)
        ev_recs = rt.evidence_repo.list_for_incident(incident_id=selected_id)
        st.caption(f"Scheduled Jobs: {len(jobs)} | Evidence Records: {len(ev_recs)}")
        if jobs:
            st.dataframe(jobs, width="stretch", hide_index=True)
        if ev_recs:
            st.dataframe(ev_recs, width="stretch", hide_index=True)


def _render_verification_tab(rt: AppRuntime, user_payload: dict[str, object]) -> None:
    st.subheader("Simulated 24-Hour Verification (Before / After Upload)")
    st.caption(
        "Labeled **`ADMIN UPLOADED — DEMO MODE`**. Runs your real YOLO model on the uploaded "
        "after-image and computes background scene similarity against the before-image."
    )
    can_verify = has_role(user_payload, VERIFIER_ROLES)
    can_operate = has_role(user_payload, OPERATOR_ROLES)

    incidents = _enriched_incidents(rt)
    if not incidents:
        st.info("No incidents yet. Create one in **Live Monitoring** first.")
        return

    if not can_verify:
        st.warning("Verifier, Operator, or Admin role is required to submit verification checks.")
    else:
        labels = {
            i["id"]: f"{i['id']} — {i.get('detection_class') or i['category']} ({str(i['severity']).upper()}, {i['status']})"
            for i in incidents
        }
        selected_id = st.selectbox(
            "Incident to Verify",
            options=list(labels.keys()),
            format_func=lambda iid: labels[iid],
            key="ver_incident_select",
        )

        with st.form("demo_verify_form"):
            u1, u2 = st.columns(2)
            before_upload = u1.file_uploader(
                "Before Image (optional — defaults to saved original incident evidence)",
                type=ALLOWED_IMAGE_EXTS,
                key="ver_before",
            )
            after_upload = u2.file_uploader(
                "After Image (required — inspected by YOLO model)",
                type=ALLOWED_IMAGE_EXTS,
                key="ver_after",
            )
            ver_notes = st.text_input("Verification Notes (optional)", placeholder="Post-cleanup photo")
            run_ver = st.form_submit_button("Run Simulated 24h Verification", type="primary")

        if run_ver:
            if after_upload is None:
                st.warning("Please upload an **After** image first.")
            else:
                after_frame = _decode_image_upload(after_upload.getvalue())
                before_frame = (
                    _decode_image_upload(before_upload.getvalue())
                    if before_upload is not None
                    else None
                )
                if after_frame is None:
                    st.error("Unable to decode the uploaded After image.")
                else:
                    after_frame = _resize_frame(
                        after_frame, rt.settings.camera_frame_width, rt.settings.camera_frame_height
                    )
                    if before_frame is not None:
                        before_frame = _resize_frame(
                            before_frame, rt.settings.camera_frame_width, rt.settings.camera_frame_height
                        )
                    with st.spinner("Running YOLO verification and background scene comparison..."):
                        res = rt.verification_service.verify_with_uploaded_evidence(
                            incident_id=selected_id,
                            frame=after_frame,
                            before_frame=before_frame,
                            evidence_source="admin_upload_demo",
                            notes=ver_notes or None,
                            actor=str(user_payload.get("sub") or "admin"),
                        )
                    if res is None:
                        st.error("Incident not found.")
                    else:
                        ver = res["verification"]
                        outcome = ver["outcome"]
                        log_audit_event(
                            rt,
                            user_payload,
                            "verify_upload",
                            "incident",
                            selected_id,
                            {"outcome": outcome, "evidence_source": "admin_upload_demo"},
                        )
                        if outcome == "still_present":
                            st.error(f"**{res['comparison_result']}** — Incident reopened.")
                        elif outcome == "apparently_resolved":
                            st.success(f"**{res['comparison_result']}** — Ready for admin confirmation.")
                        else:
                            st.warning(f"**{res['comparison_result']}** — Manual inspection needed.")

                        st.caption(
                            f"Label: `{res['evidence_label']}` | "
                            f"Detections (Before → After): **{ver.get('original_detection_count')} → {ver.get('new_detection_count')}** | "
                            f"Scene Similarity: **{ver.get('similarity_score') if ver.get('similarity_score') is not None else '—'}**"
                        )
                        b_obj = _load_image_display(
                            rt, res.get("before_annotated_path") or res.get("before_evidence_path")
                        )
                        a_obj = _load_image_display(
                            rt, ver.get("annotated_evidence_path") or ver.get("evidence_path")
                        )
                        c1, c2 = st.columns(2)
                        if b_obj is not None:
                            c1.image(b_obj, caption="Before Evidence (YOLO Annotated)", width="stretch")
                        if a_obj is not None:
                            c2.image(a_obj, caption="After Evidence (YOLO Annotated)", width="stretch")

        if can_operate:
            qc1, qc2 = st.columns(2)
            if qc1.button("✅ Confirm Resolution", key="ver_confirm_btn", width="stretch"):
                rt.verification_service.admin_confirm_resolution(
                    selected_id, notes="Confirmed after verification review."
                )
                log_audit_event(rt, user_payload, "confirm_resolution", "incident", selected_id)
                st.success(f"Confirmed resolution for `{selected_id}`.")
                st.rerun()
            if qc2.button("↩️ Reject & Reopen", key="ver_reject_btn", width="stretch"):
                rt.verification_service.admin_reject_resolution(
                    selected_id, notes="Rejected after verification review."
                )
                log_audit_event(rt, user_payload, "reject_resolution", "incident", selected_id)
                st.warning(f"Reopened `{selected_id}` and rescheduled verification.")
                st.rerun()

    st.divider()
    st.markdown("#### Scheduled Verification Jobs Queue")
    now = datetime.now(timezone.utc)
    jobs = rt.verification_service.list_scheduled_jobs()
    if jobs:
        job_rows = []
        for j in jobs:
            due = ensure_utc(datetime.fromisoformat(str(j["scheduled_at"])))
            secs_rem = int((due - now).total_seconds())
            job_rows.append(
                {
                    "Job ID": j["id"],
                    "Incident ID": j["incident_id"],
                    "Status": j["status"],
                    "Due (UTC)": _format_ts(j["scheduled_at"]),
                    "Countdown": _format_countdown(secs_rem) if j["status"] == "pending" else "—",
                    "Attempts": f"{j['attempts']}/{j['max_attempts']}",
                }
            )
        st.dataframe(job_rows, width="stretch", hide_index=True)

        if can_operate:
            pending_jobs = [j for j in jobs if j["status"] == "pending"]
            if pending_jobs:
                run_job_id = st.selectbox(
                    "Execute Stream Verification Job Now (streamable cameras only)",
                    options=[str(j["id"]) for j in pending_jobs],
                    format_func=lambda jid: next(
                        f"{j['id']} — {j['incident_id']}" for j in pending_jobs if j["id"] == jid
                    ),
                )
                if st.button("Run Live Verification Now"):
                    target_job = next(j for j in pending_jobs if j["id"] == run_job_id)
                    inc_ref = rt.incident_service.get_incident(str(target_job["incident_id"]))
                    if inc_ref and rt.verification_service.is_manual_upload_camera(str(inc_ref["camera_id"])):
                        st.error(
                            f"Source `{inc_ref['camera_id']}` is a static image / manual entry without a live video stream. "
                            "Use the Before/After Upload Verification form above instead."
                        )
                    else:
                        exec_res = rt.verification_service.execute_job(run_job_id)
                        log_audit_event(rt, user_payload, "verify_now", "incident", str(target_job["incident_id"]))
                        st.info(f"Verification job executed: `{exec_res.get('status')}`")
                        st.rerun()
    else:
        st.caption("No scheduled verification jobs yet.")

    st.divider()
    st.markdown("#### Verification Audit History")
    all_vers = rt.verification_service.list_verifications()
    if all_vers:
        st.dataframe(
            [
                {
                    "Verification ID": v["id"],
                    "Incident ID": v["incident_id"],
                    "Source": "DEMO UPLOAD"
                    if v["evidence_source"] == "admin_upload_demo"
                    else v["evidence_source"],
                    "Outcome": v["outcome"],
                    "Dets (Before→After)": (
                        f"{v.get('original_detection_count') if v.get('original_detection_count') is not None else '—'}"
                        f" → {v.get('new_detection_count') if v.get('new_detection_count') is not None else '—'}"
                    ),
                    "Similarity": f"{float(v['similarity_score']):.2f}"
                    if v.get("similarity_score") is not None
                    else "—",
                    "Comparison": v.get("comparison_result") or v.get("notes") or "",
                    "Checked (UTC)": _format_ts(v["checked_at"]),
                }
                for v in all_vers
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No verification checks executed yet.")


def _render_admin_dashboard(rt: AppRuntime, user_payload: dict[str, object]) -> None:
    st.subheader("Protected Admin Dashboard")
    if not has_role(user_payload, ADMIN_ROLES):
        st.error("403 Forbidden — Administrator role (`admin` or `super_admin`) is required.")
        return

    if rt.settings.admin_password == "cityscan-admin":
        st.warning(
            "Security reminder: Default `ADMIN_PASSWORD` is active. Set strong `ADMIN_PASSWORD` and "
            "`AUTH_SECRET_KEY` values in your environment variables or Streamlit Cloud Secrets."
        )

    sub_thr, sub_usr, sub_dept, sub_notif, sub_aud, sub_sys = st.tabs(
        [
            "⚙️ Thresholds",
            "👥 Users & Roles",
            "🏢 Departments & Teams",
            "🔔 Notifications",
            "🧾 Audit Logs",
            "🩺 System Health",
        ]
    )

    with sub_thr:
        saved = rt.settings_repo.get("detection_thresholds", {}) or {}
        with st.form("admin_thresholds_form"):
            t1, t2, t3 = st.columns(3)
            new_conf = t1.slider(
                "YOLO Confidence Threshold",
                min_value=0.05,
                max_value=0.99,
                value=float(saved.get("confidence_threshold", rt.settings.confidence_threshold)),
                step=0.05,
            )
            new_iou = t2.slider(
                "IoU Threshold (NMS)",
                min_value=0.05,
                max_value=0.99,
                value=float(saved.get("iou_threshold", rt.settings.iou_threshold)),
                step=0.05,
            )
            new_cooldown = t3.number_input(
                "Incident Cooldown (seconds)",
                min_value=0.0,
                max_value=86400.0,
                value=float(saved.get("incident_cooldown_seconds", rt.settings.incident_cooldown_seconds)),
            )
            save_thr = st.form_submit_button("Save & Persist Thresholds", type="primary")
        if save_thr:
            rt.settings.confidence_threshold = float(new_conf)
            rt.settings.iou_threshold = float(new_iou)
            rt.settings.incident_cooldown_seconds = float(new_cooldown)
            if hasattr(rt.detector, "_conf"):
                rt.detector._conf = float(new_conf)
            if hasattr(rt.detector, "_iou"):
                rt.detector._iou = float(new_iou)
            payload = {
                "confidence_threshold": float(new_conf),
                "iou_threshold": float(new_iou),
                "incident_cooldown_seconds": float(new_cooldown),
            }
            rt.settings_repo.set(
                "detection_thresholds",
                payload,
                description="Configurable YOLO confidence, IoU, and deduplication cooldown thresholds.",
                updated_by=str(user_payload.get("sub") or "admin"),
            )
            log_audit_event(rt, user_payload, "update_thresholds", "settings", "detection_thresholds", payload)
            st.success("Thresholds saved to database and applied to active YOLO detector.")
            st.rerun()

    with sub_usr:
        users = rt.user_repo.list_users()
        depts = rt.dept_repo.list_departments()
        dept_opts = {"None": None, **{d["name"]: d["id"] for d in depts}}
        st.dataframe(users, width="stretch", hide_index=True)

        u_l, u_r = st.columns(2)
        with u_l:
            st.markdown("#### Create / Update User")
            with st.form("admin_upsert_user_form", clear_on_submit=True):
                nu_name = st.text_input("Username *")
                nu_pass = st.text_input("Password (min 6 chars) *", type="password")
                nu_role = st.selectbox("Role", ROLE_OPTIONS, index=ROLE_OPTIONS.index("viewer"))
                nu_dept = st.selectbox("Department", list(dept_opts.keys()))
                nu_email = st.text_input("Email (optional)")
                nu_active = st.checkbox("Active", value=True)
                nu_submit = st.form_submit_button("Save User", type="primary")
            if nu_submit:
                if len(nu_name.strip()) < 2 or len(nu_pass) < 6:
                    st.error("Username (≥2 chars) and password (≥6 chars) are required.")
                else:
                    try:
                        created_u = rt.user_repo.upsert_user(
                            username=nu_name.strip(),
                            password_hash=hash_password(nu_pass),
                            role_name=nu_role,
                            department_id=dept_opts[nu_dept],
                            email=nu_email.strip() or None,
                            is_active=nu_active,
                        )
                        log_audit_event(
                            rt,
                            user_payload,
                            "upsert_user",
                            "user",
                            str(created_u["username"]),
                            {"role": nu_role},
                        )
                        st.success(f"Saved user `{created_u['username']}` ({nu_role}).")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

        with u_r:
            st.markdown("#### Manage Existing User")
            if users:
                sel_u = st.selectbox("Select User", options=[str(u["username"]) for u in users])
                sel_u_obj = next(u for u in users if u["username"] == sel_u)
                new_r = st.selectbox(
                    "New Role",
                    ROLE_OPTIONS,
                    index=ROLE_OPTIONS.index(str(sel_u_obj["role"]))
                    if str(sel_u_obj["role"]) in ROLE_OPTIONS
                    else 0,
                    key="mgr_u_role",
                )
                if st.button("Update Role"):
                    rt.user_repo.update_role(sel_u, new_r)
                    log_audit_event(rt, user_payload, "update_user_role", "user", sel_u, {"role": new_r})
                    st.success(f"Updated role for `{sel_u}` to `{new_r}`.")
                    st.rerun()
                toggle_label = "Deactivate User" if sel_u_obj.get("is_active") else "Activate User"
                if st.button(toggle_label):
                    new_state = not bool(sel_u_obj.get("is_active"))
                    rt.user_repo.set_active(sel_u, new_state)
                    log_audit_event(
                        rt, user_payload, "update_user_status", "user", sel_u, {"is_active": new_state}
                    )
                    st.success(f"`{sel_u}` active={new_state}.")
                    st.rerun()
                reset_pw = st.text_input("New Password (min 6 chars)", type="password", key="mgr_u_pw")
                if st.button("Reset Password"):
                    if len(reset_pw) < 6:
                        st.error("Password must be at least 6 characters.")
                    else:
                        rt.user_repo.reset_password(sel_u, hash_password(reset_pw))
                        log_audit_event(rt, user_payload, "reset_user_password", "user", sel_u)
                        st.success(f"Password reset for `{sel_u}`.")

    with sub_dept:
        depts = rt.dept_repo.list_departments()
        teams = rt.dept_repo.list_teams()
        d_l, d_r = st.columns(2)
        with d_l:
            st.markdown("#### Departments")
            st.dataframe(depts, width="stretch", hide_index=True)
            with st.form("create_dept_form", clear_on_submit=True):
                dc = st.text_input("Code *", placeholder="WAT")
                dn = st.text_input("Name *", placeholder="Water Drainage Department")
                dd = st.text_input("Description")
                de = st.text_input("Contact Email")
                if st.form_submit_button("Create Department"):
                    try:
                        d_new = rt.dept_repo.create_department(
                            code=dc, name=dn, description=dd or None, contact_email=de or None
                        )
                        log_audit_event(rt, user_payload, "create_department", "department", str(d_new["id"]))
                        st.success(f"Created department `{d_new['name']}`.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        with d_r:
            st.markdown("#### Operational Teams")
            st.dataframe(teams, width="stretch", hide_index=True)
            if depts:
                d_map = {d["name"]: d["id"] for d in depts}
                with st.form("create_team_form", clear_on_submit=True):
                    td = st.selectbox("Department", list(d_map.keys()))
                    tn = st.text_input("Team Name *", placeholder="Drainage Team B")
                    tz = st.text_input("Zone", value="All Zones")
                    tl = st.text_input("Lead Name")
                    if st.form_submit_button("Create Team"):
                        try:
                            t_new = rt.dept_repo.create_team(
                                department_id=d_map[td],
                                name=tn,
                                zone=tz or "All Zones",
                                lead_name=tl or None,
                            )
                            log_audit_event(rt, user_payload, "create_team", "team", str(t_new["id"]))
                            st.success(f"Created team `{t_new['name']}`.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

    with sub_notif:
        cfg = rt.notification_service.get_config()
        with st.form("notif_cfg_form"):
            n1, n2 = st.columns(2)
            n_enabled = n1.checkbox("Notifications Enabled", value=bool(cfg.get("enabled", True)))
            mode_opts = ["auto", "simulated", "smtp"]
            cur_mode = str(cfg.get("mode") or "auto")
            n_mode = n2.selectbox(
                "Delivery Mode",
                mode_opts,
                index=mode_opts.index(cur_mode) if cur_mode in mode_opts else 0,
            )
            n_emails = st.text_input(
                "Authority Emails (comma-separated)", value=str(cfg.get("authority_emails") or "")
            )
            if st.form_submit_button("Save Notification Config", type="primary"):
                try:
                    rt.notification_service.update_config(
                        {"enabled": n_enabled, "mode": n_mode, "authority_emails": n_emails}
                    )
                    log_audit_event(rt, user_payload, "update_notification_config", "notification_config", "1")
                    st.success("Notification configuration updated.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        nb1, nb2 = st.columns(2)
        if nb1.button("Mark All Notifications Read", width="stretch"):
            cnt = rt.notification_service.mark_all_read()
            st.success(f"Marked {cnt} notification(s) as read.")
            st.rerun()
        if nb2.button("Retry Failed Notifications", width="stretch"):
            res = rt.notification_service.retry_failed_notifications()
            st.info(f"Retried {len(res)} failed notification(s).")

        notifs = rt.notification_service.list_notifications()
        if notifs:
            st.dataframe(notifs[:100], width="stretch", hide_index=True)
        else:
            st.caption("No notifications logged yet.")

    with sub_aud:
        aud_limit = st.slider("Max rows", min_value=20, max_value=500, value=100, step=20)
        logs = rt.audit_repo.list_logs(limit=aud_limit)
        if logs:
            st.dataframe(
                [
                    {
                        "Time (UTC)": _format_ts(l.get("created_at")),
                        "Actor": l.get("actor"),
                        "Role": l.get("actor_role"),
                        "Action": l.get("action"),
                        "Resource": f"{l.get('resource_type')}:{l.get('resource_id') or '—'}",
                        "Status": l.get("status"),
                        "Details": json.dumps(l.get("details")) if l.get("details") else "—",
                    }
                    for l in logs
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No audit events logged yet.")

    with sub_sys:
        mem = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=0.0)
        try:
            du = shutil.disk_usage(Path(rt.settings.evidence_dir).resolve())
            free_gb = round(du.free / (1024**3), 2)
        except Exception:
            free_gb = 0.0
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("CPU Usage", f"{cpu_pct:.1f}%")
        s2.metric("Memory Used", f"{mem.percent:.1f}%")
        s3.metric("Free Disk", f"{free_gb} GB")
        s4.metric("Detector Ready", "YES" if rt.detector.is_ready else "NO")

        st.markdown("#### Detector & Infrastructure Health")
        st.json(
            {
                "detector": rt.detector.get_health(),
                "infrastructure": rt.infrastructure_health(),
                "hardware": get_hardware_capabilities(),
                "status_summary": rt.status_summary(),
            }
        )


def main() -> None:
    st.set_page_config(
        page_title="CityScan AI — Smart-City Command Center",
        page_icon="🏙️",
        layout="wide",
    )
    rt = get_runtime()
    user_payload = _get_active_session(rt)

    if user_payload is None:
        _render_login_gate(rt)
        return

    _render_sidebar(rt, user_payload)

    st.title("CityScan AI — Smart-City Cleanliness Command Center")
    st.caption(
        "Authenticated RBAC dashboard · Real YOLO pothole & garbage detection · "
        "Camera & RTSP management · Automatic incidents & team assignment · "
        "Evidence gallery · Simulated 24h verification · CSV/JSON/XLSX/PDF export"
    )

    tab_titles = [
        "📊 Overview",
        "📡 Live Monitoring",
        "🎥 Camera Management",
        "🖼️ Evidence Gallery",
        "🛠️ Manage & Assign",
        "🔄 24h Verification",
    ]
    is_admin = has_role(user_payload, ADMIN_ROLES)
    if is_admin:
        tab_titles.append("🔐 Admin Dashboard")

    tabs = st.tabs(tab_titles)
    with tabs[0]:
        _render_overview(rt)
    with tabs[1]:
        _render_live_monitoring_tab(rt, user_payload)
    with tabs[2]:
        _render_camera_management_tab(rt, user_payload)
    with tabs[3]:
        _render_gallery_tab(rt)
    with tabs[4]:
        _render_manage_tab(rt, user_payload)
    with tabs[5]:
        _render_verification_tab(rt, user_payload)
    if is_admin:
        with tabs[6]:
            _render_admin_dashboard(rt, user_payload)


if __name__ == "__main__":
    main()
