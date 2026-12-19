"""Streamlit Community Cloud entry point for CityScan AI.

Reuses the existing custom YOLO model (models/cityscan_detector.pt), SQLite database,
IncidentService, VerificationService, and reporting helpers without modifying the
existing FastAPI backend application.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cityscan_detector.pt"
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
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import draw_detections
from app.database.models import IncidentStatus
from app.runtime import AppRuntime
from app.services.incident_service import RESOLVED_INCIDENT_STATUSES
from app.services.report_service import compute_analytics_summary, generate_csv_report

SEVERITY_COLORS = {
    "critical": "🔴 CRITICAL",
    "high": "🟠 HIGH",
    "medium": "🟡 MEDIUM",
    "low": "⚪ LOW",
}

ALL_STATUSES = [s.value for s in IncidentStatus]
ALLOWED_IMAGE_EXTS = ["jpg", "jpeg", "png", "bmp", "webp"]
ALLOWED_VIDEO_EXTS = ["mp4", "avi", "mov", "mkv", "webm"]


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


@st.cache_resource(show_spinner="Loading CityScan AI runtime and YOLO model...")
def get_runtime() -> AppRuntime:
    """Construct and cache a single shared AppRuntime + YOLO model per server process."""
    _ensure_dirs()
    settings = Settings(
        database_url=f"sqlite:///{DB_PATH.as_posix()}",
        evidence_dir=EVIDENCE_DIR.as_posix(),
        uploads_dir=UPLOADS_DIR.as_posix(),
        cameras_config_path=(BASE_DIR / "cameras.json").as_posix(),
        yolo_model_path=MODEL_PATH.as_posix(),
        yolo_model_profile="cleanliness_custom",
        yolo_allow_coco_fallback=False,
        cv_device="cpu",
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        demo_mode=True,
    )
    return AppRuntime(settings=settings)


def _enriched_incidents(rt: AppRuntime, **filters: Any) -> list[dict[str, Any]]:
    items = rt.incident_service.list_incidents(**filters)
    dept_map = {str(d["id"]): str(d["name"]) for d in rt.dept_repo.list_departments()}
    team_map = {str(t["id"]): str(t["name"]) for t in rt.dept_repo.list_teams()}
    for inc in items:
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


def _render_sidebar(rt: AppRuntime) -> tuple[float, float]:
    st.sidebar.title("🏙️ CityScan AI")
    st.sidebar.caption("Smart-City Pothole & Garbage Detection")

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
        **Model:** `models/cityscan_detector.pt`  
        **Device:** `{det_health.get('device', 'cpu')}`  
        **Size:** `{det_health.get('model_size_mb') or 'N/A'} MB`  
        **Classes:** `{', '.join(class_names.values()) if class_names else 'None loaded'}`
        """
    )

    st.sidebar.divider()
    st.sidebar.subheader("Detection Thresholds")
    conf = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.15,
        max_value=0.90,
        value=float(rt.settings.confidence_threshold),
        step=0.05,
    )
    iou = st.sidebar.slider(
        "IoU Threshold (NMS)",
        min_value=0.15,
        max_value=0.90,
        value=float(rt.settings.iou_threshold),
        step=0.05,
    )
    if hasattr(rt.detector, "_conf"):
        rt.detector._conf = conf
    if hasattr(rt.detector, "_iou"):
        rt.detector._iou = iou

    st.sidebar.divider()
    st.sidebar.info(
        "**DEMO / SIMULATED MODE**\n\n"
        "Live physical CCTV cameras are not attached on Streamlit Cloud. "
        "Uploaded images, prerecorded videos, and 24-hour verification uploads "
        "are clearly labeled as simulated/demo inputs. All detections come directly "
        "from your real YOLO model — never fabricated."
    )
    st.sidebar.caption(
        "Persistence note: Streamlit Community Cloud uses ephemeral local disk. "
        "Export CSV reports regularly for permanent backups."
    )
    return conf, iou


def _render_overview(rt: AppRuntime) -> None:
    incidents = _enriched_incidents(rt)
    cameras = rt.camera_manager.list_cameras()
    jobs = rt.verification_service.list_scheduled_jobs()
    verifications = rt.verification_service.list_verifications()
    depts = rt.dept_repo.list_departments()
    det_stats = rt.incident_repo.count_detection_stats()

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

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Detected Potholes", pothole_count)
    c2.metric("Detected Garbage", garbage_count)
    c3.metric("Active Incidents", active_count)
    c4.metric("Resolved Incidents", resolved_count)
    c5.metric("Avg Confidence", f"{avg_conf:.1f}%")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Incidents by Category")
        by_cat = summary["charts"]["by_category"]
        if by_cat:
            st.bar_chart(by_cat)
        else:
            st.caption("No incidents recorded yet. Upload an image in **Detect & Report**.")
    with col_right:
        st.subheader("Incidents by Status")
        by_status = summary["charts"]["by_status"]
        if by_status:
            st.bar_chart(by_status)
        else:
            st.caption("No status data yet.")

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
                    "Resolution Rate %": r["resolution_rate_pct"],
                }
                for r in dept_rows
            ],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Recent Incidents")
    if incidents:
        st.dataframe(
            [
                {
                    "Incident ID": i["id"],
                    "Class": i.get("detection_class") or i["category"],
                    "Severity": str(i["severity"]).upper(),
                    "Confidence": f"{float(i['confidence']) * 100:.1f}%",
                    "Location": i["location"],
                    "Department": i["department_name"],
                    "Team": i["team_name"],
                    "Status": i["status"],
                    "Source": "SIMULATED" if i.get("is_simulated") else "LIVE",
                    "Created (UTC)": _format_ts(i["created_at"]),
                }
                for i in incidents[:10]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No incidents yet. Go to **Detect & Report** to upload an image or video.")


def _render_detect_tab(rt: AppRuntime, conf: float) -> None:
    st.subheader("Camera-Free Image & Prerecorded Video Testing")
    st.caption(
        "All uploads are processed locally on the server by `models/cityscan_detector.pt` "
        "and clearly tagged as **SIMULATED** inputs."
    )

    if not rt.detector.is_ready:
        st.error(
            "YOLO weights not loaded at `models/cityscan_detector.pt`. "
            "CityScan AI returns 0 detections honestly instead of fabricating results."
        )

    mode_img, mode_vid = st.tabs(["Image Detection (SIMULATED)", "Prerecorded Video (SIMULATED CCTV)"])

    with mode_img:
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

                    t0 = cv2.getTickCount()
                    detections = rt.detector.detect_raw(packet) if rt.detector.is_ready else []
                    infer_ms = round(
                        (cv2.getTickCount() - t0) / max(1.0, cv2.getTickFrequency()) * 1000.0,
                        1,
                    )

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

                    if not detections:
                        st.info(
                            f"0 detections at confidence ≥ {conf:.2f} (honest YOLO result — "
                            "no detections fabricated). Try lowering the threshold in the sidebar "
                            "only if valid defects are faintly visible."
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

    with mode_vid:
        st.caption(
            "Processes prerecorded clips frame-by-frame on CPU with streaming memory bounds. "
            "On free-tier cloud CPU, keep clips short or increase frame stride."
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
            max_frames = c4.number_input("Max frames", min_value=5, max_value=120, value=40)
            vid_create_inc = st.checkbox("Create deduplicated incidents from episodes", value=True)
            vid_submit = st.form_submit_button("Process Video", type="primary")

        if vid_submit:
            if vid_file is None:
                st.warning("Please upload a video file first.")
            elif not rt.detector.is_ready:
                st.error("YOLO model is not ready.")
            else:
                suffix = Path(vid_file.name).suffix.lower() or ".mp4"
                cam_id = (vid_cam or "SIM_VIDEO_01").strip()
                loc = (vid_loc or "Uploaded Street Clip").strip()
                ev_dir = EVIDENCE_DIR / cam_id
                ev_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                    tmp_in.write(vid_file.getvalue())
                    tmp_src = Path(tmp_in.name)
                try:
                    out_dir = UPLOADS_DIR / "processed"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_vid = out_dir / f"{cam_id}_{uuid.uuid4().hex[:6]}.mp4"
                    with st.spinner("Running YOLO inference on sampled video frames..."):
                        summary = rt.detector.process_video(
                            tmp_src,
                            camera_id=cam_id,
                            output_video_path=out_vid,
                            evidence_dir=ev_dir,
                            sample_every_n_frames=int(stride),
                            max_frames=int(max_frames),
                            resize_width=rt.settings.camera_frame_width,
                            resize_height=rt.settings.camera_frame_height,
                        )
                    v1, v2, v3, v4 = st.columns(4)
                    v1.metric("Frames Processed", summary.frames_processed)
                    v2.metric("Total Detections", summary.total_detections)
                    v3.metric("Unique Episodes", summary.unique_event_episodes)
                    v4.metric("Processing FPS", f"{summary.processing_fps:.2f}")

                    st.caption(
                        f"Pothole detections: {summary.pothole_detections} | "
                        f"Garbage detections: {summary.garbage_detections} | "
                        f"Avg latency: {summary.avg_inference_ms} ms | "
                        f"Peak RAM: {summary.peak_rss_mb} MB | Label: `SIMULATED CCTV`"
                    )

                    if summary.episodes:
                        st.markdown("#### Annotated Episode Keyframes")
                        cols = st.columns(min(3, len(summary.episodes)))
                        for idx, ep in enumerate(summary.episodes[:6]):
                            p = _resolve_existing_path(ep.evidence_path)
                            if p is not None:
                                cols[idx % len(cols)].image(
                                    str(p),
                                    caption=f"Frame #{ep.frame_index} — {', '.join(ep.categories)}",
                                    width="stretch",
                                )

                        if vid_create_inc:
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
                                res_list = rt.incident_service.record_detections(pkt_ev, loc, ep.detections)
                                created_list.extend(r.incident for r in res_list if r.created)
                            if created_list:
                                st.success(
                                    f"Created {len(created_list)} incident(s): "
                                    + ", ".join(f"**{i['id']}**" for i in created_list)
                                )
                    else:
                        st.info("No potholes or garbage detected in sampled video frames (honest YOLO result).")

                    if summary.output_video_path and Path(summary.output_video_path).is_file():
                        out_path = Path(summary.output_video_path)
                        st.download_button(
                            "Download Annotated Video",
                            data=out_path.read_bytes(),
                            file_name=out_path.name,
                            mime="video/mp4" if out_path.suffix.lower() == ".mp4" else "video/x-msvideo",
                        )
                finally:
                    tmp_src.unlink(missing_ok=True)


def _render_gallery_tab(rt: AppRuntime) -> None:
    st.subheader("Original & Annotated Evidence Gallery")
    depts = rt.dept_repo.list_departments()
    teams = rt.dept_repo.list_teams()

    f1, f2, f3, f4, f5 = st.columns(5)
    search_q = f1.text_input("Search ID / Location", value="")
    status_filter = f2.selectbox("Status", ["All"] + ALL_STATUSES)
    cat_filter = f3.selectbox(
        "Category",
        ["All", "road_damage", "garbage_accumulation", "street_litter", "overflowing_dustbin"],
    )
    sev_filter = f4.selectbox("Severity", ["All", "critical", "high", "medium", "low"])
    dept_options = {"All": None, **{d["name"]: d["id"] for d in depts}}
    dept_choice = f5.selectbox("Department", list(dept_options.keys()))

    g1, g2, g3 = st.columns([1.4, 1.8, 1])
    team_options = {"All": None, **{f"{t['name']} ({t['zone']})": t["id"] for t in teams}}
    team_choice = g1.selectbox("Team", list(team_options.keys()))
    view_mode = g2.radio(
        "Evidence View",
        ["Side-by-Side", "Annotated Only", "Original Only"],
        horizontal=True,
    )

    items = _enriched_incidents(
        rt,
        status=None if status_filter == "All" else status_filter,
        category=None if cat_filter == "All" else cat_filter,
        severity=None if sev_filter == "All" else sev_filter,
        department_id=dept_options[dept_choice],
        team_id=team_options[team_choice],
        query=search_q.strip() or None,
    )

    dept_names = {str(d["id"]): str(d["name"]) for d in depts}
    csv_data = generate_csv_report(items, dept_names=dept_names)
    with g3:
        st.write("")
        st.download_button(
            f"Export CSV ({len(items)})",
            data=csv_data,
            file_name="cityscan_report.csv",
            mime="text/csv",
            width="stretch",
        )

    if not items:
        st.info("No incidents match the current filters.")
        return

    for inc in items:
        orig_p = _resolve_existing_path(inc.get("evidence_path"))
        ann_p = _resolve_existing_path(inc.get("annotated_evidence_path")) or orig_p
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
                if orig_p:
                    c_o.image(str(orig_p), caption="Original Frame", width="stretch")
                if ann_p:
                    c_a.image(str(ann_p), caption="YOLO Annotated Output", width="stretch")
            elif view_mode == "Annotated Only" and ann_p:
                st.image(str(ann_p), caption="YOLO Annotated Output", width=480)
            elif view_mode == "Original Only" and orig_p:
                st.image(str(orig_p), caption="Original Frame", width=480)

    st.subheader("Incident History Table")
    st.dataframe(
        [
            {
                "ID": i["id"],
                "Source": i["camera_id"],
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


def _render_manage_tab(rt: AppRuntime) -> None:
    st.subheader("Admin Incident Management & Team Assignment")
    incidents = _enriched_incidents(rt)
    if not incidents:
        st.info("No incidents available yet. Detect an issue in **Detect & Report** first.")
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
    depts = rt.dept_repo.list_departments()
    teams = rt.dept_repo.list_teams()

    orig_p = _resolve_existing_path(inc.get("evidence_path"))
    ann_p = _resolve_existing_path(inc.get("annotated_evidence_path")) or orig_p
    col1, col2 = st.columns(2)
    if orig_p:
        col1.image(str(orig_p), caption="Original Evidence", width="stretch")
    if ann_p:
        col2.image(str(ann_p), caption="YOLO Annotated Evidence", width="stretch")

    st.divider()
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
        sev_opts = ["low", "medium", "high", "critical"]
        cur_sev = str(inc["severity"]).lower()
        new_sev = a1.selectbox("Severity", sev_opts, index=sev_opts.index(cur_sev) if cur_sev in sev_opts else 1)
        cur_status = str(inc["status"])
        new_status = a2.selectbox(
            "Status",
            ALL_STATUSES,
            index=ALL_STATUSES.index(cur_status) if cur_status in ALL_STATUSES else 0,
        )
        new_assignee = a3.text_input("Assignee / Crew Lead", value=inc.get("assigned_to") or "")

        chosen_team_name = st.selectbox("Operational Team", t_names, index=t_names.index(cur_t_name))
        chosen_team_id = t_map.get(chosen_team_name)

        notes = st.text_area("Admin Notes", value=inc.get("admin_notes") or "", height=80)
        save_btn = st.form_submit_button("Save Updates & Assignment", type="primary")

    if save_btn:
        assignee_clean = new_assignee.strip() or None
        rt.incident_service.update_incident(
            selected_id,
            severity=new_sev,
            department_id=chosen_dept_id,
            team_id=chosen_team_id,
            assigned_to=assignee_clean,
            admin_notes=notes,
        )
        if new_status != cur_status:
            rt.incident_service.update_status(selected_id, new_status, admin_notes=notes)
        elif (
            (assignee_clean != inc.get("assigned_to") or chosen_team_id != inc.get("team_id"))
            and (assignee_clean or chosen_team_id)
            and cur_status in ("Detected", "New", "Reported")
        ):
            rt.incident_service.assign_incident(
                selected_id,
                assigned_to=assignee_clean,
                department_id=chosen_dept_id,
                team_id=chosen_team_id,
                notes=notes,
            )
        st.success(f"Updated incident **{selected_id}**.")
        st.rerun()

    b1, b2 = st.columns(2)
    if b1.button("✅ Confirm Resolution", width="stretch"):
        rt.verification_service.admin_confirm_resolution(selected_id, notes=notes or "Confirmed by admin.")
        st.success(f"Resolution confirmed for {selected_id}.")
        st.rerun()
    if b2.button("↩️ Reject & Reopen", width="stretch"):
        rt.verification_service.admin_reject_resolution(selected_id, notes=notes or "Reopened for rework.")
        st.warning(f"Incident {selected_id} reopened and verification rescheduled.")
        st.rerun()

    vers = rt.verification_service.list_verifications(incident_id=selected_id)
    if vers:
        st.markdown("#### Verification History")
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
                    "Similarity": f"{float(v['similarity_score']):.2f}" if v.get("similarity_score") is not None else "—",
                    "Result": v.get("comparison_result") or v.get("notes") or "",
                    "Checked (UTC)": _format_ts(v["checked_at"]),
                }
                for v in vers
            ],
            width="stretch",
            hide_index=True,
        )


def _render_verification_tab(rt: AppRuntime) -> None:
    st.subheader("Simulated 24-Hour Verification (Before / After Upload)")
    st.caption(
        "Labeled **`ADMIN UPLOADED — DEMO MODE`**. Runs your real YOLO model on the uploaded "
        "after-image and computes background scene similarity against the before-image."
    )

    incidents = _enriched_incidents(rt)
    if not incidents:
        st.info("No incidents yet. Create one in **Detect & Report** first.")
        return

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
            before_frame = _decode_image_upload(before_upload.getvalue()) if before_upload is not None else None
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
                        actor="streamlit-admin",
                    )
                if res is None:
                    st.error("Incident not found.")
                else:
                    ver = res["verification"]
                    outcome = ver["outcome"]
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
                    b_path = _resolve_existing_path(res.get("before_annotated_path") or res.get("before_evidence_path"))
                    a_path = _resolve_existing_path(ver.get("annotated_evidence_path") or ver.get("evidence_path"))
                    c1, c2 = st.columns(2)
                    if b_path:
                        c1.image(str(b_path), caption="Before Evidence (YOLO Annotated)", width="stretch")
                    if a_path:
                        c2.image(str(a_path), caption="After Evidence (YOLO Annotated)", width="stretch")

    st.divider()
    st.markdown("#### Verification Audit History")
    all_vers = rt.verification_service.list_verifications()
    if all_vers:
        st.dataframe(
            [
                {
                    "Verification ID": v["id"],
                    "Incident ID": v["incident_id"],
                    "Source": "DEMO UPLOAD" if v["evidence_source"] == "admin_upload_demo" else v["evidence_source"],
                    "Outcome": v["outcome"],
                    "Dets (Before→After)": (
                        f"{v.get('original_detection_count') if v.get('original_detection_count') is not None else '—'}"
                        f" → {v.get('new_detection_count') if v.get('new_detection_count') is not None else '—'}"
                    ),
                    "Similarity": f"{float(v['similarity_score']):.2f}" if v.get("similarity_score") is not None else "—",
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


def main() -> None:
    st.set_page_config(
        page_title="CityScan AI — Smart-City Detection",
        page_icon="🏙️",
        layout="wide",
    )
    rt = get_runtime()
    conf, _iou = _render_sidebar(rt)

    st.title("CityScan AI — Smart-City Cleanliness Command Center")
    st.caption(
        "Real YOLO pothole & garbage detection · Automatic incidents with unique IDs & severity · "
        "Original & annotated evidence · Team assignment · Simulated 24h verification"
    )

    tab_ov, tab_det, tab_gal, tab_mng, tab_ver = st.tabs(
        [
            "📊 Overview",
            "📸 Detect & Report",
            "🖼️ Incidents & Gallery",
            "🛠️ Manage & Assign",
            "🔄 Simulated 24h Verification",
        ]
    )
    with tab_ov:
        _render_overview(rt)
    with tab_det:
        _render_detect_tab(rt, conf)
    with tab_gal:
        _render_gallery_tab(rt)
    with tab_mng:
        _render_manage_tab(rt)
    with tab_ver:
        _render_verification_tab(rt)


if __name__ == "__main__":
    main()
