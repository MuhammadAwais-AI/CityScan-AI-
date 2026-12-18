"""FastAPI backend and web dashboard server for CityScan AI."""

from __future__ import annotations

import base64
import csv
import io
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import ConnectionStatus, FramePacket, SourceType
from app.cv_engine.detector import discover_models, draw_detections, get_hardware_capabilities
from app.cv_engine.ingestion import generate_mediamtx_config, get_ingestion_capabilities
from app.database.models import IncidentStatus, ensure_utc
from app.runtime import AppRuntime
from app.scale_profiles import list_scale_profiles
from app.security import (
    RateLimiter,
    create_access_token,
    hash_password,
    verify_access_token,
    verify_admin_credentials,
    verify_password,
)

logger = logging.getLogger("cityscan.api")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class LoginRequest(BaseModel):
    username: str
    password: str


class CameraCreateRequest(BaseModel):
    id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    source: str = Field(min_length=1, max_length=512)
    location: str = Field(min_length=1, max_length=255)
    source_type: str | None = None
    camera_group: str = Field(default="default", max_length=64)
    latitude: float | None = None
    longitude: float | None = None
    target_fps: float = Field(default=1.0, gt=0.0)
    sampling_interval_seconds: float | None = Field(default=None, gt=0.0)
    frame_width: int | None = Field(default=None, ge=160)
    frame_height: int | None = Field(default=None, ge=120)
    ingestion_backend: str | None = None
    is_active: bool = True
    connect_now: bool = False


class IncidentStatusRequest(BaseModel):
    status: str
    admin_notes: str | None = None


class IncidentAssignRequest(BaseModel):
    assigned_to: str | None = Field(default=None, max_length=120)
    notes: str | None = None


class AdminReviewRequest(BaseModel):
    notes: str | None = None
    reschedule_delay_seconds: float | None = None


class NotificationConfigRequest(BaseModel):
    enabled: bool | None = None
    mode: str | None = None
    authority_emails: str | None = None
    notify_on_new_incident: bool | None = None
    notify_on_unresolved: bool | None = None
    notify_on_resolved: bool | None = None
    notify_on_camera_offline: bool | None = None
    notify_on_verification_failure: bool | None = None


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=6, max_length=128)
    role: str = Field(default="viewer")
    email: str | None = None
    is_active: bool = True


def create_app(
    settings: Settings | None = None,
    runtime: AppRuntime | None = None,
    auto_start: bool | None = None,
) -> FastAPI:
    """Construct the FastAPI application with lifecycle management and REST endpoints."""
    cfg = settings or (runtime.settings if runtime is not None else get_settings())
    should_auto_start = cfg.auto_start_monitoring if auto_start is None else auto_start
    owns_runtime = runtime is None

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_runtime = runtime or AppRuntime(settings=cfg)
        active_runtime.load_configured_cameras()
        fastapi_app.state.runtime = active_runtime
        if should_auto_start:
            active_runtime.start_background_services()
        logger.info("CityScan AI FastAPI application started (auto_start=%s).", should_auto_start)
        try:
            yield
        finally:
            if owns_runtime:
                active_runtime.shutdown()
            elif should_auto_start:
                active_runtime.stop_background_services()
            logger.info("CityScan AI FastAPI application stopped.")

    app = FastAPI(
        title="CityScan AI",
        description="Autonomous 24/7 smart-city cleanliness monitoring, verification, and alert API.",
        version="1.0.0",
        lifespan=lifespan,
    )

    allowed_origins = [
        origin.strip()
        for origin in cfg.cors_allowed_origins.split(",")
        if origin.strip()
    ] or ["http://127.0.0.1:8000"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    rate_limiter = RateLimiter()

    @app.middleware("http")
    async def rate_limit_and_security_headers(request, call_next):
        client_host = request.client.host if request.client else "unknown"
        path = request.url.path
        if path.startswith("/api/"):
            is_login = path == "/api/auth/login"
            limit = cfg.login_rate_limit_per_minute if is_login else cfg.rate_limit_requests_per_minute
            bucket = f"{client_host}:{'login' if is_login else 'api'}"
            allowed, retry_after = rate_limiter.allow(bucket, limit=limit, window_seconds=60.0)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Try again shortly."},
                    headers={"Retry-After": str(retry_after)},
                )
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    def get_runtime() -> AppRuntime:
        rt = getattr(app.state, "runtime", None)
        if rt is None:
            raise HTTPException(status_code=503, detail="Application runtime is not initialized.")
        return rt

    def require_user(
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, object]:
        raw_token = ""
        if authorization and authorization.lower().startswith("bearer "):
            raw_token = authorization.split(" ", 1)[1].strip()
        elif token:
            raw_token = token.strip()

        payload = verify_access_token(raw_token, rt.settings.auth_secret_key)
        if payload is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required or token expired.",
            )
        return payload

    def require_roles(*allowed_roles: str):
        def _checker(user: dict[str, object] = Depends(require_user)) -> dict[str, object]:
            role = str(user.get("role") or "admin")
            if role not in allowed_roles:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Role {role!r} lacks permission for this action.",
                )
            return user

        return _checker

    require_admin = require_roles("admin")
    require_operator = require_roles("admin", "operator")
    require_viewer = require_roles("admin", "operator", "viewer")

    def _audit(
        rt: AppRuntime,
        actor_payload: dict[str, object],
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        details: dict[str, Any] | None = None,
        status_label: str = "success",
    ) -> None:
        try:
            rt.audit_repo.log(
                actor=str(actor_payload.get("sub") or "unknown"),
                actor_role=str(actor_payload.get("role") or "unknown"),
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                details=details,
                status=status_label,
            )
        except Exception as exc:
            logger.debug("Audit log write skipped: %s", exc)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_dashboard():
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.is_file():
            return HTMLResponse(
                "<h1>CityScan AI API</h1><p>Frontend assets not found. Visit <a href='/docs'>/docs</a>.</p>"
            )
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def public_health(rt: AppRuntime = Depends(get_runtime)) -> dict[str, Any]:
        """Basic health check endpoint."""
        return {
            "status": "ok",
            "app": rt.settings.app_name,
            **rt.status_summary(),
        }

    # --- Authentication & RBAC ---
    @app.post("/api/auth/login")
    def admin_login(body: LoginRequest, rt: AppRuntime = Depends(get_runtime)) -> dict[str, Any]:
        user_record = rt.user_repo.get_by_username(body.username)
        role = "viewer"
        authenticated = False

        if user_record is not None:
            user_dict, password_hash = user_record
            if user_dict.get("is_active") and verify_password(body.password, password_hash):
                authenticated = True
                role = str(user_dict.get("role") or "viewer")
                rt.user_repo.record_login(body.username)
        elif verify_admin_credentials(
            body.username,
            body.password,
            rt.settings.admin_username,
            rt.settings.admin_password,
        ):
            authenticated = True
            role = "admin"

        if not authenticated:
            rt.audit_repo.log(
                actor=body.username,
                actor_role="anonymous",
                action="login_failed",
                resource_type="auth",
                status="denied",
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid administrator username or password.",
            )

        token, expires_at = create_access_token(
            username=body.username,
            secret_key=rt.settings.auth_secret_key,
            ttl_minutes=rt.settings.auth_token_ttl_minutes,
            role=role,
        )
        rt.audit_repo.log(
            actor=body.username,
            actor_role=role,
            action="login_success",
            resource_type="auth",
        )
        return {
            "access_token": token,
            "token_type": "bearer",
            "username": body.username,
            "role": role,
            "expires_at": expires_at,
        }

    @app.get("/api/auth/me")
    def auth_me(user: dict[str, object] = Depends(require_viewer)) -> dict[str, object]:
        return {
            "username": user.get("sub"),
            "role": user.get("role", "admin"),
            "exp": user.get("exp"),
        }

    @app.get("/api/users")
    def list_users(
        _admin: dict[str, object] = Depends(require_admin),
        rt: AppRuntime = Depends(get_runtime),
    ) -> list[dict[str, Any]]:
        return rt.user_repo.list_users()

    @app.post("/api/users", status_code=status.HTTP_201_CREATED)
    def create_or_update_user(
        body: UserCreateRequest,
        admin: dict[str, object] = Depends(require_admin),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        try:
            user = rt.user_repo.upsert_user(
                username=body.username.strip(),
                password_hash=hash_password(body.password),
                role_name=body.role.strip().lower(),
                email=body.email,
                is_active=body.is_active,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _audit(rt, admin, "upsert_user", "user", str(user["username"]), {"role": user["role"]})
        return user

    @app.get("/api/audit-logs")
    def list_audit_logs(
        limit: int = Query(default=100, ge=1, le=500),
        _admin: dict[str, object] = Depends(require_admin),
        rt: AppRuntime = Depends(get_runtime),
    ) -> list[dict[str, Any]]:
        return rt.audit_repo.list_logs(limit=limit)

    # --- Overview & System Health ---
    @app.get("/api/overview")
    def get_overview(
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        cameras = rt.camera_manager.list_cameras()
        incidents = rt.incident_service.list_incidents()
        jobs = rt.verification_service.list_scheduled_jobs()
        worker_stats = rt.monitoring_worker.get_stats()

        connected = sum(
            1 for c in cameras if c["connection_status"] == ConnectionStatus.CONNECTED.value
        )
        disconnected = len(cameras) - connected
        simulated_cameras = sum(1 for c in cameras if bool(c.get("is_simulated")))
        real_cameras = len(cameras) - simulated_cameras

        resolved_count = sum(1 for i in incidents if i["status"] == IncidentStatus.RESOLVED.value)
        pending_count = len(incidents) - resolved_count
        reopened_count = sum(1 for i in incidents if i["status"] == IncidentStatus.REOPENED.value)

        category_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        for inc in incidents:
            cat = str(inc["category"])
            st = str(inc["status"])
            category_counts[cat] = category_counts.get(cat, 0) + 1
            status_counts[st] = status_counts.get(st, 0) + 1

        pending_jobs = sum(1 for j in jobs if j["status"] in ("pending", "running"))
        overview_payload = {
            "cameras": {
                "total": len(cameras),
                "connected": connected,
                "disconnected": disconnected,
                "simulated": simulated_cameras,
                "real": real_cameras,
            },
            "incidents": {
                "total": len(incidents),
                "pending": pending_count,
                "resolved": resolved_count,
                "reopened": reopened_count,
                "by_category": category_counts,
                "by_status": status_counts,
            },
            "verifications": {
                "pending_jobs": pending_jobs,
                "total_jobs": len(jobs),
            },
            "worker": worker_stats,
            "scheduler_running": rt.verification_scheduler.is_running,
            "demo_mode": rt.settings.demo_mode or simulated_cameras > 0,
            "demo_cameras_active": simulated_cameras,
            "scale_profile": rt.settings.scale_profile,
        }
        rt.redis_broker.set_cache("dashboard:overview", overview_payload, ttl_seconds=5)
        return overview_payload

    @app.get("/api/system/health")
    def get_system_health(
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        cameras = rt.camera_manager.list_cameras()
        jobs = rt.verification_service.list_scheduled_jobs()
        pending_jobs = [j for j in jobs if j["status"] in ("pending", "running")]
        mem = psutil.virtual_memory()
        cpu_percent = psutil.cpu_percent(interval=0.0)
        infra = rt.infrastructure_health()
        return {
            "worker": rt.monitoring_worker.get_stats(),
            "scheduler_running": rt.verification_scheduler.is_running,
            "cpu_percent": cpu_percent,
            "memory_percent": mem.percent,
            "memory_used_mb": round(mem.used / (1024 * 1024), 1),
            "memory_total_mb": round(mem.total / (1024 * 1024), 1),
            "hardware": get_hardware_capabilities(),
            "infrastructure": infra,
            "ingestion": infra["ingestion"],
            "database": infra["database"],
            "redis": infra["redis"],
            "storage": infra["storage"],
            "scale_profile": rt.settings.scale_profile,
            "available_profiles": list_scale_profiles(),
            "camera_failures_total": sum(int(c["consecutive_failures"]) for c in cameras),
            "pending_scheduled_jobs": len(pending_jobs),
            "detector_ready": rt.detector.is_ready,
            "detector_model": rt.detector.model_name,
            "detector_health": rt.detector.get_health(),
            "demo_mode": rt.settings.demo_mode,
        }

    @app.get("/api/detector/health")
    def get_detector_health(
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        worker_stats = rt.monitoring_worker.get_stats()
        return {
            "detector": rt.detector.get_health(),
            "inference_service": worker_stats.get("inference", {}),
        }

    @app.get("/api/models/status")
    def get_model_status(
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        """Inspect discovered .pt/.onnx/.engine weights, compatibility, classes, and active device."""
        det_health = rt.detector.get_health()
        discovery = discover_models(
            models_dir=Path(rt.settings.yolo_model_path).parent,
            configured_model_path=rt.settings.yolo_model_path,
            device=rt.settings.cv_device,
        )
        if det_health["ready"] and det_health.get("is_cleanliness_specialized"):
            overall_status = "loaded"
        elif det_health["ready"] and det_health.get("model_profile") == "coco_general":
            overall_status = "coco_general"
        elif discovery["models"] and all(not m["compatible"] for m in discovery["models"]):
            overall_status = "incompatible"
        elif det_health["load_error"] and Path(rt.settings.yolo_model_path).is_file():
            overall_status = "incompatible"
        else:
            overall_status = "unavailable"
        return {
            "status": overall_status,
            "active_detector": det_health,
            "discovery": discovery,
            "hardware": get_hardware_capabilities(),
        }

    @app.get("/api/config/runtime")
    def get_sanitized_runtime_config(
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        """Return non-secret runtime settings for dashboard Config & Settings view."""
        s = rt.settings
        return {
            "app_name": s.app_name,
            "app_env": s.app_env,
            "scale_profile": s.scale_profile,
            "demo_mode": s.demo_mode,
            "verification_interval_hours": s.verification_interval_hours,
            "demo_verification_interval_seconds": s.demo_verification_interval_seconds,
            "camera_sampling_interval_seconds": s.camera_sampling_interval_seconds,
            "camera_frame_width": s.camera_frame_width,
            "camera_frame_height": s.camera_frame_height,
            "default_ingestion_backend": s.default_ingestion_backend,
            "yolo_model_path": s.yolo_model_path,
            "yolo_model_profile": s.yolo_model_profile,
            "yolo_allow_coco_fallback": s.yolo_allow_coco_fallback,
            "cv_device": s.cv_device,
            "confidence_threshold": s.confidence_threshold,
            "iou_threshold": s.iou_threshold,
            "detection_confirmation_frames": s.detection_confirmation_frames,
            "inference_workers": s.inference_workers,
            "inference_batch_size": s.inference_batch_size,
            "frame_queue_max_size": s.frame_queue_max_size,
            "max_upload_mb": s.max_upload_mb,
            "rate_limit_requests_per_minute": s.rate_limit_requests_per_minute,
        }

    @app.get("/api/infrastructure/status")
    def infrastructure_status(
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        return rt.infrastructure_health()

    @app.get("/api/scale/profiles")
    def get_scale_profiles(
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        return {
            "active_profile": rt.settings.scale_profile,
            "profiles": list_scale_profiles(),
        }

    @app.post("/api/monitoring/start")
    def start_monitoring(
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        rt.start_background_services()
        _audit(rt, operator, "start_monitoring", "monitoring")
        return rt.status_summary()

    @app.post("/api/monitoring/stop")
    def stop_monitoring(
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        rt.stop_background_services(timeout=5.0)
        _audit(rt, operator, "stop_monitoring", "monitoring")
        return rt.status_summary()

    # --- Cameras & Simulated Video Upload ---
    @app.get("/api/cameras")
    def list_cameras(
        group: str | None = Query(default=None),
        active_only: bool = Query(default=False),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> list[dict[str, Any]]:
        return rt.camera_manager.list_cameras(active_only=active_only, group=group)

    @app.post("/api/cameras", status_code=status.HTTP_201_CREATED)
    def add_camera(
        body: CameraCreateRequest,
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        try:
            cam = rt.camera_manager.register_camera(
                camera_id=body.id.strip(),
                name=body.name.strip(),
                source=body.source.strip(),
                location=body.location.strip(),
                source_type=body.source_type,
                camera_group=body.camera_group,
                latitude=body.latitude,
                longitude=body.longitude,
                is_active=body.is_active,
                frame_width=body.frame_width,
                frame_height=body.frame_height,
                target_fps=body.target_fps,
                sampling_interval_seconds=body.sampling_interval_seconds,
                ingestion_backend=body.ingestion_backend,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if body.connect_now:
            rt.camera_manager.connect_camera(str(cam["id"]))
            cam = rt.camera_manager.get_camera(str(cam["id"])) or cam
        _audit(rt, operator, "register_camera", "camera", str(cam["id"]), {"location": cam["location"]})
        return cam

    @app.delete("/api/cameras/{camera_id}")
    def delete_camera(
        camera_id: str,
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, object]:
        removed = rt.camera_manager.remove_camera(camera_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Camera {camera_id!r} not found.")
        _audit(rt, operator, "delete_camera", "camera", camera_id)
        return {"deleted": True, "camera_id": camera_id}

    @app.post("/api/cameras/{camera_id}/reconnect")
    def reconnect_camera(
        camera_id: str,
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        cam = rt.camera_manager.get_camera(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Camera {camera_id!r} not found.")
        ok = rt.camera_manager.connect_camera(camera_id)
        updated = rt.camera_manager.get_camera(camera_id)
        _audit(rt, operator, "reconnect_camera", "camera", camera_id, {"connected": ok})
        return {"connected": ok, "camera": updated}

    @app.get("/api/cameras/{camera_id}/preview")
    def camera_preview(
        camera_id: str,
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> Response:
        cam = rt.camera_manager.get_camera(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Camera {camera_id!r} not found.")
        jpeg_bytes = rt.camera_manager.get_preview_jpeg(camera_id)
        if jpeg_bytes is None:
            raise HTTPException(status_code=503, detail="Camera preview frame unavailable.")
        return Response(content=jpeg_bytes, media_type="image/jpeg")

    @app.get("/api/cameras/{camera_id}/health-history")
    def camera_health_history(
        camera_id: str,
        limit: int = Query(default=50, ge=1, le=500),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> list[dict[str, Any]]:
        cam = rt.camera_manager.get_camera(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Camera {camera_id!r} not found.")
        return rt.camera_repo.list_health_history(camera_id=camera_id, limit=limit)

    @app.get("/api/ingestion/capabilities")
    def ingestion_capabilities(
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        return {
            **get_ingestion_capabilities(
                ffmpeg_path=rt.settings.ffmpeg_path,
                gst_launch_path=rt.settings.gst_launch_path,
                mediamtx_rtsp_base=rt.settings.mediamtx_rtsp_base,
            ),
            "default_backend": rt.settings.default_ingestion_backend,
            "rtsp_transport": rt.settings.rtsp_transport,
            "fallback_to_opencv": rt.settings.ingestion_fallback_to_opencv,
        }

    @app.get("/api/ingestion/mediamtx-config")
    def mediamtx_config(
        _admin: dict[str, object] = Depends(require_admin),
        rt: AppRuntime = Depends(get_runtime),
    ) -> Response:
        yaml_text = generate_mediamtx_config(rt.camera_manager.list_cameras())
        return Response(content=yaml_text, media_type="text/plain")

    @app.post("/api/uploads/video", status_code=status.HTTP_201_CREATED)
    async def upload_demo_video(
        file: UploadFile = File(...),
        camera_id: str = Form(default="demo-street-01"),
        camera_name: str = Form(default="Simulated Street Camera"),
        location: str = Form(default="Uploaded Demo Street"),
        camera_group: str = Form(default="default"),
        sampling_interval_seconds: float | None = Form(default=None),
        ingestion_backend: str | None = Form(default=None),
        latitude: float | None = Form(default=None),
        longitude: float | None = Form(default=None),
        register_camera: bool = Form(default=True),
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        safe_name = Path(file.filename or "demo.mp4").name
        if not safe_name or safe_name in (".", ".."):
            raise HTTPException(status_code=400, detail="Invalid upload filename.")
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video extension {ext!r}. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
            )
        uploads_dir = Path(rt.settings.uploads_dir)
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = uploads_dir / safe_name
        content = await file.read()
        max_bytes = int(rt.settings.max_upload_mb) * 1024 * 1024
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {rt.settings.max_upload_mb} MB.",
            )
        dest.write_bytes(content)

        # Extract basic video stream metadata & first frame preview to verify frame extraction
        cap = cv2.VideoCapture(str(dest))
        video_info: dict[str, Any] = {"readable": False}
        if cap.isOpened():
            try:
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                ok, sample_frame = cap.read()
                preview_b64 = None
                if ok and sample_frame is not None:
                    h, w = sample_frame.shape[:2]
                    ok_enc, buf = cv2.imencode(".jpg", sample_frame)
                    if ok_enc:
                        preview_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
                    video_info = {
                        "readable": True,
                        "frame_count": frame_count,
                        "fps": round(fps, 2),
                        "duration_seconds": round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else None,
                        "width": int(w),
                        "height": int(h),
                        "is_simulated": True,
                        "sample_preview_data_url": preview_b64,
                    }
            finally:
                cap.release()

        registered = None
        if register_camera:
            try:
                registered = rt.camera_manager.register_camera(
                    camera_id=camera_id.strip(),
                    name=camera_name.strip(),
                    source=str(dest),
                    location=location.strip(),
                    source_type=SourceType.SIMULATED,
                    camera_group=camera_group,
                    sampling_interval_seconds=sampling_interval_seconds,
                    ingestion_backend=ingestion_backend,
                    latitude=latitude,
                    longitude=longitude,
                    is_active=True,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"uploaded_path": str(dest), "video_info": video_info, "camera": registered}

    @app.post("/api/uploads/image")
    async def test_image_inference(
        file: UploadFile = File(...),
        camera_id: str = Form(default="SIM_IMAGE_TEST"),
        location: str = Form(default="Uploaded Test Image"),
        create_incident: bool = Form(default=False),
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        """Run honest single-image detection & annotated preview generation without a physical camera."""
        safe_name = Path(file.filename or "sample.jpg").name
        if not safe_name or safe_name in (".", ".."):
            raise HTTPException(status_code=400, detail="Invalid upload filename.")
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image extension {ext!r}. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}",
            )

        content = await file.read()
        max_bytes = int(rt.settings.max_upload_mb) * 1024 * 1024
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds maximum allowed size of {rt.settings.max_upload_mb} MB.",
            )

        arr = np.frombuffer(content, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Unable to decode uploaded image.")

        target_w = int(rt.settings.camera_frame_width)
        target_h = int(rt.settings.camera_frame_height)
        h, w = frame.shape[:2]
        if w != target_w or h != target_h:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

        now = datetime.now(timezone.utc)
        packet = FramePacket(
            camera_id=camera_id.strip() or "SIM_IMAGE_TEST",
            frame=frame,
            captured_at=now,
            source_type=SourceType.SIMULATED,
            is_simulated=True,
            width=frame.shape[1],
            height=frame.shape[0],
            frame_index=1,
        )

        t0 = time.perf_counter()
        detections = rt.detector.detect_raw(packet) if rt.detector.is_ready else []
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        annotated = draw_detections(
            packet.frame,
            detections,
            camera_id=packet.camera_id,
            captured_at=now,
        )
        preview_dir = Path(rt.settings.uploads_dir) / "image_tests"
        preview_dir.mkdir(parents=True, exist_ok=True)
        annotated_file = preview_dir / f"{packet.camera_id}_{int(now.timestamp())}.jpg"
        cv2.imwrite(str(annotated_file), annotated)

        ok_enc, buf = cv2.imencode(".jpg", annotated)
        annotated_data_url = (
            "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            if ok_enc
            else None
        )

        created_incidents: list[dict[str, Any]] = []
        if create_incident and detections:
            if rt.camera_manager.get_camera(packet.camera_id) is None:
                rt.camera_manager.register_camera(
                    camera_id=packet.camera_id,
                    name="Simulated Image Tester",
                    source=str(annotated_file),
                    source_type=SourceType.SIMULATED,
                    location=location.strip() or "Uploaded Test Image",
                    is_active=False,
                )
            inc_results = rt.incident_service.record_detections(
                packet,
                location.strip() or "Uploaded Test Image",
                detections,
            )
            created_incidents = [r.incident for r in inc_results if r.created]

        det_health = rt.detector.get_health()
        _audit(
            rt,
            operator,
            "image_inference_test",
            "upload_image",
            packet.camera_id,
            {"detections": len(detections), "detector_ready": rt.detector.is_ready},
        )
        return {
            "is_simulated": True,
            "feed_label": "SIMULATED",
            "camera_id": packet.camera_id,
            "filename": safe_name,
            "width": packet.width,
            "height": packet.height,
            "detector_ready": rt.detector.is_ready,
            "detector_model": rt.detector.model_name,
            "is_cleanliness_specialized": det_health.get("is_cleanliness_specialized", False),
            "device": det_health.get("device", "cpu"),
            "inference_ms": infer_ms,
            "detections_count": len(detections),
            "detections": [
                {
                    "category": d.category,
                    "label": d.label,
                    "confidence": round(float(d.confidence), 4),
                    "severity": d.severity,
                    "bbox": list(d.bbox),
                }
                for d in detections
            ],
            "created_incidents": created_incidents,
            "annotated_image_path": str(annotated_file),
            "annotated_image_data_url": annotated_data_url,
            "note": (
                None
                if rt.detector.is_ready
                else "No trained YOLO weights loaded (YOLO_MODEL_PATH missing); 0 detections returned honestly without fabrication."
            ),
        }

    # --- Incidents & Reports ---
    @app.get("/api/incidents/report/export")
    def export_incidents_report(
        format: str = Query(default="csv"),
        camera_id: str | None = Query(default=None),
        status_filter: str | None = Query(default=None, alias="status"),
        category: str | None = Query(default=None),
        start_date: str | None = Query(default=None),
        end_date: str | None = Query(default=None),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> Response:
        items = rt.incident_service.list_incidents(
            camera_id=camera_id,
            status=status_filter,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        if format.lower() == "json":
            payload = json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "incidents": items}, indent=2)
            return Response(
                content=payload,
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="cityscan_report.json"'},
            )

        output = io.StringIO()
        fieldnames = [
            "id",
            "camera_id",
            "location",
            "category",
            "severity",
            "confidence",
            "status",
            "verification_outcome",
            "admin_review_status",
            "is_simulated",
            "observation_count",
            "created_at",
            "verification_due_at",
            "resolved_at",
            "evidence_path",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for row in items:
            writer.writerow({k: row.get(k) for k in fieldnames})
        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="cityscan_report.csv"'},
        )

    @app.get("/api/incidents")
    def list_incidents(
        camera_id: str | None = Query(default=None),
        status_filter: str | None = Query(default=None, alias="status"),
        category: str | None = Query(default=None),
        start_date: str | None = Query(default=None),
        end_date: str | None = Query(default=None),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> list[dict[str, Any]]:
        incidents = rt.incident_service.list_incidents(
            camera_id=camera_id,
            status=status_filter,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        cams_by_id = {str(c["id"]): c for c in rt.camera_manager.list_cameras()}
        for inc in incidents:
            cam = cams_by_id.get(str(inc["camera_id"]))
            inc["latitude"] = cam["latitude"] if cam else None
            inc["longitude"] = cam["longitude"] if cam else None
            inc["camera_name"] = cam["name"] if cam else inc["camera_id"]
        return incidents

    @app.get("/api/incidents/{incident_id}")
    def get_incident_detail(
        incident_id: str,
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        inc = rt.incident_service.get_incident(incident_id)
        if inc is None:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id!r} not found.")
        cam = rt.camera_manager.get_camera(str(inc["camera_id"]))
        return {
            "incident": inc,
            "camera": cam,
            "verifications": rt.verification_service.list_verifications(incident_id=incident_id),
            "scheduled_jobs": rt.verification_service.list_scheduled_jobs(incident_id=incident_id),
            "notifications": rt.notification_service.list_notifications(incident_id=incident_id),
            "detections": rt.incident_repo.list_detections(incident_id=incident_id),
            "evidence_records": rt.evidence_repo.list_for_incident(incident_id=incident_id),
        }

    @app.patch("/api/incidents/{incident_id}/status")
    def update_incident_status(
        incident_id: str,
        body: IncidentStatusRequest,
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        try:
            updated = rt.incident_service.update_status(
                incident_id=incident_id,
                new_status=body.status,
                admin_notes=body.admin_notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id!r} not found.")
        _audit(rt, operator, "update_incident_status", "incident", incident_id, {"status": body.status})
        return updated

    @app.patch("/api/incidents/{incident_id}/assign")
    def assign_incident(
        incident_id: str,
        body: IncidentAssignRequest,
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        updated = rt.incident_service.assign_incident(
            incident_id=incident_id,
            assigned_to=body.assigned_to,
            notes=body.notes,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id!r} not found.")
        if updated.get("assigned_to"):
            rt.notification_service.notify_incident_assigned(updated, str(updated["assigned_to"]))
        _audit(rt, operator, "assign_incident", "incident", incident_id, {"assigned_to": updated.get("assigned_to")})
        return updated

    @app.post("/api/incidents/{incident_id}/confirm-resolution")
    def confirm_resolution(
        incident_id: str,
        body: AdminReviewRequest | None = None,
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        updated = rt.verification_service.admin_confirm_resolution(
            incident_id,
            notes=body.notes if body else None,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id!r} not found.")
        _audit(rt, operator, "confirm_resolution", "incident", incident_id)
        return updated

    @app.post("/api/incidents/{incident_id}/reject-resolution")
    def reject_resolution(
        incident_id: str,
        body: AdminReviewRequest | None = None,
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        updated = rt.verification_service.admin_reject_resolution(
            incident_id,
            notes=body.notes if body else None,
            reschedule_delay_seconds=body.reschedule_delay_seconds if body else None,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id!r} not found.")
        _audit(rt, operator, "reject_resolution", "incident", incident_id)
        return updated

    @app.post("/api/incidents/{incident_id}/verify-now")
    def verify_incident_now(
        incident_id: str,
        operator: dict[str, object] = Depends(require_operator),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        inc = rt.incident_service.get_incident(incident_id)
        if inc is None:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id!r} not found.")
        pending = rt.verification_service.list_scheduled_jobs(status="pending", incident_id=incident_id)
        if pending:
            job_id = str(pending[0]["id"])
        else:
            job = rt.verification_service.schedule_verification(
                incident_id=incident_id,
                scheduled_at=datetime.now(timezone.utc),
            )
            job_id = str(job["id"])
        _audit(rt, operator, "verify_now", "incident", incident_id, {"job_id": job_id})
        return rt.verification_service.execute_job(job_id)

    # --- Evidence Image Serving (path-traversal safe, supports local & S3/MinIO) ---
    @app.get("/api/evidence/file")
    def get_evidence_image(
        path: str = Query(...),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> Response:
        found = rt.storage_service.read_evidence_bytes(path)
        if found is None:
            raise HTTPException(status_code=404, detail="Evidence image not found.")
        data, content_type = found
        return Response(content=data, media_type=content_type)

    # --- 24-Hour Verification History & Countdowns ---
    @app.get("/api/verifications")
    def list_verifications(
        incident_id: str | None = Query(default=None),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        jobs = rt.verification_service.list_scheduled_jobs(incident_id=incident_id)
        for job in jobs:
            due = ensure_utc(datetime.fromisoformat(str(job["scheduled_at"])))
            job["seconds_remaining"] = int((due - now).total_seconds())
        history = rt.verification_service.list_verifications(incident_id=incident_id)
        return {"history": history, "scheduled_jobs": jobs}

    # --- Notifications & Admin Notification Config ---
    @app.get("/api/notifications")
    def list_notifications(
        incident_id: str | None = Query(default=None),
        delivery_status: str | None = Query(default=None),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> list[dict[str, Any]]:
        return rt.notification_service.list_notifications(
            incident_id=incident_id,
            delivery_status=delivery_status,
        )

    @app.post("/api/notifications/retry-failed")
    def retry_failed_notifications(
        _admin: dict[str, object] = Depends(require_admin),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        retried = rt.notification_service.retry_failed_notifications()
        return {"retried_count": len(retried), "results": retried}

    @app.get("/api/notifications/config")
    def get_notification_config(
        _admin: dict[str, object] = Depends(require_admin),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        return rt.notification_service.get_config()

    @app.put("/api/notifications/config")
    def update_notification_config(
        body: NotificationConfigRequest,
        admin: dict[str, object] = Depends(require_admin),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        try:
            updated = rt.notification_service.update_config(body.model_dump())
            _audit(rt, admin, "update_notification_config", "notification_config", "1")
            return updated
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/notifications/in-app")
    def list_in_app_notifications(
        limit: int = Query(default=25, ge=1, le=200),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        items = rt.notification_service.list_notifications()[:limit]
        high_prio = [n for n in items if "HIGH PRIORITY" in str(n.get("subject", "")) or "ALERT" in str(n.get("subject", ""))]
        return {"count": len(items), "high_priority_count": len(high_prio), "items": items}

    @app.get("/api/reports/digest")
    def get_digest_report(
        period: str = Query(default="daily"),
        _user: dict[str, object] = Depends(require_viewer),
        rt: AppRuntime = Depends(get_runtime),
    ) -> dict[str, Any]:
        return rt.notification_service.generate_digest_report(period=period)

    return app


app = create_app()
