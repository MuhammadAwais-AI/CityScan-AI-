"""Camera management service backed by SQLite and CameraStream."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import (
    CameraHealth,
    CameraSpec,
    CameraStream,
    CaptureFactory,
    ConnectionStatus,
    FramePacket,
    SourceType,
    infer_source_type,
    normalize_source_type,
)
from app.cv_engine.ingestion import IngestionBackend, PopenFactory
from app.database.models import Camera
from app.database.session import session_scope
from app.security import validate_camera_id

logger = logging.getLogger("cityscan.services.camera_manager")

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env_placeholders(value: str) -> str:
    """Expand ${VAR_NAME} placeholders using process environment variables."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        return os.environ.get(var_name, "")

    return _ENV_VAR_PATTERN.sub(_replace, value)


class CameraManager:
    """Coordinates multiple cameras, persists state in SQLite, and isolates failures."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings | None = None,
        capture_factory: CaptureFactory | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        popen_factory: PopenFactory | None = None,
        redis_broker=None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings or get_settings()
        self._capture_factory = capture_factory
        self._popen_factory = popen_factory
        self._redis_broker = redis_broker
        self._sleep_fn = sleep_fn
        self._lock = threading.RLock()
        self._streams: dict[str, CameraStream] = {}
        self._last_health_flush_mono: dict[str, float] = {}
        self._last_persisted_status: dict[str, str] = {}
        self._annotated_previews: dict[str, bytes] = {}

    def _build_stream(self, spec: CameraSpec) -> CameraStream:
        return CameraStream(
            spec=spec,
            capture_factory=self._capture_factory,
            sleep_fn=self._sleep_fn,
            popen_factory=self._popen_factory,
        )

    def _build_spec(
        self,
        *,
        camera_id: str,
        name: str,
        source: str,
        location: str,
        source_type: SourceType,
        camera_group: str,
        latitude: float | None,
        longitude: float | None,
        is_active: bool,
        frame_width: int,
        frame_height: int,
        target_fps: float,
        sampling_interval_seconds: float,
        ingestion_backend: str,
    ) -> CameraSpec:
        return CameraSpec(
            id=camera_id,
            name=name,
            source=source,
            location=location,
            source_type=source_type,
            camera_group=camera_group,
            latitude=latitude,
            longitude=longitude,
            is_active=is_active,
            reconnect_delay_seconds=self._settings.camera_reconnect_delay_seconds,
            max_reconnect_attempts=self._settings.camera_max_reconnect_attempts,
            frame_width=frame_width,
            frame_height=frame_height,
            target_fps=target_fps,
            sampling_interval_seconds=sampling_interval_seconds,
            ingestion_backend=ingestion_backend,
            rtsp_transport=self._settings.rtsp_transport,
            read_timeout_seconds=self._settings.camera_read_timeout_seconds,
            ffmpeg_path=self._settings.ffmpeg_path,
            gst_launch_path=self._settings.gst_launch_path,
            mediamtx_rtsp_base=self._settings.mediamtx_rtsp_base,
            fallback_to_opencv=self._settings.ingestion_fallback_to_opencv,
        )

    def register_camera(
        self,
        camera_id: str,
        name: str,
        source: str,
        location: str,
        source_type: SourceType | str | None = None,
        camera_group: str = "default",
        latitude: float | None = None,
        longitude: float | None = None,
        is_active: bool = True,
        frame_width: int | None = None,
        frame_height: int | None = None,
        target_fps: float = 1.0,
        sampling_interval_seconds: float | None = None,
        ingestion_backend: str | None = None,
    ) -> dict[str, Any]:
        """Create or update a camera definition in SQLite and register its stream."""
        camera_id = validate_camera_id(camera_id)
        resolved_type = normalize_source_type(source_type, source)
        is_simulated = resolved_type == SourceType.SIMULATED
        resolved_w = frame_width if frame_width is not None else self._settings.camera_frame_width
        resolved_h = frame_height if frame_height is not None else self._settings.camera_frame_height
        resolved_interval = (
            float(sampling_interval_seconds)
            if sampling_interval_seconds is not None
            else self._settings.camera_sampling_interval_seconds
        )
        resolved_group = (camera_group or "default").strip() or "default"
        raw_backend = (
            ingestion_backend
            if ingestion_backend is not None
            else self._settings.default_ingestion_backend
        )
        resolved_backend = (
            raw_backend.value
            if isinstance(raw_backend, IngestionBackend)
            else IngestionBackend(str(raw_backend).strip().lower()).value
        )

        with session_scope(self._session_factory) as session:
            camera = session.get(Camera, camera_id)
            if camera is None:
                camera = Camera(
                    id=camera_id,
                    name=name,
                    rtsp_url=source,
                    source_type=resolved_type.value,
                    is_simulated=is_simulated,
                    location=location,
                    camera_group=resolved_group,
                    latitude=latitude,
                    longitude=longitude,
                    target_fps=float(target_fps),
                    sampling_interval_seconds=resolved_interval,
                    frame_width=resolved_w,
                    frame_height=resolved_h,
                    ingestion_backend=resolved_backend,
                    is_active=is_active,
                    connection_status=ConnectionStatus.DISCONNECTED.value,
                )
                session.add(camera)
            else:
                camera.name = name
                camera.rtsp_url = source
                camera.source_type = resolved_type.value
                camera.is_simulated = is_simulated
                camera.location = location
                camera.camera_group = resolved_group
                camera.latitude = latitude
                camera.longitude = longitude
                camera.target_fps = float(target_fps)
                camera.sampling_interval_seconds = resolved_interval
                camera.frame_width = resolved_w
                camera.frame_height = resolved_h
                camera.ingestion_backend = resolved_backend
                camera.is_active = is_active
            session.flush()
            safe_data = camera.to_safe_dict()

        spec = self._build_spec(
            camera_id=camera_id,
            name=name,
            source=source,
            location=location,
            source_type=resolved_type,
            camera_group=resolved_group,
            latitude=latitude,
            longitude=longitude,
            is_active=is_active,
            frame_width=resolved_w,
            frame_height=resolved_h,
            target_fps=float(target_fps),
            sampling_interval_seconds=resolved_interval,
            ingestion_backend=resolved_backend,
        )

        with self._lock:
            existing = self._streams.pop(camera_id, None)
            if existing is not None:
                existing.disconnect()
            if is_active:
                self._streams[camera_id] = self._build_stream(spec)

        return safe_data

    def update_camera(
        self,
        camera_id: str,
        *,
        name: str | None = None,
        source: str | None = None,
        location: str | None = None,
        source_type: SourceType | str | None = None,
        camera_group: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        update_coordinates: bool = False,
        is_active: bool | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
        target_fps: float | None = None,
        sampling_interval_seconds: float | None = None,
        ingestion_backend: str | None = None,
    ) -> dict[str, Any] | None:
        """Update an existing camera while preserving its raw RTSP URL if source is omitted."""
        camera_id = validate_camera_id(camera_id)
        with session_scope(self._session_factory) as session:
            camera = session.get(Camera, camera_id)
            if camera is None:
                return None

            raw_source = source.strip() if source is not None and source.strip() else camera.rtsp_url
            resolved_type = (
                normalize_source_type(source_type, raw_source)
                if source_type is not None
                else (
                    infer_source_type(raw_source)
                    if source is not None and source.strip()
                    else SourceType(camera.source_type)
                )
            )
            if ingestion_backend is not None:
                resolved_backend = (
                    ingestion_backend.value
                    if isinstance(ingestion_backend, IngestionBackend)
                    else IngestionBackend(str(ingestion_backend).strip().lower()).value
                )
                camera.ingestion_backend = resolved_backend

            if name is not None and name.strip():
                camera.name = name.strip()
            camera.rtsp_url = raw_source
            camera.source_type = resolved_type.value
            camera.is_simulated = resolved_type == SourceType.SIMULATED
            if location is not None and location.strip():
                camera.location = location.strip()
            if camera_group is not None:
                camera.camera_group = camera_group.strip() or "default"
            if update_coordinates:
                camera.latitude = latitude
                camera.longitude = longitude
            elif latitude is not None or longitude is not None:
                if latitude is not None:
                    camera.latitude = latitude
                if longitude is not None:
                    camera.longitude = longitude
            if is_active is not None:
                camera.is_active = bool(is_active)
            if frame_width is not None:
                camera.frame_width = int(frame_width)
            if frame_height is not None:
                camera.frame_height = int(frame_height)
            if target_fps is not None:
                camera.target_fps = float(target_fps)
            if sampling_interval_seconds is not None:
                camera.sampling_interval_seconds = float(sampling_interval_seconds)

            session.flush()
            safe_data = camera.to_safe_dict()
            spec = self._build_spec(
                camera_id=camera.id,
                name=camera.name,
                source=camera.rtsp_url,
                location=camera.location,
                source_type=SourceType(camera.source_type),
                camera_group=camera.camera_group,
                latitude=camera.latitude,
                longitude=camera.longitude,
                is_active=camera.is_active,
                frame_width=camera.frame_width,
                frame_height=camera.frame_height,
                target_fps=camera.target_fps,
                sampling_interval_seconds=camera.sampling_interval_seconds,
                ingestion_backend=camera.ingestion_backend,
            )

        with self._lock:
            existing = self._streams.pop(camera_id, None)
            if existing is not None:
                existing.disconnect()
            if spec.is_active:
                self._streams[camera_id] = self._build_stream(spec)
        return safe_data

    def bulk_register_cameras(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Register or update many cameras cleanly for large multi-camera deployments."""
        registered: list[dict[str, Any]] = []
        for item in items:
            registered.append(
                self.register_camera(
                    camera_id=str(item["id"]),
                    name=str(item["name"]),
                    source=str(item.get("rtsp_url") or item.get("source")),
                    location=str(item["location"]),
                    source_type=item.get("source_type"),
                    camera_group=str(item.get("camera_group") or "default"),
                    latitude=item.get("latitude"),
                    longitude=item.get("longitude"),
                    is_active=bool(item.get("is_active", True)),
                    frame_width=item.get("frame_width"),
                    frame_height=item.get("frame_height"),
                    target_fps=float(item.get("target_fps", 1.0)),
                    sampling_interval_seconds=item.get("sampling_interval_seconds"),
                    ingestion_backend=item.get("ingestion_backend"),
                )
            )
        return registered

    def remove_camera(self, camera_id: str) -> bool:
        """Disconnect and remove a camera from memory and SQLite."""
        with self._lock:
            self._annotated_previews.pop(camera_id, None)
            stream = self._streams.pop(camera_id, None)
            if stream is not None:
                stream.disconnect()

        with session_scope(self._session_factory) as session:
            camera = session.get(Camera, camera_id)
            if camera is None:
                return False
            session.delete(camera)
            return True

    def sync_streams_from_db(self) -> int:
        """Initialize in-memory CameraStream objects for all active DB cameras."""
        with session_scope(self._session_factory) as session:
            cameras = session.scalars(select(Camera).where(Camera.is_active.is_(True))).all()
            specs = [
                self._build_spec(
                    camera_id=cam.id,
                    name=cam.name,
                    source=cam.rtsp_url,
                    location=cam.location,
                    source_type=SourceType(cam.source_type),
                    camera_group=cam.camera_group,
                    latitude=cam.latitude,
                    longitude=cam.longitude,
                    is_active=cam.is_active,
                    frame_width=cam.frame_width,
                    frame_height=cam.frame_height,
                    target_fps=cam.target_fps,
                    sampling_interval_seconds=cam.sampling_interval_seconds,
                    ingestion_backend=cam.ingestion_backend,
                )
                for cam in cameras
            ]

        active_ids = {s.id for s in specs}
        with self._lock:
            # Remove streams deactivated/deleted in DB
            for stale_id in list(self._streams.keys()):
                if stale_id not in active_ids:
                    stale = self._streams.pop(stale_id)
                    stale.disconnect()
            for spec in specs:
                if spec.id not in self._streams:
                    self._streams[spec.id] = self._build_stream(spec)
        return len(specs)

    def get_active_specs(self) -> list[CameraSpec]:
        """Return cached CameraSpec definitions for all currently active streams."""
        with self._lock:
            return [stream.spec for stream in self._streams.values()]

    def load_from_json_config(self, config_path: str | Path | None = None) -> int:
        """Load camera definitions from a JSON file, expanding ${ENV_VAR} secrets."""
        path = Path(config_path or self._settings.cameras_config_path)
        if not path.is_file():
            return 0

        raw_items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list):
            raise ValueError(f"Camera configuration file {path} must contain a JSON array.")

        loaded = 0
        for item in raw_items:
            raw_source = str(item.get("rtsp_url") or item.get("source") or "")
            expanded_source = _expand_env_placeholders(raw_source)
            if not expanded_source:
                logger.warning("Skipping camera %s because resolved source is empty.", item.get("id"))
                continue

            self.register_camera(
                camera_id=str(item["id"]),
                name=str(item["name"]),
                source=expanded_source,
                location=str(item["location"]),
                source_type=item.get("source_type"),
                camera_group=str(item.get("camera_group") or "default"),
                latitude=item.get("latitude"),
                longitude=item.get("longitude"),
                is_active=bool(item.get("is_active", True)),
                frame_width=item.get("frame_width"),
                frame_height=item.get("frame_height"),
                target_fps=float(item.get("target_fps", 1.0)),
                sampling_interval_seconds=item.get("sampling_interval_seconds"),
                ingestion_backend=item.get("ingestion_backend"),
            )
            loaded += 1
        return loaded

    def load_from_env(self) -> bool:
        """Register a single camera from CAMERA_SOURCE (+ CAMERA_ID / CAMERA_SOURCE_TYPE) if set."""
        source = self._settings.camera_source.strip()
        if not source:
            return False
        cam_id = (self._settings.camera_id or "cam-default").strip() or "cam-default"
        raw_type = (self._settings.camera_source_type or "").strip() or None
        resolved_type = normalize_source_type(raw_type, source)
        self.register_camera(
            camera_id=cam_id,
            name="Virtual CCTV Demo Camera" if resolved_type == SourceType.SIMULATED else "Default Configured Camera",
            source=source,
            source_type=resolved_type,
            location="Configured via Environment",
        )
        return True

    def get_camera(self, camera_id: str) -> dict[str, Any] | None:
        """Return safe camera metadata from SQLite."""
        with session_scope(self._session_factory) as session:
            camera = session.get(Camera, camera_id)
            return camera.to_safe_dict() if camera is not None else None

    def list_cameras(
        self,
        active_only: bool = False,
        group: str | None = None,
    ) -> list[dict[str, Any]]:
        """List registered cameras from SQLite without exposing credentials."""
        with session_scope(self._session_factory) as session:
            stmt = select(Camera).order_by(Camera.id)
            if active_only:
                stmt = stmt.where(Camera.is_active.is_(True))
            if group is not None:
                stmt = stmt.where(Camera.camera_group == group)
            return [cam.to_safe_dict() for cam in session.scalars(stmt).all()]

    def connect_camera(self, camera_id: str) -> bool:
        """Connect a single camera and persist its connection state."""
        stream = self._get_or_load_stream(camera_id)
        if stream is None:
            return False
        connected = stream.connect()
        self._persist_stream_health(stream.get_health())
        return connected

    def connect_all(self) -> dict[str, bool]:
        """Connect all active cameras, isolating failures per camera."""
        self.sync_streams_from_db()
        with self._lock:
            camera_ids = list(self._streams.keys())
        return {cam_id: self.connect_camera(cam_id) for cam_id in camera_ids}

    def disconnect_camera(self, camera_id: str) -> None:
        """Disconnect a single camera and persist its updated status."""
        with self._lock:
            stream = self._streams.get(camera_id)
        if stream is not None:
            stream.disconnect()
            self._persist_stream_health(stream.get_health())

    def disconnect_all(self) -> None:
        """Gracefully disconnect all active camera streams."""
        with self._lock:
            streams = list(self._streams.values())
        for stream in streams:
            stream.disconnect()
            self._persist_stream_health(stream.get_health())

    def read_frame(self, camera_id: str, auto_reconnect: bool = True) -> FramePacket | None:
        """Capture one frame from a camera and update its DB health metadata."""
        stream = self._get_or_load_stream(camera_id)
        if stream is None:
            return None
        packet = stream.read_frame(auto_reconnect=auto_reconnect)
        self._persist_stream_health(stream.get_health())
        return packet

    def get_health(self, camera_id: str) -> CameraHealth | None:
        """Return live stream health for a registered active camera."""
        stream = self._get_or_load_stream(camera_id)
        return stream.get_health() if stream is not None else None

    def get_all_health(self) -> list[CameraHealth]:
        """Return live stream health snapshots for all active streams."""
        with self._lock:
            streams = list(self._streams.values())
        return [stream.get_health() for stream in streams]

    def update_annotated_preview(self, camera_id: str, jpeg_bytes: bytes) -> None:
        """Cache the latest AI-annotated JPEG preview for live/simulated CCTV monitoring."""
        if not jpeg_bytes:
            return
        with self._lock:
            self._annotated_previews[camera_id] = jpeg_bytes

    def get_preview_jpeg(self, camera_id: str) -> bytes | None:
        """Return latest AI-annotated JPEG if available, else the raw latest camera frame."""
        with self._lock:
            annotated = self._annotated_previews.get(camera_id)
        if annotated is not None:
            return annotated
        stream = self._get_or_load_stream(camera_id)
        if stream is None:
            return None
        return stream.get_latest_jpeg()

    def record_dropped_frame(self, camera_id: str) -> None:
        """Increment dropped-frame metric for a camera whose frame was evicted under load."""
        with self._lock:
            stream = self._streams.get(camera_id)
        if stream is not None:
            stream.record_dropped_frame()

    def _get_or_load_stream(self, camera_id: str) -> CameraStream | None:
        with self._lock:
            stream = self._streams.get(camera_id)
            if stream is not None:
                return stream

        self.sync_streams_from_db()
        with self._lock:
            return self._streams.get(camera_id)

    def _persist_stream_health(self, health: CameraHealth, force: bool = False) -> None:
        now_mono = time.monotonic()
        flush_interval = self._settings.camera_health_flush_interval_seconds
        with self._lock:
            prev_status = self._last_persisted_status.get(health.camera_id)
            last_flush = self._last_health_flush_mono.get(health.camera_id, 0.0)
            status_changed = prev_status != health.connection_status
            if not force and not status_changed and (now_mono - last_flush) < flush_interval:
                return
            self._last_persisted_status[health.camera_id] = health.connection_status
            self._last_health_flush_mono[health.camera_id] = now_mono

        with session_scope(self._session_factory) as session:
            camera = session.get(Camera, health.camera_id)
            if camera is None:
                return
            camera.connection_status = health.connection_status
            camera.last_seen = health.last_seen
            camera.last_error = health.last_error
            camera.consecutive_failures = health.consecutive_failures
            if status_changed:
                import uuid
                from app.database.models import CameraHealthLog, utc_now

                session.add(
                    CameraHealthLog(
                        id=f"chl-{uuid.uuid4().hex[:12]}",
                        camera_id=health.camera_id,
                        connection_status=health.connection_status,
                        consecutive_failures=health.consecutive_failures,
                        dropped_frames=health.dropped_frames,
                        active_backend=health.active_backend,
                        last_error=health.last_error,
                        recorded_at=utc_now(),
                    )
                )

        if self._redis_broker is not None:
            try:
                self._redis_broker.set_cache(
                    f"camera:status:{health.camera_id}",
                    {
                        "camera_id": health.camera_id,
                        "connection_status": health.connection_status,
                        "last_seen": health.last_seen.isoformat() if health.last_seen else None,
                        "consecutive_failures": health.consecutive_failures,
                        "active_backend": health.active_backend,
                    },
                )
            except Exception:
                pass
