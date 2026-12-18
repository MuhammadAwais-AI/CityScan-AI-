"""Live RTSP, webcam, and simulated video camera stream handling via OpenCV."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.cv_engine.ingestion import (
    BaseIngestionBackend,
    IngestionRequest,
    PopenFactory,
    create_ingestion_backend,
)
from app.security import mask_rtsp_url, redact_credentials

logger = logging.getLogger("cityscan.cv_engine.camera_stream")


class SourceType(str, Enum):
    """Supported camera input types."""

    RTSP = "rtsp"
    WEBCAM = "webcam"
    SIMULATED = "simulated"


def normalize_source_type(value: SourceType | str | None, source: str = "") -> SourceType:
    """Normalize source type values (including 'video' virtual-CCTV alias) safely."""
    if isinstance(value, SourceType):
        return value
    cleaned = (str(value).strip().lower() if value is not None else "")
    if not cleaned:
        return infer_source_type(source)
    if cleaned in ("video", "file", "mp4", "avi", "virtual", "simulated"):
        return SourceType.SIMULATED
    return SourceType(cleaned)


class ConnectionStatus(str, Enum):
    """Operational connection states for a camera stream."""

    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    RECONNECTING = "reconnecting"
    OFFLINE = "offline"
    ERROR = "error"


def infer_source_type(source: str) -> SourceType:
    """Infer camera source type from a stream URL, webcam index, or file path."""
    cleaned = source.strip()
    if cleaned.isdigit():
        return SourceType.WEBCAM
    if cleaned.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return SourceType.RTSP
    return SourceType.SIMULATED


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class CameraSpec:
    """Immutable-style configuration describing a single camera source."""

    id: str
    name: str
    source: str
    location: str
    source_type: SourceType = SourceType.RTSP
    camera_group: str = "default"
    latitude: float | None = None
    longitude: float | None = None
    is_active: bool = True
    reconnect_delay_seconds: float = 2.0
    max_reconnect_attempts: int = 3
    frame_width: int | None = 640
    frame_height: int | None = 480
    target_fps: float = 1.0
    sampling_interval_seconds: float = 5.0
    ingestion_backend: str = "opencv"
    rtsp_transport: str = "tcp"
    read_timeout_seconds: float = 10.0
    ffmpeg_path: str = "ffmpeg"
    gst_launch_path: str = "gst-launch-1.0"
    mediamtx_rtsp_base: str = ""
    fallback_to_opencv: bool = True

    @property
    def is_simulated(self) -> bool:
        return self.source_type == SourceType.SIMULATED

    @property
    def masked_source(self) -> str:
        return mask_rtsp_url(self.source)


@dataclass(slots=True)
class FramePacket:
    """A single captured frame with provenance metadata."""

    camera_id: str
    frame: np.ndarray
    captured_at: datetime
    source_type: SourceType
    is_simulated: bool
    width: int
    height: int
    frame_index: int


@dataclass(slots=True)
class CameraHealth:
    """Snapshot of a camera stream's current health and metrics."""

    camera_id: str
    name: str
    source_type: str
    is_simulated: bool
    masked_source: str
    location: str
    camera_group: str
    latitude: float | None
    longitude: float | None
    connection_status: str
    last_seen: datetime | None
    last_error: str | None
    consecutive_failures: int
    total_frames_read: int
    reconnect_count: int
    dropped_frames: int = 0
    ingestion_backend: str = "opencv"
    active_backend: str = "none"


CaptureFactory = Callable[[str | int, SourceType], Any]


def default_capture_factory(source: str | int, source_type: SourceType) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture appropriate for the given source type."""
    if source_type == SourceType.WEBCAM:
        return cv2.VideoCapture(int(source))
    if source_type == SourceType.RTSP:
        cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return cv2.VideoCapture(str(source))


class CameraStream:
    """Resilient multi-backend stream wrapper with automatic reconnection and credential safety."""

    def __init__(
        self,
        spec: CameraSpec,
        capture_factory: CaptureFactory | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        popen_factory: PopenFactory | None = None,
    ) -> None:
        self.spec = spec
        self._capture_factory = capture_factory
        self._popen_factory = popen_factory
        self._sleep = sleep_fn
        self._lock = threading.RLock()
        self._capture: BaseIngestionBackend | Any = None

        self.connection_status: ConnectionStatus = ConnectionStatus.DISCONNECTED
        self.last_seen: datetime | None = None
        self.last_error: str | None = None
        self.consecutive_failures: int = 0
        self.total_frames_read: int = 0
        self.reconnect_count: int = 0
        self.dropped_frames: int = 0
        self.active_backend: str = "none"
        self._frames_since_connect: int = 0
        self._latest_frame: np.ndarray | None = None

    def __enter__(self) -> CameraStream:
        self.connect()
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.disconnect()

    def connect(self) -> bool:
        """Open the underlying video stream via the configured ingestion backend."""
        with self._lock:
            self._release_capture_unlocked()

            try:
                target: str | int = self.spec.source
                if self.spec.source_type == SourceType.WEBCAM:
                    if not self.spec.source.strip().isdigit():
                        raise ValueError(f"Invalid webcam index for camera {self.spec.id!r}")
                    target = str(int(self.spec.source.strip()))
                elif self.spec.source_type == SourceType.SIMULATED:
                    video_path = Path(self.spec.source)
                    if not video_path.is_file():
                        raise FileNotFoundError(
                            f"Simulated video source not found: {self.spec.source}"
                        )

                request = IngestionRequest(
                    camera_id=self.spec.id,
                    source=str(target),
                    source_type=self.spec.source_type.value,
                    frame_width=int(self.spec.frame_width or 640),
                    frame_height=int(self.spec.frame_height or 480),
                    target_fps=float(self.spec.target_fps or 1.0),
                    rtsp_transport=self.spec.rtsp_transport,
                    read_timeout_seconds=self.spec.read_timeout_seconds,
                    ffmpeg_path=self.spec.ffmpeg_path,
                    gst_launch_path=self.spec.gst_launch_path,
                    mediamtx_rtsp_base=self.spec.mediamtx_rtsp_base,
                    fallback_to_opencv=self.spec.fallback_to_opencv,
                )

                adapted_capture = None
                if self._capture_factory is not None:
                    raw_factory = self._capture_factory

                    def adapted_capture(src: str | int, src_type_str: str) -> Any:
                        return raw_factory(src, SourceType(src_type_str))

                backend = create_ingestion_backend(
                    self.spec.ingestion_backend,
                    request,
                    capture_factory=adapted_capture,
                    popen_factory=self._popen_factory,
                )
                if not backend.open():
                    backend.close()
                    raise ConnectionError(
                        f"Unable to open {self.spec.source_type.value} stream "
                        f"for camera {self.spec.id!r} ({self.spec.masked_source})"
                    )

                self._capture = backend
                self.active_backend = backend.backend_name
                self._frames_since_connect = 0
                self.connection_status = ConnectionStatus.CONNECTED
                self.last_seen = _utc_now()
                self.last_error = None
                self.consecutive_failures = 0

                mode_label = "SIMULATED" if self.spec.is_simulated else self.spec.source_type.value.upper()
                logger.info(
                    "Camera %s (%s) connected [%s | backend=%s] -> %s",
                    self.spec.id,
                    self.spec.name,
                    mode_label,
                    self.active_backend,
                    self.spec.masked_source,
                )
                return True
            except Exception as exc:
                self._capture = None
                self.active_backend = "none"
                self.consecutive_failures += 1
                self.last_error = redact_credentials(str(exc))
                self.connection_status = ConnectionStatus.ERROR
                logger.error(
                    "Camera %s (%s) connection failed [%s]: %s",
                    self.spec.id,
                    self.spec.name,
                    self.spec.masked_source,
                    self.last_error,
                )
                return False

    def disconnect(self) -> None:
        """Close the underlying stream and mark the camera disconnected."""
        with self._lock:
            self._release_capture_unlocked()
            self.connection_status = ConnectionStatus.DISCONNECTED
            logger.info("Camera %s (%s) disconnected.", self.spec.id, self.spec.name)

    def reconnect(self) -> bool:
        """Attempt to reconnect up to the configured maximum attempts."""
        with self._lock:
            self.connection_status = ConnectionStatus.RECONNECTING
            attempts = max(0, self.spec.max_reconnect_attempts)
            if attempts == 0:
                self.connection_status = ConnectionStatus.OFFLINE
                return False

            for attempt in range(1, attempts + 1):
                logger.warning(
                    "Reconnecting camera %s (%s) attempt %d/%d (%s)...",
                    self.spec.id,
                    self.spec.name,
                    attempt,
                    attempts,
                    self.spec.masked_source,
                )
                self._release_capture_unlocked()
                if self.spec.reconnect_delay_seconds > 0:
                    self._sleep(self.spec.reconnect_delay_seconds)
                if self.connect():
                    self.reconnect_count += 1
                    return True

            self.connection_status = ConnectionStatus.OFFLINE
            logger.error(
                "Camera %s (%s) marked offline after %d failed reconnect attempt(s).",
                self.spec.id,
                self.spec.name,
                attempts,
            )
            return False

    def read_frame(self, auto_reconnect: bool = True) -> FramePacket | None:
        """Read the next frame, resizing to configured dimensions and handling disconnects."""
        with self._lock:
            if self._capture is None or not self._capture.isOpened():
                # Perform initial connect cleanly before treating startup as a reconnect
                if (
                    self.connection_status == ConnectionStatus.DISCONNECTED
                    and self.last_seen is None
                    and self.consecutive_failures == 0
                ):
                    if not self.connect() and (not auto_reconnect or not self.reconnect()):
                        return None
                elif not auto_reconnect or not self.reconnect():
                    return None

            ok, frame = self._safe_read_unlocked()

            # Loop prerecorded videos cleanly when reaching end-of-file
            if (not ok or frame is None) and self.spec.is_simulated and self._frames_since_connect > 0:
                if self._rewind_simulated_unlocked():
                    ok, frame = self._safe_read_unlocked()

            if not ok or frame is None:
                self.consecutive_failures += 1
                self.connection_status = ConnectionStatus.DISCONNECTED
                self.last_error = f"Frame read failed for camera {self.spec.id!r}"
                logger.warning(
                    "Camera %s (%s) disconnected or returned empty frame (%s).",
                    self.spec.id,
                    self.spec.name,
                    self.spec.masked_source,
                )
                if not auto_reconnect or not self.reconnect():
                    return None
                ok, frame = self._safe_read_unlocked()
                if not ok or frame is None:
                    self.consecutive_failures += 1
                    self.connection_status = ConnectionStatus.OFFLINE
                    self.last_error = f"Frame read failed immediately after reconnect for {self.spec.id!r}"
                    return None

            resized = self._resize_if_needed(frame)
            now = _utc_now()
            self.connection_status = ConnectionStatus.CONNECTED
            self.last_seen = now
            self.last_error = None
            self.consecutive_failures = 0
            self.total_frames_read += 1
            self._frames_since_connect += 1
            self._latest_frame = resized.copy()

            height, width = resized.shape[:2]
            return FramePacket(
                camera_id=self.spec.id,
                frame=resized,
                captured_at=now,
                source_type=self.spec.source_type,
                is_simulated=self.spec.is_simulated,
                width=int(width),
                height=int(height),
                frame_index=self.total_frames_read,
            )

    def get_latest_jpeg(self) -> bytes | None:
        """Encode the most recently sampled frame as JPEG (non-blocking if cached)."""
        with self._lock:
            frame = self._latest_frame
        if frame is None:
            pkt = self.read_frame(auto_reconnect=False)
            if pkt is None:
                return None
            frame = pkt.frame
        ok, buf = cv2.imencode(".jpg", frame)
        return bytes(buf.tobytes()) if ok else None

    def get_health(self) -> CameraHealth:
        """Return a thread-safe health snapshot for this camera."""
        with self._lock:
            return CameraHealth(
                camera_id=self.spec.id,
                name=self.spec.name,
                source_type=self.spec.source_type.value,
                is_simulated=self.spec.is_simulated,
                masked_source=self.spec.masked_source,
                location=self.spec.location,
                camera_group=self.spec.camera_group,
                latitude=self.spec.latitude,
                longitude=self.spec.longitude,
                connection_status=self.connection_status.value,
                last_seen=self.last_seen,
                last_error=self.last_error,
                consecutive_failures=self.consecutive_failures,
                total_frames_read=self.total_frames_read,
                reconnect_count=self.reconnect_count,
                dropped_frames=self.dropped_frames,
                ingestion_backend=self.spec.ingestion_backend,
                active_backend=self.active_backend,
            )

    def record_dropped_frame(self) -> None:
        """Increment dropped-frame counter when inference backpressure discards a frame."""
        with self._lock:
            self.dropped_frames += 1

    def _safe_read_unlocked(self) -> tuple[bool, np.ndarray | None]:
        if self._capture is None:
            return False, None
        try:
            ok, frame = self._capture.read()
            return bool(ok), frame
        except Exception as exc:
            self.last_error = redact_credentials(str(exc))
            return False, None

    def _rewind_simulated_unlocked(self) -> bool:
        if self._capture is None:
            return False
        try:
            if hasattr(self._capture, "rewind"):
                rewound = self._capture.rewind()
            else:
                rewound = self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if rewound:
                logger.debug("Simulated camera %s looped back to start of video.", self.spec.id)
                return True
        except Exception:
            pass
        return False

    def _resize_if_needed(self, frame: np.ndarray) -> np.ndarray:
        target_w = self.spec.frame_width
        target_h = self.spec.frame_height
        if target_w and target_h:
            h, w = frame.shape[:2]
            if w != target_w or h != target_h:
                return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return frame

    def _release_capture_unlocked(self) -> None:
        if self._capture is not None:
            try:
                if hasattr(self._capture, "close"):
                    self._capture.close()
                else:
                    self._capture.release()
            except Exception:
                pass
            self._capture = None
            self.active_backend = "none"


class VideoSourceAdapter:
    """Reusable adapter providing one uniform interface for MP4, AVI, webcam, and RTSP sources.

    Switching between recorded demonstration footage and a physical CCTV stream requires changing
    only configuration (`source_type` / `source`), without touching inference or incident services.
    Frames are sampled on demand without buffering entire videos in RAM.
    """

    SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

    def __init__(
        self,
        *,
        camera_id: str,
        source: str,
        source_type: SourceType | str | None = None,
        name: str | None = None,
        location: str = "Configured Sector",
        frame_width: int = 640,
        frame_height: int = 480,
        target_fps: float = 1.0,
        sampling_interval_seconds: float = 5.0,
        ingestion_backend: str = "opencv",
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        resolved_type = normalize_source_type(source_type, source)
        self.spec = CameraSpec(
            id=camera_id,
            name=name or camera_id,
            source=source,
            location=location,
            source_type=resolved_type,
            frame_width=frame_width,
            frame_height=frame_height,
            target_fps=target_fps,
            sampling_interval_seconds=sampling_interval_seconds,
            ingestion_backend=ingestion_backend,
        )
        self._stream = CameraStream(self.spec, capture_factory=capture_factory)

    @property
    def stream(self) -> CameraStream:
        return self._stream

    def open(self) -> bool:
        return self._stream.connect()

    def is_connected(self) -> bool:
        return self._stream.connection_status == ConnectionStatus.CONNECTED

    def read_frame(self, auto_reconnect: bool = True) -> FramePacket | None:
        return self._stream.read_frame(auto_reconnect=auto_reconnect)

    def close(self) -> None:
        self._stream.disconnect()

    def health(self) -> CameraHealth:
        return self._stream.get_health()
