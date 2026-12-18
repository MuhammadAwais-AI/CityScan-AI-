"""Modular video ingestion backends (FFmpeg, GStreamer, MediaMTX, and OpenCV fallback)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.security import mask_rtsp_url, redact_credentials

logger = logging.getLogger("cityscan.cv_engine.ingestion")


class IngestionBackend(str, Enum):
    """Supported video ingestion strategies."""

    AUTO = "auto"
    OPENCV = "opencv"
    FFMPEG = "ffmpeg"
    GSTREAMER = "gstreamer"
    MEDIAMTX = "mediamtx"


@dataclass(frozen=True, slots=True)
class IngestionRequest:
    """Normalized parameters passed to an ingestion backend."""

    camera_id: str
    source: str
    source_type: str  # "rtsp" | "webcam" | "simulated"
    frame_width: int = 640
    frame_height: int = 480
    target_fps: float = 1.0
    rtsp_transport: str = "tcp"
    read_timeout_seconds: float = 10.0
    ffmpeg_path: str = "ffmpeg"
    gst_launch_path: str = "gst-launch-1.0"
    mediamtx_rtsp_base: str = ""
    fallback_to_opencv: bool = True

    @property
    def masked_source(self) -> str:
        return mask_rtsp_url(self.source)


PopenFactory = Callable[..., Any]


def _default_popen(cmd: list[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def has_ffmpeg_binary(ffmpeg_path: str = "ffmpeg") -> bool:
    """Check whether an FFmpeg executable is reachable."""
    if not ffmpeg_path:
        return False
    p = Path(ffmpeg_path)
    if p.is_file():
        return True
    return shutil.which(ffmpeg_path) is not None


def has_gstreamer_support(gst_launch_path: str = "gst-launch-1.0") -> bool:
    """Check whether GStreamer CLI or OpenCV GStreamer backend is available."""
    if gst_launch_path and (Path(gst_launch_path).is_file() or shutil.which(gst_launch_path) is not None):
        return True
    try:
        build_info = cv2.getBuildInformation()
        return "GStreamer:                   YES" in build_info
    except Exception:
        return False


def get_ingestion_capabilities(
    ffmpeg_path: str = "ffmpeg",
    gst_launch_path: str = "gst-launch-1.0",
    mediamtx_rtsp_base: str = "",
) -> dict[str, Any]:
    """Inspect real host availability of modular video ingestion backends."""
    return {
        "opencv": True,
        "ffmpeg": has_ffmpeg_binary(ffmpeg_path),
        "gstreamer": has_gstreamer_support(gst_launch_path),
        "mediamtx_configured": bool((mediamtx_rtsp_base or "").strip()),
    }


def resolve_mediamtx_url(camera_id: str, source: str, mediamtx_rtsp_base: str) -> str:
    """Map a camera ID or RTSP source to a MediaMTX RTSP relay endpoint."""
    base = (mediamtx_rtsp_base or "").strip().rstrip("/")
    if not base:
        return source
    if source.strip().lower().startswith(base.lower()):
        return source
    return f"{base}/{camera_id}"


def build_ffmpeg_command(request: IngestionRequest) -> list[str]:
    """Build an FFmpeg command that samples at target_fps and scales before Python memory."""
    width = max(160, int(request.frame_width))
    height = max(120, int(request.frame_height))
    fps = max(0.1, float(request.target_fps))

    cmd = [request.ffmpeg_path, "-hide_banner", "-loglevel", "error"]
    if request.source_type == "rtsp":
        transport = (request.rtsp_transport or "tcp").lower()
        cmd.extend(["-rtsp_transport", transport])
        timeout_us = max(1_000_000, int(request.read_timeout_seconds * 1_000_000))
        cmd.extend(["-rw_timeout", str(timeout_us)])
    elif request.source_type == "simulated":
        cmd.extend(["-stream_loop", "-1"])

    cmd.extend(
        [
            "-i",
            str(request.source),
            "-an",
            "-sn",
            "-vf",
            f"fps={fps:g},scale={width}:{height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
    )
    return cmd


def build_gstreamer_pipeline(request: IngestionRequest) -> str:
    """Build an OpenCV-compatible GStreamer pipeline with bounded queue and scaling."""
    width = max(160, int(request.frame_width))
    height = max(120, int(request.frame_height))
    fps_num = max(1, int(round(max(0.1, float(request.target_fps)))))
    latency_ms = max(50, int(min(2000, request.read_timeout_seconds * 100)))

    if request.source_type == "rtsp":
        src = f'rtspsrc location="{request.source}" latency={latency_ms} protocols=tcp'
    elif request.source_type == "webcam":
        src = f"v4l2src device=/dev/video{int(request.source)}"
    else:
        src = f'filesrc location="{request.source}"'

    return (
        f"{src} ! decodebin ! videorate ! videoscale ! videoconvert ! "
        f"video/x-raw,format=BGR,width={width},height={height},framerate={fps_num}/1 ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


def build_gst_launch_command(request: IngestionRequest) -> list[str]:
    """Build a gst-launch-1.0 stdout rawvideo command for subprocess ingestion."""
    width = max(160, int(request.frame_width))
    height = max(120, int(request.frame_height))
    fps_num = max(1, int(round(max(0.1, float(request.target_fps)))))
    latency_ms = max(50, int(min(2000, request.read_timeout_seconds * 100)))

    if request.source_type == "rtsp":
        src_args = [
            "rtspsrc",
            f"location={request.source}",
            f"latency={latency_ms}",
            "protocols=tcp",
        ]
    elif request.source_type == "webcam":
        src_args = ["autovideosrc"]
    else:
        src_args = ["filesrc", f"location={request.source}"]

    return [
        request.gst_launch_path,
        "-q",
        *src_args,
        "!",
        "decodebin",
        "!",
        "videorate",
        "!",
        "videoscale",
        "!",
        "videoconvert",
        "!",
        f"video/x-raw,format=BGR,width={width},height={height},framerate={fps_num}/1",
        "!",
        "fdsink",
        "fd=1",
    ]


class BaseIngestionBackend(ABC):
    """Unified interface for video stream ingestion backends."""

    backend_name: str = "base"

    @abstractmethod
    def open(self) -> bool:
        """Open the underlying stream or subprocess."""

    @abstractmethod
    def is_opened(self) -> bool:
        """Return True when the backend is actively open and readable."""

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next BGR frame."""

    def rewind(self) -> bool:
        """Rewind a prerecorded simulated stream to frame 0 if supported."""
        return False

    @abstractmethod
    def close(self) -> None:
        """Release all stream resources and terminate child processes cleanly."""

    # OpenCV VideoCapture-compatible aliases for seamless CameraStream integration
    def isOpened(self) -> bool:
        return self.is_opened()

    def set(self, prop_id: int, value: float) -> bool:
        if prop_id == cv2.CAP_PROP_POS_FRAMES and value == 0:
            return self.rewind()
        return False

    def release(self) -> None:
        self.close()


class OpenCVBackend(BaseIngestionBackend):
    """OpenCV VideoCapture ingestion backend (RTSP via CAP_FFMPEG, webcam, or simulated file)."""

    backend_name = "opencv"

    def __init__(
        self,
        request: IngestionRequest,
        capture_factory: Callable[[str | int, str], Any] | None = None,
    ) -> None:
        self.request = request
        self._capture_factory = capture_factory
        self._cap: Any = None

    def open(self) -> bool:
        self.close()
        target: str | int = self.request.source
        if self.request.source_type == "webcam":
            target = int(self.request.source.strip())

        if self._capture_factory is not None:
            cap = self._capture_factory(target, self.request.source_type)
        elif self.request.source_type == "webcam":
            cap = cv2.VideoCapture(int(target))
        elif self.request.source_type == "rtsp":
            cap = cv2.VideoCapture(str(target), cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(str(target))

        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self._cap = None
            return False

        self._cap = cap
        return True

    def is_opened(self) -> bool:
        return self._cap is not None and bool(self._cap.isOpened())

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.is_opened():
            return False, None
        ok, frame = self._cap.read()
        return bool(ok), frame

    def rewind(self) -> bool:
        if self._cap is None:
            return False
        try:
            return bool(self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0))
        except Exception:
            return False

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class _SubprocessRawVideoBackend(BaseIngestionBackend):
    """Shared raw BGR24 stdout reader for FFmpeg and gst-launch-1.0 subprocesses."""

    def __init__(
        self,
        request: IngestionRequest,
        cmd_builder: Callable[[IngestionRequest], list[str]],
        popen_factory: PopenFactory | None = None,
    ) -> None:
        self.request = request
        self._cmd_builder = cmd_builder
        self._popen_factory = popen_factory or _default_popen
        self._proc: Any = None
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._frame_bytes = (
            max(160, int(request.frame_width)) * max(120, int(request.frame_height)) * 3
        )

    def open(self) -> bool:
        with self._lock:
            self.close()
            cmd = self._cmd_builder(self.request)
            try:
                proc = self._popen_factory(cmd)
            except FileNotFoundError as exc:
                logger.error(
                    "%s binary not found for camera %s: %s",
                    self.backend_name,
                    self.request.camera_id,
                    exc,
                )
                return False
            except Exception as exc:
                logger.error(
                    "Failed starting %s for camera %s (%s): %s",
                    self.backend_name,
                    self.request.camera_id,
                    self.request.masked_source,
                    redact_credentials(str(exc)),
                )
                return False

            if proc is None or proc.poll() is not None or getattr(proc, "stdout", None) is None:
                self._terminate_proc(proc)
                return False
            self._proc = proc
            self._start_stderr_drain(proc)
            return True

    def _start_stderr_drain(self, proc: Any) -> None:
        stderr = getattr(proc, "stderr", None)
        if stderr is None or not hasattr(stderr, "readline"):
            return

        def _drain() -> None:
            try:
                while True:
                    line = stderr.readline()
                    if not line:
                        break
                    if isinstance(line, bytes):
                        text = line.decode("utf-8", errors="replace").strip()
                    else:
                        text = str(line).strip()
                    if text:
                        logger.warning(
                            "[%s:%s] %s",
                            self.backend_name,
                            self.request.camera_id,
                            redact_credentials(text),
                        )
            except Exception:
                pass

        self._stderr_thread = threading.Thread(
            target=_drain,
            name=f"cityscan-{self.backend_name}-{self.request.camera_id}-err",
            daemon=True,
        )
        self._stderr_thread.start()

    def is_opened(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if not self.is_opened():
                return False, None
            stdout = self._proc.stdout
            if stdout is None:
                return False, None

            buf = self._read_exact(stdout, self._frame_bytes)
            if len(buf) != self._frame_bytes:
                self.close()
                return False, None

            h = max(120, int(self.request.frame_height))
            w = max(160, int(self.request.frame_width))
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
            return True, frame

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                self._terminate_proc(self._proc)
                self._proc = None
            thread = self._stderr_thread
            self._stderr_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)

    @staticmethod
    def _read_exact(stream: Any, size: int) -> bytes:
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0:
            chunk = stream.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    @staticmethod
    def _terminate_proc(proc: Any) -> None:
        if proc is None:
            return
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        try:
            if proc.stderr is not None:
                proc.stderr.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass


class FFmpegSubprocessBackend(_SubprocessRawVideoBackend):
    """FFmpeg subprocess pipe backend performing FPS & resolution downscaling in C."""

    backend_name = "ffmpeg"

    def __init__(
        self,
        request: IngestionRequest,
        popen_factory: PopenFactory | None = None,
    ) -> None:
        super().__init__(
            request=request,
            cmd_builder=build_ffmpeg_command,
            popen_factory=popen_factory,
        )


class GStreamerBackend(BaseIngestionBackend):
    """GStreamer ingestion backend via gst-launch-1.0 stdout pipe or OpenCV CAP_GSTREAMER."""

    backend_name = "gstreamer"

    def __init__(
        self,
        request: IngestionRequest,
        popen_factory: PopenFactory | None = None,
        capture_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        self.request = request
        self._popen_factory = popen_factory
        self._capture_factory = capture_factory
        self._delegate: BaseIngestionBackend | None = None

    def open(self) -> bool:
        self.close()
        use_cli = self._popen_factory is not None or (
            self.request.gst_launch_path
            and (
                Path(self.request.gst_launch_path).is_file()
                or shutil.which(self.request.gst_launch_path) is not None
            )
        )
        if use_cli:
            sub = _SubprocessRawVideoBackend(
                request=self.request,
                cmd_builder=build_gst_launch_command,
                popen_factory=self._popen_factory,
            )
            sub.backend_name = "gstreamer"
            if sub.open():
                self._delegate = sub
                return True
            return False

        pipeline = build_gstreamer_pipeline(self.request)
        if self._capture_factory is not None:
            cap = self._capture_factory(pipeline, cv2.CAP_GSTREAMER)
        else:
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return False

        wrapper = OpenCVBackend(self.request, capture_factory=lambda _s, _t: cap)
        wrapper._cap = cap
        self._delegate = wrapper
        return True

    def is_opened(self) -> bool:
        return self._delegate is not None and self._delegate.is_opened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._delegate is None:
            return False, None
        return self._delegate.read()

    def close(self) -> None:
        if self._delegate is not None:
            self._delegate.close()
            self._delegate = None


class MediaMTXBackend(BaseIngestionBackend):
    """RTSP relay ingestion via MediaMTX proxy, decoded by FFmpeg or OpenCV."""

    backend_name = "mediamtx"

    def __init__(
        self,
        request: IngestionRequest,
        popen_factory: PopenFactory | None = None,
        capture_factory: Callable[[str | int, str], Any] | None = None,
    ) -> None:
        self.request = request
        relayed_url = resolve_mediamtx_url(
            camera_id=request.camera_id,
            source=request.source,
            mediamtx_rtsp_base=request.mediamtx_rtsp_base,
        )
        self._relayed_request = IngestionRequest(
            camera_id=request.camera_id,
            source=relayed_url,
            source_type="rtsp" if relayed_url.lower().startswith(("rtsp://", "rtsps://")) else request.source_type,
            frame_width=request.frame_width,
            frame_height=request.frame_height,
            target_fps=request.target_fps,
            rtsp_transport=request.rtsp_transport,
            read_timeout_seconds=request.read_timeout_seconds,
            ffmpeg_path=request.ffmpeg_path,
            gst_launch_path=request.gst_launch_path,
            mediamtx_rtsp_base=request.mediamtx_rtsp_base,
            fallback_to_opencv=request.fallback_to_opencv,
        )
        self._popen_factory = popen_factory
        self._capture_factory = capture_factory
        self._delegate: BaseIngestionBackend | None = None

    @property
    def relayed_masked_url(self) -> str:
        return self._relayed_request.masked_source

    def open(self) -> bool:
        self.close()
        if self._popen_factory is not None or has_ffmpeg_binary(self._relayed_request.ffmpeg_path):
            ff = FFmpegSubprocessBackend(self._relayed_request, popen_factory=self._popen_factory)
            if ff.open():
                self._delegate = ff
                self.backend_name = "mediamtx->ffmpeg"
                return True
            if not self._relayed_request.fallback_to_opencv:
                return False

        ocv = OpenCVBackend(self._relayed_request, capture_factory=self._capture_factory)
        if ocv.open():
            self._delegate = ocv
            self.backend_name = "mediamtx->opencv"
            return True
        return False

    def is_opened(self) -> bool:
        return self._delegate is not None and self._delegate.is_opened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._delegate is None:
            return False, None
        return self._delegate.read()

    def close(self) -> None:
        if self._delegate is not None:
            self._delegate.close()
            self._delegate = None


class FallbackIngestionBackend(BaseIngestionBackend):
    """Attempts primary backend and falls back to OpenCV if primary is unavailable."""

    def __init__(self, primary: BaseIngestionBackend, fallback: OpenCVBackend) -> None:
        self._primary = primary
        self._fallback = fallback
        self._active: BaseIngestionBackend | None = None
        self.backend_name = primary.backend_name

    def open(self) -> bool:
        self.close()
        if self._primary.open():
            self._active = self._primary
            self.backend_name = self._primary.backend_name
            return True
        logger.warning(
            "Primary ingestion backend %r failed for camera %s; falling back to OpenCV.",
            self._primary.backend_name,
            self._fallback.request.camera_id,
        )
        if self._fallback.open():
            self._active = self._fallback
            self.backend_name = f"{self._primary.backend_name}->opencv_fallback"
            return True
        return False

    def is_opened(self) -> bool:
        return self._active is not None and self._active.is_opened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._active is None:
            return False, None
        return self._active.read()

    def rewind(self) -> bool:
        if self._active is None:
            return False
        return self._active.rewind()

    def close(self) -> None:
        if self._active is not None:
            self._active.close()
            self._active = None
        self._primary.close()
        self._fallback.close()


def create_ingestion_backend(
    backend: str | IngestionBackend,
    request: IngestionRequest,
    *,
    capture_factory: Callable[[str | int, str], Any] | None = None,
    popen_factory: PopenFactory | None = None,
) -> BaseIngestionBackend:
    """Instantiate the requested ingestion backend with optional OpenCV fallback."""
    chosen = (
        backend
        if isinstance(backend, IngestionBackend)
        else IngestionBackend(str(backend or "opencv").strip().lower())
    )
    opencv_fallback = OpenCVBackend(request, capture_factory=capture_factory)

    if chosen == IngestionBackend.AUTO:
        if request.source_type == "rtsp" and (request.mediamtx_rtsp_base or "").strip():
            chosen = IngestionBackend.MEDIAMTX
        elif request.source_type == "rtsp" and has_ffmpeg_binary(request.ffmpeg_path):
            chosen = IngestionBackend.FFMPEG
        elif request.source_type == "rtsp" and has_gstreamer_support(request.gst_launch_path):
            chosen = IngestionBackend.GSTREAMER
        else:
            chosen = IngestionBackend.OPENCV

    if chosen == IngestionBackend.OPENCV:
        return opencv_fallback

    if chosen == IngestionBackend.FFMPEG:
        if popen_factory is None and not has_ffmpeg_binary(request.ffmpeg_path):
            if request.fallback_to_opencv:
                logger.info(
                    "FFmpeg binary not found; using OpenCV fallback for camera %s.",
                    request.camera_id,
                )
                return opencv_fallback
        primary: BaseIngestionBackend = FFmpegSubprocessBackend(
            request, popen_factory=popen_factory
        )
        return (
            FallbackIngestionBackend(primary, opencv_fallback)
            if request.fallback_to_opencv
            else primary
        )

    if chosen == IngestionBackend.GSTREAMER:
        if popen_factory is None and capture_factory is None and not has_gstreamer_support(request.gst_launch_path):
            if request.fallback_to_opencv:
                logger.info(
                    "GStreamer not available; using OpenCV fallback for camera %s.",
                    request.camera_id,
                )
                return opencv_fallback
        primary = GStreamerBackend(request, popen_factory=popen_factory)
        return (
            FallbackIngestionBackend(primary, opencv_fallback)
            if request.fallback_to_opencv
            else primary
        )

    if chosen == IngestionBackend.MEDIAMTX:
        return MediaMTXBackend(
            request,
            popen_factory=popen_factory,
            capture_factory=capture_factory,
        )

    return opencv_fallback


def generate_mediamtx_config(cameras: list[dict[str, Any]]) -> str:
    """Generate a MediaMTX YAML paths snippet for registered RTSP cameras (env-safe)."""
    lines = [
        "# Generated MediaMTX paths configuration for CityScan AI",
        "rtspAddress: :8554",
        "protocols: [tcp]",
        "paths:",
    ]
    for cam in cameras:
        if cam.get("source_type") != "rtsp":
            continue
        cam_id = str(cam["id"])
        lines.extend(
            [
                f"  {cam_id}:",
                f"    # Replace with real RTSP camera URL or env var for {cam.get('name', cam_id)}",
                f"    source: rtsp://USER:PASSWORD@CAMERA_IP:554/stream1",
                "    sourceOnDemand: yes",
            ]
        )
    if len(lines) == 4:
        lines.append("  # No RTSP cameras registered yet")
    return "\n".join(lines) + "\n"
