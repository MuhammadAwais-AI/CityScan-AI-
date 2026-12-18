"""Scalable Phase 2 tests: modular FFmpeg/GStreamer/MediaMTX/OpenCV video ingestion & integration."""

from __future__ import annotations

import io
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.cv_engine.camera_stream import CameraSpec, CameraStream, ConnectionStatus, SourceType
from app.cv_engine.detector import BaseDetector, Detection
from app.cv_engine.ingestion import (
    FFmpegSubprocessBackend,
    GStreamerBackend,
    IngestionBackend,
    IngestionRequest,
    MediaMTXBackend,
    build_ffmpeg_command,
    build_gst_launch_command,
    build_gstreamer_pipeline,
    create_ingestion_backend,
    generate_mediamtx_config,
)
from app.database.session import create_db_engine, create_session_factory, init_db
from app.main import create_app
from app.runtime import AppRuntime
from app.services.camera_manager import CameraManager
from app.services.incident_service import IncidentService
from app.services.monitoring_worker import MonitoringWorker


class _MockPopenProcess:
    """In-memory subprocess.Popen double emitting raw BGR24 frames on stdout."""

    def __init__(self, frames: list[np.ndarray], stderr_lines: list[bytes] | None = None) -> None:
        raw = b"".join(f.tobytes() for f in frames)
        self.stdout = io.BytesIO(raw)
        self.stderr = io.BytesIO(b"".join(stderr_lines or []))
        self._returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        self._returncode = 0

    def kill(self) -> None:
        self.killed = True
        self._returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self._returncode is None:
            self._returncode = 0
        return self._returncode


def test_ffmpeg_command_and_subprocess_frame_extraction_and_cleanup() -> None:
    req = IngestionRequest(
        camera_id="cam-ff-01",
        source="rtsp://admin:SecretPW@10.0.0.50:554/stream1",
        source_type="rtsp",
        frame_width=320,
        frame_height=240,
        target_fps=2.0,
        rtsp_transport="tcp",
        read_timeout_seconds=8.0,
    )
    cmd = build_ffmpeg_command(req)
    assert "-rtsp_transport" in cmd and "tcp" in cmd
    assert "fps=2,scale=320:240" in cmd
    assert "bgr24" in cmd

    f1 = np.full((240, 320, 3), 42, dtype=np.uint8)
    f2 = np.full((240, 320, 3), 180, dtype=np.uint8)
    proc = _MockPopenProcess([f1, f2], stderr_lines=[b"warning: rtsp://admin:SecretPW@10.0.0.50/stream1\n"])
    seen_cmds: list[list[str]] = []

    def popen_factory(c: list[str]):
        seen_cmds.append(c)
        return proc

    backend = FFmpegSubprocessBackend(req, popen_factory=popen_factory)
    assert backend.open() is True
    assert backend.is_opened() is True
    assert len(seen_cmds) == 1

    ok1, out1 = backend.read()
    ok2, out2 = backend.read()
    assert ok1 and out1 is not None and out1.shape == (240, 320, 3) and int(out1[0, 0, 0]) == 42
    assert ok2 and out2 is not None and int(out2[0, 0, 0]) == 180

    # End-of-stream closes subprocess cleanly; explicit close terminates active proc
    proc2 = _MockPopenProcess([f1])
    backend2 = FFmpegSubprocessBackend(req, popen_factory=lambda _c: proc2)
    assert backend2.open() is True
    backend2.close()
    assert proc2.terminated is True
    assert backend2.is_opened() is False


def test_gstreamer_pipeline_and_backend_modes() -> None:
    req = IngestionRequest(
        camera_id="cam-gst-01",
        source="rtsp://op:pw@10.0.0.60:554/live",
        source_type="rtsp",
        frame_width=640,
        frame_height=480,
        target_fps=1.0,
    )
    pipeline = build_gstreamer_pipeline(req)
    assert "rtspsrc" in pipeline
    assert "width=640,height=480" in pipeline
    assert "appsink drop=true max-buffers=1" in pipeline

    cmd = build_gst_launch_command(req)
    assert cmd[0] == "gst-launch-1.0"
    assert "fdsink" in cmd

    # Mode 1: gst-launch subprocess
    frame = np.full((480, 640, 3), 99, dtype=np.uint8)
    proc = _MockPopenProcess([frame])
    gst_sub = GStreamerBackend(req, popen_factory=lambda _c: proc)
    assert gst_sub.open() is True
    ok, got = gst_sub.read()
    assert ok and got is not None and int(got[0, 0, 0]) == 99
    gst_sub.close()
    assert proc.terminated is True

    # Mode 2: OpenCV CAP_GSTREAMER fallback when no CLI popen_factory is used
    class _FakeGstCap:
        def __init__(self) -> None:
            self.opened = True

        def isOpened(self) -> bool:
            return self.opened

        def read(self):
            return True, frame.copy()

        def release(self) -> None:
            self.opened = False

    fake_cap = _FakeGstCap()
    gst_cv = GStreamerBackend(req, popen_factory=None, capture_factory=lambda _p, _api: fake_cap)
    # Force capture_factory path even if gst-launch binary is absent
    gst_cv.request = IngestionRequest(
        camera_id="cam-gst-01",
        source=req.source,
        source_type="rtsp",
        gst_launch_path="__nonexistent_gst__",
    )
    assert gst_cv.open() is True
    ok_cv, got_cv = gst_cv.read()
    assert ok_cv and got_cv is not None and got_cv.shape == (480, 640, 3)
    gst_cv.close()
    assert fake_cap.opened is False


def test_mediamtx_relay_and_config_generation() -> None:
    req = IngestionRequest(
        camera_id="cam-ward-07",
        source="rtsp://admin:Hidden99@192.168.1.77:554/h264",
        source_type="rtsp",
        frame_width=320,
        frame_height=240,
        target_fps=1.0,
        mediamtx_rtsp_base="rtsp://127.0.0.1:8554",
    )
    captured_cmds: list[list[str]] = []
    frame = np.full((240, 320, 3), 77, dtype=np.uint8)

    def popen_factory(cmd: list[str]):
        captured_cmds.append(cmd)
        return _MockPopenProcess([frame])

    mtx = MediaMTXBackend(req, popen_factory=popen_factory)
    assert mtx.relayed_masked_url == "rtsp://127.0.0.1:8554/cam-ward-07"
    assert mtx.open() is True
    assert "mediamtx" in mtx.backend_name
    assert "rtsp://127.0.0.1:8554/cam-ward-07" in captured_cmds[0]
    ok, got = mtx.read()
    assert ok and got is not None and int(got[0, 0, 0]) == 77
    mtx.close()

    yaml_text = generate_mediamtx_config(
        [
            {"id": "cam-ward-07", "name": "Ward 7", "source_type": "rtsp"},
            {"id": "demo-01", "name": "Demo", "source_type": "simulated"},
        ]
    )
    assert "cam-ward-07:" in yaml_text
    assert "demo-01" not in yaml_text
    assert "Hidden99" not in yaml_text


def test_ffmpeg_fallback_to_opencv_when_binary_missing(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (320, 240))
    assert writer.isOpened()
    writer.write(np.full((240, 320, 3), 150, dtype=np.uint8))
    writer.release()

    req = IngestionRequest(
        camera_id="cam-fallback",
        source=str(video_path),
        source_type="simulated",
        ffmpeg_path="missing_ffmpeg_binary_xyz",
        fallback_to_opencv=True,
    )
    backend = create_ingestion_backend(IngestionBackend.FFMPEG, req)
    assert backend.backend_name == "opencv"
    assert backend.open() is True
    ok, frame = backend.read()
    assert ok and frame is not None
    backend.close()


def test_camera_stream_ffmpeg_reconnection_and_credential_masking() -> None:
    f1 = np.full((240, 320, 3), 25, dtype=np.uint8)
    f2 = np.full((240, 320, 3), 210, dtype=np.uint8)
    calls = {"n": 0}

    def popen_factory(_cmd: list[str]):
        calls["n"] += 1
        if calls["n"] == 1:
            # Emits 1 frame then closes (simulating RTSP drop)
            return _MockPopenProcess([f1])
        if calls["n"] == 2:
            # First reconnect fails with secret in error
            raise ConnectionError("Could not reach rtsp://admin:SuperSecret@10.0.0.88:554/live")
        return _MockPopenProcess([f2])

    spec = CameraSpec(
        id="cam-rtsp-ff",
        name="FFmpeg RTSP Cam",
        source="rtsp://admin:SuperSecret@10.0.0.88:554/live",
        location="Junction 8",
        source_type=SourceType.RTSP,
        ingestion_backend="ffmpeg",
        frame_width=320,
        frame_height=240,
        target_fps=1.0,
        reconnect_delay_seconds=0.0,
        max_reconnect_attempts=3,
        fallback_to_opencv=False,
    )
    stream = CameraStream(spec, sleep_fn=lambda _s: None, popen_factory=popen_factory)
    assert stream.connect() is True
    assert stream.active_backend == "ffmpeg"

    pkt1 = stream.read_frame(auto_reconnect=True)
    assert pkt1 is not None and int(pkt1.frame[0, 0, 0]) == 25

    # Next read encounters EOF drop, reconnects automatically, and returns frame 2
    pkt2 = stream.read_frame(auto_reconnect=True)
    assert pkt2 is not None and int(pkt2.frame[0, 0, 0]) == 210
    health = stream.get_health()
    assert health.reconnect_count == 1
    assert health.connection_status == ConnectionStatus.CONNECTED.value
    assert "SuperSecret" not in (health.last_error or "")
    stream.disconnect()
    assert stream.active_backend == "none"


def test_concurrent_multi_stream_ingestion_queue_backpressure_and_ai_integration(tmp_path: Path) -> None:
    # Build an uploaded/simulated video file for stream 0 and mock RTSP FFmpeg streams for others
    video_path = tmp_path / "uploaded_street.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.full((240, 320, 3), 60 + i * 20, dtype=np.uint8))
    writer.release()

    def popen_factory(cmd: list[str]):
        # Broken camera fails to start while healthy RTSP FFmpeg streams succeed
        if "broken" in " ".join(cmd):
            raise ConnectionError("RTSP broken")
        frames = [np.full((240, 320, 3), 140, dtype=np.uint8) for _ in range(10)]
        return _MockPopenProcess(frames)

    class _CountingDetector(BaseDetector):
        @property
        def is_ready(self) -> bool:
            return True

        @property
        def model_name(self) -> str:
            return "phase2-ingestion-test"

        def detect(self, frame_packet):
            return self.detect_raw_batch([frame_packet])[0]

        def detect_raw_batch(self, frame_packets):
            out = []
            for pkt in frame_packets:
                if pkt.camera_id == "sim-uploaded-01":
                    out.append(
                        [
                            Detection(
                                category="road_damage",
                                confidence=0.89,
                                bbox=(20, 30, 140, 130),
                                label="pothole",
                                severity="high",
                            )
                        ]
                    )
                else:
                    out.append([])
            return out

    db_path = tmp_path / "phase2_ing.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        default_ingestion_backend="ffmpeg",
        ingestion_fallback_to_opencv=False,
        camera_frame_width=320,
        camera_frame_height=240,
        camera_reconnect_delay_seconds=0.0,
        camera_max_reconnect_attempts=1,
        camera_offline_retry_seconds=0.5,
        monitoring_max_workers=6,
        monitoring_poll_tick_seconds=0.02,
        inference_workers=2,
        inference_batch_size=4,
        inference_batch_timeout_ms=20,
        frame_queue_max_size=12,
        detection_confirmation_frames=1,
    )
    settings.ensure_directories()
    engine = init_db(create_db_engine(settings.database_url))
    sf = create_session_factory(engine)
    try:
        cam_mgr = CameraManager(
            sf,
            settings=settings,
            sleep_fn=lambda _s: None,
            popen_factory=popen_factory,
        )
        # 1 uploaded simulated video via OpenCV + 8 FFmpeg RTSP + 1 broken RTSP (isolated)
        cam_mgr.register_camera(
            camera_id="sim-uploaded-01",
            name="Uploaded Street Video",
            source=str(video_path),
            location="Ward 1 Uploaded",
            source_type=SourceType.SIMULATED,
            ingestion_backend="opencv",
            sampling_interval_seconds=0.04,
        )
        for idx in range(8):
            cam_mgr.register_camera(
                camera_id=f"rtsp-ff-{idx:02d}",
                name=f"RTSP Cam {idx:02d}",
                source=f"rtsp://user:pw@10.20.0.{idx + 1}:554/stream1",
                location=f"Sector {idx}",
                ingestion_backend="ffmpeg",
                sampling_interval_seconds=0.05,
            )
        cam_mgr.register_camera(
            camera_id="rtsp-broken",
            name="Broken RTSP Cam",
            source="rtsp://user:pw@10.20.0.99:554/broken",
            location="Sector 99",
            ingestion_backend="ffmpeg",
            sampling_interval_seconds=0.05,
        )

        inc_svc = IncidentService(sf, settings=settings)
        worker = MonitoringWorker(
            camera_manager=cam_mgr,
            incident_service=inc_svc,
            detector=_CountingDetector(),
            settings=settings,
        )
        worker.start()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            st = worker.get_stats()
            if st["frames_sampled"] >= 18 and st["incidents_created"] >= 1 and st["camera_errors"] >= 1:
                break
            time.sleep(0.05)
        worker.stop(timeout=5.0)

        st = worker.get_stats()
        assert st["frames_sampled"] >= 18
        assert st["incidents_created"] == 1
        assert st["per_camera"]["rtsp-broken"]["errors"] >= 1
        assert st["per_camera"]["sim-uploaded-01"]["frames_sampled"] >= 2
        assert st["inference"]["processed_frames"] >= 18

        incidents = inc_svc.list_incidents()
        assert len(incidents) == 1
        assert incidents[0]["category"] == "road_damage"
        assert Path(str(incidents[0]["evidence_path"])).is_file()
    finally:
        engine.dispose()


def test_ingestion_api_endpoints_and_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "ing_api.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="ing-api-password",
        auth_secret_key="ing-api-secret",
    )
    runtime = AppRuntime(settings=settings)
    app = create_app(settings=settings, runtime=runtime, auto_start=False)
    try:
        with TestClient(app) as client:
            token = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "ing-api-password"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            caps = client.get("/api/ingestion/capabilities", headers=headers)
            assert caps.status_code == 200
            caps_json = caps.json()
            assert caps_json["opencv"] is True
            assert "ffmpeg" in caps_json and "gstreamer" in caps_json

            # Register RTSP camera with explicit ingestion_backend
            cam_ok = client.post(
                "/api/cameras",
                headers=headers,
                json={
                    "id": "cam-ing-01",
                    "name": "Bridge Cam",
                    "source": "rtsp://op:HideMe@10.0.1.5:554/stream1",
                    "location": "Bridge North",
                    "camera_group": "bridges",
                    "ingestion_backend": "mediamtx",
                    "sampling_interval_seconds": 3.0,
                    "connect_now": False,
                },
            )
            assert cam_ok.status_code == 201
            assert cam_ok.json()["ingestion_backend"] == "mediamtx"
            assert cam_ok.json()["camera_group"] == "bridges"

            # Reject invalid ingestion_backend cleanly with 400
            cam_bad = client.post(
                "/api/cameras",
                headers=headers,
                json={
                    "id": "cam-ing-bad",
                    "name": "Bad Backend",
                    "source": "0",
                    "location": "Loc",
                    "ingestion_backend": "vlc_unknown",
                },
            )
            assert cam_bad.status_code == 400

            mtx_cfg = client.get("/api/ingestion/mediamtx-config", headers=headers)
            assert mtx_cfg.status_code == 200
            assert "cam-ing-01:" in mtx_cfg.text
            assert "HideMe" not in mtx_cfg.text

            sys_health = client.get("/api/system/health", headers=headers).json()
            assert "ingestion" in sys_health
            assert sys_health["ingestion"]["opencv"] is True
    finally:
        runtime.shutdown()
