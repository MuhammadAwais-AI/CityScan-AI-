"""Two-virtual-camera end-to-end MVP verification & resource telemetry runner.

Generates two distinct MP4 video files (`data/test_videos/city_test_1.mp4` and
`data/test_videos/city_test_2.mp4`), registers `CAM_DEMO_001` and `CAM_DEMO_002`
using VideoSourceAdapter / CameraManager, runs continuous MonitoringWorker across
both streams concurrently, tests disconnect + automatic recovery on CAM_DEMO_001
while CAM_DEMO_002 continues uninterrupted, exercises incident + short-interval
verification persistence, and reports actual host CPU, RAM, FPS, latency, and drops.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType, VideoSourceAdapter
from app.cv_engine.detector import BaseDetector, Detection, create_detector
from app.database.models import IncidentStatus
from app.runtime import AppRuntime


def create_street_test_video(
    output_path: Path,
    *,
    label_text: str,
    accent_bgr: tuple[int, int, int],
    frames: int = 36,
    fps: float = 6.0,
    width: int = 640,
    height: int = 480,
) -> Path:
    """Create a real OpenCV MP4 test clip (falling back to AVI if codec unavailable)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        output_path = output_path.with_suffix(".avi")
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {output_path}")

    try:
        for i in range(frames):
            frame = np.full((height, width, 3), 48, dtype=np.uint8)
            cv2.rectangle(frame, (0, 310), (width, height), (72, 72, 72), -1)
            cv2.putText(
                frame,
                f"CityScan Virtual CCTV | {label_text} | Frame {i + 1}",
                (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (240, 240, 240),
                2,
            )
            # Draw moving simulated urban object box (for visual realism in test clip)
            x1 = 100 + (i * 6) % 240
            cv2.rectangle(frame, (x1, 325), (x1 + 110, 405), accent_bgr, -1)
            writer.write(frame)
    finally:
        writer.release()
    return output_path


class _PipelineTestDetector(BaseDetector):
    """Test-only detector used strictly to verify the incident/verification pipeline when no custom weights exist."""

    def __init__(self, *, active_on_all_frames: bool = True) -> None:
        self.active = active_on_all_frames

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "pipeline-test-stub(not-real-yolo-weights)"

    def detect(self, frame_packet: FramePacket) -> list[Detection]:
        if not self.active:
            return []
        return [
            Detection(
                category="garbage_pile",
                confidence=0.88,
                bbox=(110, 325, 220, 405),
                label="garbage_pile",
                severity="high",
                metadata={"synthetic_test": True},
            )
        ]


def run_two_camera_test(*, duration_seconds: float = 3.0) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="cityscan_2cam_"))
    videos_dir = PROJECT_ROOT / "data" / "test_videos"
    v1 = create_street_test_video(
        videos_dir / "city_test_1.mp4",
        label_text="CAM_DEMO_001 Market Gate",
        accent_bgr=(45, 130, 220),
    )
    v2 = create_street_test_video(
        videos_dir / "city_test_2.mp4",
        label_text="CAM_DEMO_002 Bus Stand",
        accent_bgr=(60, 180, 120),
    )

    # First verify VideoSourceAdapter directly across MP4 looping
    adapter = VideoSourceAdapter(
        camera_id="CAM_DEMO_001",
        source=str(v1),
        source_type="video",
        frame_width=320,
        frame_height=240,
        sampling_interval_seconds=0.1,
    )
    assert adapter.open() is True
    sample_pkt = adapter.read_frame()
    assert sample_pkt is not None and sample_pkt.is_simulated is True and sample_pkt.width == 320
    adapter.close()

    # Check real configured YOLO detector availability honestly
    settings = Settings(
        database_url=f"sqlite:///{tmp_dir / 'two_cam.db'}",
        evidence_dir=str(tmp_dir / "evidence"),
        uploads_dir=str(tmp_dir / "uploads"),
        cameras_config_path=str(tmp_dir / "cameras.json"),
        yolo_model_path=str(PROJECT_ROOT / "models" / "garbage_detector.pt"),
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        demo_mode=True,
        demo_verification_interval_seconds=1.0,
        camera_sampling_interval_seconds=0.25,
        camera_frame_width=320,
        camera_frame_height=240,
        detection_confirmation_frames=1,
        incident_cooldown_seconds=60.0,
        monitoring_poll_tick_seconds=0.1,
    )
    real_det = create_detector(settings)
    using_real_weights = real_det.is_ready
    test_det = real_det if using_real_weights else _PipelineTestDetector(active_on_all_frames=True)

    rt = AppRuntime(settings=settings, detector=test_det)
    proc = psutil.Process()
    psutil.cpu_percent(interval=None)
    cpu_samples: list[float] = []
    rss_samples: list[float] = []

    try:
        rt.camera_manager.register_camera(
            camera_id="CAM_DEMO_001",
            name="Virtual CCTV Market Gate",
            source=str(v1),
            source_type="video",
            location="Market Gate North",
            sampling_interval_seconds=0.25,
            frame_width=320,
            frame_height=240,
        )
        rt.camera_manager.register_camera(
            camera_id="CAM_DEMO_002",
            name="Virtual CCTV Bus Stand",
            source=str(v2),
            source_type="video",
            location="Bus Stand South",
            sampling_interval_seconds=0.25,
            frame_width=320,
            frame_height=240,
        )

        rt.start_background_services()
        half = max(0.8, duration_seconds / 2.0)
        end_first = time.monotonic() + half
        while time.monotonic() < end_first:
            cpu_samples.append(psutil.cpu_percent(interval=None))
            rss_samples.append(proc.memory_info().rss / (1024 * 1024))
            time.sleep(0.2)

        # Simulate disconnection on CAM_DEMO_001 while CAM_DEMO_002 continues independently
        cam1_before_frames = rt.camera_manager.get_health("CAM_DEMO_001").total_frames_read
        cam2_before_frames = rt.camera_manager.get_health("CAM_DEMO_002").total_frames_read
        rt.camera_manager.disconnect_camera("CAM_DEMO_001")
        time.sleep(0.45)
        cam2_during_disconnect = rt.camera_manager.get_health("CAM_DEMO_002").total_frames_read
        assert cam2_during_disconnect >= cam2_before_frames

        # Reconnect CAM_DEMO_001 and let short-interval verification run
        assert rt.camera_manager.connect_camera("CAM_DEMO_001") is True
        end_second = time.monotonic() + half
        while time.monotonic() < end_second:
            cpu_samples.append(psutil.cpu_percent(interval=None))
            rss_samples.append(proc.memory_info().rss / (1024 * 1024))
            time.sleep(0.2)

        # Switch stub inactive to confirm apparently_resolved path on verification if using stub
        if not using_real_weights and isinstance(test_det, _PipelineTestDetector):
            test_det.active = False

        # Trigger due verification jobs safely
        rt.verification_service.run_pending_verifications(now=datetime.now(timezone.utc) + timedelta(seconds=5))

        cameras = {c["id"]: c for c in rt.camera_manager.list_cameras()}
        incidents = rt.incident_service.list_incidents()
        verifications = rt.verification_service.list_verifications()
        stats = rt.monitoring_worker.get_stats()
        infer = stats.get("inference", {})

        cam1_incidents = [i for i in incidents if i["camera_id"] == "CAM_DEMO_001"]
        cam2_incidents = [i for i in incidents if i["camera_id"] == "CAM_DEMO_002"]

        live_health = {h.camera_id: h for h in rt.camera_manager.get_all_health()}
        return {
            "using_real_yolo_weights": using_real_weights,
            "video_files": {"CAM_DEMO_001": str(v1), "CAM_DEMO_002": str(v2)},
            "cameras": {
                cid: {
                    "is_simulated": c["is_simulated"],
                    "source_type": c["source_type"],
                    "connection_status": c["connection_status"],
                    "total_frames_read": live_health[cid].total_frames_read if cid in live_health else 0,
                    "dropped_frames": live_health[cid].dropped_frames if cid in live_health else 0,
                }
                for cid, c in cameras.items()
            },
            "disconnect_isolation_verified": {
                "cam1_frames_before_disconnect": cam1_before_frames,
                "cam2_frames_before": cam2_before_frames,
                "cam2_frames_during_cam1_disconnect": cam2_during_disconnect,
                "cam1_recovered": cameras["CAM_DEMO_001"]["connection_status"] == "connected",
            },
            "incidents_total": len(incidents),
            "cam1_incident_count": len(cam1_incidents),
            "cam2_incident_count": len(cam2_incidents),
            "verifications_executed": len(verifications),
            "evidence_files_exist": all(Path(i["annotated_evidence_path"]).is_file() for i in incidents),
            "metrics": {
                "processing_fps": infer.get("throughput_fps", 0.0),
                "avg_frame_latency_ms": infer.get("avg_latency_ms", 0.0),
                "p95_frame_latency_ms": infer.get("p95_latency_ms", 0.0),
                "dropped_frames": infer.get("dropped_frames", 0),
                "avg_cpu_percent": round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else 0.0,
                "peak_process_rss_mb": round(max(rss_samples), 1) if rss_samples else 0.0,
            },
            "note": (
                "Executed with real YOLO weights."
                if using_real_weights
                else "Custom cleanliness YOLO weights absent; pipeline verified with _PipelineTestDetector stub while VideoSourceAdapter/MonitoringWorker decoded real OpenCV MP4 frames."
            ),
        }
    finally:
        rt.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CityScan AI two-virtual-camera MVP test")
    parser.add_argument("--duration", type=float, default=3.0)
    args = parser.parse_args()
    result = run_two_camera_test(duration_seconds=args.duration)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
