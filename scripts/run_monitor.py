"""24/7 continuous background monitoring and 24-hour verification runner for CityScan AI."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

# Ensure project root is importable when executed directly as `python scripts/run_monitor.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import SourceType
from app.runtime import AppRuntime

logger = logging.getLogger("cityscan.scripts.run_monitor")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CityScan AI continuous monitoring and 24h verification worker."
    )
    parser.add_argument(
        "--cameras-config",
        type=str,
        default=None,
        help="Optional path to a JSON camera configuration file (defaults to CAMERAS_CONFIG_PATH).",
    )
    parser.add_argument(
        "--demo-video",
        type=str,
        default=None,
        help="Optional prerecorded video path to register as a simulated CCTV feed.",
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default="demo-street-01",
        help="Camera ID when registering --demo-video.",
    )
    parser.add_argument(
        "--location",
        type=str,
        default="Simulated Street Feed",
        help="Camera location label when registering --demo-video.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Override frame sampling interval in seconds (default from settings: 5.0).",
    )
    parser.add_argument(
        "--demo-mode",
        action="store_true",
        help="Enable demo verification interval instead of 24-hour verification delay.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    custom_weights = PROJECT_ROOT / "models" / "cityscan_detector_v2.pt"
    if not os.environ.get("YOLO_MODEL_PATH") and custom_weights.is_file():
        os.environ["YOLO_MODEL_PATH"] = str(custom_weights)
    settings: Settings = get_settings()
    if args.interval is not None:
        settings.camera_sampling_interval_seconds = args.interval
    if args.demo_mode:
        settings.demo_mode = True

    runtime = AppRuntime(settings=settings)
    loaded = runtime.load_configured_cameras(config_path=args.cameras_config)

    if args.demo_video:
        runtime.camera_manager.register_camera(
            camera_id=args.camera_id,
            name=f"Simulated Camera ({args.camera_id})",
            source=args.demo_video,
            location=args.location,
            source_type=SourceType.SIMULATED,
        )
        logger.info("Registered simulated demo camera %s from %s", args.camera_id, args.demo_video)

    active_cameras = runtime.camera_manager.list_cameras(active_only=True)
    logger.info(
        "Starting 24/7 monitor + verification scheduler with %d active camera(s) "
        "(loaded=%s, detector_ready=%s, demo_mode=%s).",
        len(active_cameras),
        loaded,
        runtime.detector.is_ready,
        settings.demo_mode,
    )
    if not active_cameras:
        logger.warning(
            "No active cameras configured yet. Add cameras via dashboard, cameras.json, "
            "CAMERA_SOURCE, or pass --demo-video <path>."
        )

    stop_event = threading.Event()

    def _handle_signal(signum, _frame) -> None:
        logger.info("Received shutdown signal (%s). Stopping background services...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    runtime.start_background_services()
    try:
        while not stop_event.is_set():
            stop_event.wait(1.0)
    finally:
        runtime.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
