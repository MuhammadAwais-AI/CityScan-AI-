"""Single-command server runner for CityScan AI (FastAPI + Web Dashboard + Background Workers)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the CityScan AI web server and monitoring system.")
    parser.add_argument("--host", type=str, default=None, help="Bind host (default from API_HOST).")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from API_PORT).")
    parser.add_argument("--demo-mode", action="store_true", help="Enable demo verification interval.")
    args = parser.parse_args()

    custom_weights = PROJECT_ROOT / "models" / "cityscan_detector_v2.pt"
    if not os.environ.get("YOLO_MODEL_PATH") and custom_weights.is_file():
        os.environ["YOLO_MODEL_PATH"] = str(custom_weights)

    settings = get_settings()
    if args.demo_mode:
        os.environ["DEMO_MODE"] = "true"
        settings.demo_mode = True

    host = args.host or settings.api_host
    port = args.port or settings.api_port
    uvicorn.run("app.main:app", host=host, port=port, reload=False, log_level=settings.log_level.lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
