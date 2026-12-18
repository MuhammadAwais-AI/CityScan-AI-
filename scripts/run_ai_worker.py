"""Standalone distributed AI inference & detection worker process for CityScan AI."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import signal
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.runtime import AppRuntime

logger = logging.getLogger("cityscan.ai_worker")


def run_worker_loop(
    runtime: AppRuntime,
    *,
    poll_interval: float = 0.5,
    max_iterations: int | None = None,
) -> int:
    """Run SharedInferenceService + Redis/local queue heartbeat until signaled."""
    runtime.detector.get_health()
    processed_events = 0
    iterations = 0
    stop_event = threading.Event()

    def _stop_handler(_signum, _frame):
        stop_event.set()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _stop_handler)
        signal.signal(signal.SIGTERM, _stop_handler)

    runtime.monitoring_worker.inference_service.start()
    logger.info(
        "AI worker started (model=%s, ready=%s, workers=%d, batch_size=%d).",
        runtime.detector.model_name,
        runtime.detector.is_ready,
        runtime.settings.inference_workers,
        runtime.settings.inference_batch_size,
    )

    try:
        while not stop_event.is_set():
            item = runtime.redis_broker.dequeue("inference_tasks")
            if item:
                processed_events += 1
                logger.debug("AI worker consumed queued task: %s", item.get("camera_id"))
            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                break
            time.sleep(max(0.05, poll_interval))
    finally:
        runtime.monitoring_worker.inference_service.stop()
        runtime.shutdown()

    return processed_events


def main() -> int:
    parser = argparse.ArgumentParser(description="CityScan AI standalone AI inference worker")
    parser.add_argument("--poll-interval", type=float, default=0.5, help="Queue poll interval in seconds.")
    parser.add_argument("--once", action="store_true", help="Print health & run one queue poll iteration.")
    args = parser.parse_args()

    settings = get_settings()
    rt = AppRuntime(settings=settings)
    if args.once:
        health = {
            "detector": rt.detector.get_health(),
            "redis": rt.redis_broker.get_health(),
            "inference": rt.monitoring_worker.inference_service.get_stats(),
        }
        run_worker_loop(rt, poll_interval=0.05, max_iterations=1)
        print(json.dumps(health, indent=2))
        return 0

    run_worker_loop(rt, poll_interval=args.poll_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
