"""Background Redis event & notification task consumer for CityScan AI."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.runtime import AppRuntime

logger = logging.getLogger("cityscan.scripts.run_task_worker")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CityScan AI Redis task/event background worker.")
    parser.add_argument("--poll-seconds", type=float, default=1.0, help="Queue poll interval.")
    args = parser.parse_args()

    settings = get_settings()
    runtime = AppRuntime(settings=settings)
    stop_event = threading.Event()

    def _stop(signum, _frame) -> None:
        logger.info("Task worker received signal %s; shutting down...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop)

    logger.info("Redis task worker started (broker_mode=%s).", runtime.redis_broker.get_health()["mode"])
    try:
        while not stop_event.is_set():
            event = runtime.redis_broker.dequeue("notification_events")
            if event is not None:
                try:
                    logger.info("Processed queued event: %s", event)
                except Exception as exc:
                    runtime.redis_broker.fail_task("notification_events", event, str(exc))
            else:
                runtime.notification_service.retry_failed_notifications()
                stop_event.wait(max(0.1, args.poll_seconds))
    finally:
        runtime.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
