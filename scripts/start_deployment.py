"""Unified hackathon deployment launcher for CityScan AI.

Supports three modes via APP_MODE (or --mode):
  - streamlit : Serve Streamlit UI on 0.0.0.0:${PORT:-7860} (lowest RAM, single process)
  - fastapi   : Serve FastAPI backend + Web Command Center on 0.0.0.0:${PORT:-8000}
  - both      : Start FastAPI on 127.0.0.1:${API_PORT:-8000} and Streamlit on 0.0.0.0:${PORT:-7860}

Applies CPU-safe thread caps, verifies model path/integrity via ensure_model.py,
and prints a startup warning if default demo secrets are still in use.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ensure_model import ensure_model

DEFAULT_ADMIN_PASSWORD = "cityscan-admin"
DEFAULT_SECRET_KEY = "change-this-cityscan-secret-key-before-deployment"


def _apply_safe_defaults(mode: str, port: int, api_port: int) -> None:
    model_path = PROJECT_ROOT / "models" / "cityscan_detector_v2.pt"
    os.environ.setdefault("YOLO_MODEL_PATH", str(model_path))
    os.environ.setdefault("YOLO_MODEL_PROFILE", "cleanliness_custom")
    os.environ.setdefault("YOLO_ALLOW_COCO_FALLBACK", "false")
    os.environ.setdefault("CV_DEVICE", "cpu")
    os.environ.setdefault("REDIS_ENABLED", "false")
    os.environ.setdefault("STORAGE_BACKEND", "local")
    os.environ.setdefault("AUTO_START_MONITORING", "false")
    os.environ.setdefault("INFERENCE_WORKERS", "1")
    os.environ.setdefault("INFERENCE_BATCH_SIZE", "2")
    os.environ.setdefault("FRAME_QUEUE_MAX_SIZE", "32")
    os.environ.setdefault("MONITORING_MAX_WORKERS", "2")
    os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_VERBOSE", "false")

    # CPU-only thread limits prevent oversubscription & RAM spikes on shared cloud CPUs
    threads = os.environ.get("CPU_THREADS", "2").strip() or "2"
    os.environ.setdefault("OMP_NUM_THREADS", threads)
    os.environ.setdefault("MKL_NUM_THREADS", threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", threads)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", threads)

    # Writable runtime config/cache dirs for non-root containers (e.g. HF Spaces UID 1000)
    tmp_cfg = Path(os.environ.get("CITYSCAN_RUNTIME_HOME", "/tmp/cityscan"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(tmp_cfg / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(tmp_cfg / "matplotlib"))

    if mode == "both":
        os.environ.setdefault("API_BASE_URL", f"http://127.0.0.1:{api_port}")
        os.environ.setdefault("API_HOST", "127.0.0.1")
        os.environ.setdefault("API_PORT", str(api_port))
    elif mode == "fastapi":
        os.environ.setdefault("API_HOST", "0.0.0.0")
        os.environ.setdefault("API_PORT", str(port))

    # Ensure data directories exist
    for rel in ("data/evidence", "data/uploads"):
        (PROJECT_ROOT / rel).mkdir(parents=True, exist_ok=True)


def _warn_on_default_secrets() -> None:
    pw = os.environ.get("ADMIN_PASSWORD", "")
    key = os.environ.get("AUTH_SECRET_KEY", "")
    if not pw or pw == DEFAULT_ADMIN_PASSWORD:
        print(
            "[deploy] SECURITY WARNING: ADMIN_PASSWORD is using the default value. "
            "Set ADMIN_PASSWORD in your hosting platform's Secrets before sharing publicly.",
            file=sys.stderr,
        )
    if not key or key == DEFAULT_SECRET_KEY:
        print(
            "[deploy] SECURITY WARNING: AUTH_SECRET_KEY is using the default placeholder. "
            "Set a strong random AUTH_SECRET_KEY in your hosting platform's Secrets.",
            file=sys.stderr,
        )


def _build_fastapi_cmd(host: str, port: int) -> list[str]:
    return [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_server.py"),
        "--host",
        host,
        "--port",
        str(port),
    ]


def _build_streamlit_cmd(host: str, port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PROJECT_ROOT / "streamlit_app.py"),
        "--server.address",
        host,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--server.fileWatcherType",
        "none",
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "true",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="CityScan AI deployment launcher.")
    parser.add_argument(
        "--mode",
        choices=("streamlit", "fastapi", "both"),
        default=os.environ.get("APP_MODE", "streamlit").strip().lower() or "streamlit",
    )
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0").strip() or "0.0.0.0")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "7860" if os.environ.get("SPACE_ID") else "8000")),
    )
    parser.add_argument("--api-port", type=int, default=int(os.environ.get("API_PORT", "8000")))
    parser.add_argument("--dry-run", action="store_true", help="Print resolved commands and exit.")
    args = parser.parse_args()

    mode = args.mode
    if mode == "both" and args.port == args.api_port:
        args.api_port = 8000 if args.port != 8000 else 8001

    _apply_safe_defaults(mode, args.port, args.api_port)
    _warn_on_default_secrets()

    if not args.dry_run:
        ensure_model()

    if mode == "streamlit":
        cmds = [("streamlit", _build_streamlit_cmd(args.host, args.port))]
    elif mode == "fastapi":
        cmds = [("fastapi", _build_fastapi_cmd(args.host, args.port))]
    else:
        cmds = [
            ("fastapi", _build_fastapi_cmd("127.0.0.1", args.api_port)),
            ("streamlit", _build_streamlit_cmd(args.host, args.port)),
        ]

    print(
        f"[deploy] mode={mode} host={args.host} port={args.port} "
        f"device={os.environ.get('CV_DEVICE')} model={os.environ.get('YOLO_MODEL_PATH')}"
    )
    if args.dry_run:
        for name, cmd in cmds:
            print(f"[dry-run] {name}: {' '.join(cmd)}")
        return 0

    procs: list[tuple[str, subprocess.Popen[bytes]]] = []

    def _shutdown(_signum: int | None = None, _frame: object | None = None) -> None:
        for _name, p in procs:
            if p.poll() is None:
                p.terminate()
        deadline = time.time() + 10.0
        for _name, p in procs:
            while p.poll() is None and time.time() < deadline:
                time.sleep(0.2)
            if p.poll() is None:
                p.kill()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        for name, cmd in cmds:
            print(f"[deploy] Starting {name} ...")
            procs.append((name, subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))))
            if name == "fastapi" and mode == "both":
                time.sleep(1.5)

        while True:
            for name, p in procs:
                rc = p.poll()
                if rc is not None:
                    print(f"[deploy] Process {name} exited with code {rc}; shutting down.", file=sys.stderr)
                    _shutdown()
                    return rc
            time.sleep(0.5)
    except KeyboardInterrupt:
        _shutdown()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
