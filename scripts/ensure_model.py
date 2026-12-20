"""Verify (or optionally download securely) the CityScan AI YOLO model weights.

Never modifies or retrains existing weights. When the target model file already
exists locally, it is validated in-place without network access. If it is
missing and MODEL_DOWNLOAD_URL is explicitly configured (HTTPS only), it is
downloaded atomically into a temporary file, optionally verified via
MODEL_SHA256, and moved into place.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "cityscan_detector_v2.pt"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _resolve_model_path() -> Path:
    raw = os.environ.get("YOLO_MODEL_PATH", "").strip()
    if not raw:
        return DEFAULT_MODEL_PATH
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    return candidate


def _download_https(url: str, dest: Path, expected_sha256: str = "") -> None:
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError("MODEL_DOWNLOAD_URL must be a valid https:// URL.")

    headers = {"User-Agent": "CityScan-AI-Deploy/1.0"}
    token = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("MODEL_DOWNLOAD_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=headers)
    tmp_path: Path | None = None
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as tmp:
                tmp_path = Path(tmp.name)
                digest = hashlib.sha256()
                total = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    tmp.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
        if total == 0:
            raise RuntimeError("Downloaded model file is empty.")
        actual_sha = digest.hexdigest().upper()
        if expected_sha256 and actual_sha != expected_sha256.strip().upper():
            raise RuntimeError(
                f"Model SHA-256 mismatch: expected {expected_sha256.strip().upper()}, got {actual_sha}"
            )
        tmp_path.replace(dest)
        tmp_path = None
        print(f"[ensure_model] Downloaded {total / (1024 * 1024):.2f} MB to {dest} (sha256={actual_sha[:12]}...)")
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def ensure_model() -> Path:
    model_path = _resolve_model_path()
    expected_sha = os.environ.get("MODEL_SHA256", "").strip().upper()
    download_url = os.environ.get("MODEL_DOWNLOAD_URL", "").strip()

    if model_path.is_file() and model_path.stat().st_size > 0:
        actual_sha = _sha256_file(model_path)
        if expected_sha and actual_sha != expected_sha:
            raise RuntimeError(
                f"Existing model SHA-256 mismatch at {model_path}: expected {expected_sha}, got {actual_sha}"
            )
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"[ensure_model] Using existing model: {model_path} ({size_mb:.2f} MB, sha256={actual_sha[:12]}...)")
        return model_path

    if download_url:
        print(f"[ensure_model] Model missing at {model_path}; downloading securely via HTTPS...")
        _download_https(download_url, model_path, expected_sha256=expected_sha)
        return model_path

    print(
        f"[ensure_model] WARNING: Model file not found at {model_path} and MODEL_DOWNLOAD_URL is not set. "
        "CityScan AI will start safely without fabricating detections.",
        file=sys.stderr,
    )
    return model_path


def main() -> int:
    try:
        ensure_model()
        return 0
    except Exception as exc:
        print(f"[ensure_model] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
