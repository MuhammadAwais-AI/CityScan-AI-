"""Security and credential-redaction utilities for CityScan AI."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import threading
import time
from collections import defaultdict, deque

_URL_CREDS_RE = re.compile(
    r"((?:rtsp|rtsps|http|https)://[^:/@\s]+):([^@\s]+)@",
    re.IGNORECASE,
)
_SAFE_CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")


def validate_camera_id(camera_id: str) -> str:
    """Validate camera IDs to prevent path traversal in evidence storage paths."""
    cleaned = (camera_id or "").strip()
    if not _SAFE_CAMERA_ID_RE.match(cleaned):
        raise ValueError(
            "camera_id must be 2-64 characters using only letters, digits, '-' or '_'."
        )
    return cleaned


def mask_rtsp_url(source: str) -> str:
    """Mask embedded username/password credentials in camera stream URLs.

    Handles passwords that may contain '@' by splitting on the last '@'
    within the authority section before the first path/query delimiter.
    Non-URL sources (webcam indices or local file paths) are returned unchanged.
    """
    if not source:
        return source

    lowered = source.lower()
    if not lowered.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return source

    scheme_sep = source.find("://")
    scheme = source[: scheme_sep + 3]
    rest = source[scheme_sep + 3 :]

    # Separate authority from path/query/fragment
    delim_positions = [pos for pos in (rest.find("/"), rest.find("?"), rest.find("#")) if pos != -1]
    split_at = min(delim_positions) if delim_positions else len(rest)
    authority = rest[:split_at]
    suffix = rest[split_at:]

    if "@" not in authority:
        return source

    userinfo, hostinfo = authority.rsplit("@", 1)
    if ":" not in userinfo:
        return f"{scheme}***@{hostinfo}{suffix}"

    username, _password = userinfo.split(":", 1)
    return f"{scheme}{username}:***@{hostinfo}{suffix}"


def redact_credentials(text: str) -> str:
    """Redact any RTSP/HTTP credentials that appear inside arbitrary log text."""
    if not text:
        return text

    # First replace standard URLs, also handling '@' in passwords before host
    def _replace_match(match: re.Match[str]) -> str:
        prefix = match.group(1)
        return f"{prefix}:***@"

    # Handle greedy password containing '@' when followed by host:port/path
    redacted = re.sub(
        r"((?:rtsp|rtsps|http|https)://[^:/@\s]+):(.+)@([A-Za-z0-9.\-\[\]]+(?::\d+)?(?:/[^\s]*)?)",
        r"\1:***@\3",
        text,
        flags=re.IGNORECASE,
    )
    return _URL_CREDS_RE.sub(_replace_match, redacted)


def hash_password(password: str, iterations: int = 200_000) -> str:
    """Hash a password using salted PBKDF2-HMAC-SHA256."""
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    hash_b64 = base64.urlsafe_b64encode(digest).decode("ascii")
    return f"pbkdf2_sha256${iterations}${salt_b64}${hash_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, iter_str, salt_b64, hash_b64 = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(hash_b64.encode("ascii"))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def verify_admin_credentials(
    username: str,
    password: str,
    expected_username: str,
    expected_password: str,
) -> bool:
    """Constant-time credential comparison for admin authentication."""
    user_ok = hmac.compare_digest(username.encode("utf-8"), expected_username.encode("utf-8"))
    pass_ok = hmac.compare_digest(password.encode("utf-8"), expected_password.encode("utf-8"))
    return bool(user_ok and pass_ok)


def create_access_token(
    username: str,
    secret_key: str,
    ttl_minutes: int = 480,
    role: str = "admin",
) -> tuple[str, int]:
    """Create an HMAC-SHA256 signed session token returning (token, expires_at_epoch)."""
    expires_at = int(time.time()) + int(ttl_minutes) * 60
    payload = {"sub": username, "role": role, "exp": expires_at}
    payload_b64 = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")
    sig = hmac.new(
        secret_key.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{payload_b64}.{sig_b64}", expires_at


def verify_access_token(token: str, secret_key: str) -> dict[str, object] | None:
    """Validate an HMAC-SHA256 session token and return its payload if valid and unexpired."""
    if not token or "." not in token:
        return None
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            secret_key.encode("utf-8"),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
        expected_sig_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
        if not hmac.compare_digest(sig_b64, expected_sig_b64):
            return None

        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


class RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter for API & login protection."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, limit: int, window_seconds: float = 60.0) -> tuple[bool, int]:
        """Record a request if under limit; return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - max(1.0, float(window_seconds))
        cap = max(1, int(limit))
        with self._lock:
            q = self._events[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= cap:
                retry_after = max(1, int(window_seconds - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0
