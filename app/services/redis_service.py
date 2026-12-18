"""Redis distributed queue & cache broker with bounded queues, DLQ, and local fallback."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from app.config import Settings, get_settings

logger = logging.getLogger("cityscan.services.redis_service")


def _default_redis_factory(url: str) -> Any:
    import redis

    return redis.Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=2.0,
        socket_timeout=2.0,
        health_check_interval=30,
    )


class RedisBroker:
    """Bounded event/task queues and TTL cache backed by Redis with automatic local fallback.

    Never stores raw video frames; queues only compact JSON metadata and evidence/frame references.
    """

    KNOWN_QUEUES = ("camera_events", "detection_tasks", "notification_events", "dead_letter")

    def __init__(
        self,
        settings: Settings | None = None,
        redis_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._redis_factory = redis_factory or _default_redis_factory
        self._prefix = (self._settings.redis_key_prefix or "cityscan").strip()
        self._max_len = max(10, int(self._settings.redis_queue_max_length))
        self._lock = threading.RLock()

        self._client: Any = None
        self._mode: str = "fallback_local"
        self._last_error: str | None = None

        # Local fallback structures when Redis is unconfigured or unavailable
        self._local_queues: dict[str, deque[str]] = {
            name: deque(maxlen=self._max_len) for name in self.KNOWN_QUEUES
        }
        self._local_cache: dict[str, tuple[float, str]] = {}
        self._dropped_tasks: int = 0
        self._retried_tasks: int = 0
        self._failed_tasks: int = 0

        self.connect()

    def connect(self) -> bool:
        """Attempt connection to Redis; cleanly fall back to local mode on failure."""
        url = (self._settings.redis_url or "").strip()
        if not self._settings.redis_enabled or not url:
            with self._lock:
                self._client = None
                self._mode = "fallback_local"
                self._last_error = None if not url else "Redis disabled by configuration"
            return False

        try:
            client = self._redis_factory(url)
            client.ping()
            with self._lock:
                self._client = client
                self._mode = "redis"
                self._last_error = None
            logger.info("Connected to Redis broker.")
            return True
        except Exception as exc:
            with self._lock:
                self._client = None
                self._mode = "fallback_local"
                self._last_error = str(exc)
            logger.warning("Redis unavailable (%s); using bounded local queue/cache fallback.", exc)
            return False

    def close(self) -> None:
        """Gracefully close the Redis client if connected."""
        with self._lock:
            client = self._client
            self._client = None
            self._mode = "fallback_local"
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass

    def _q_key(self, queue_name: str) -> str:
        return f"{self._prefix}:queue:{queue_name}"

    def _c_key(self, key: str) -> str:
        return f"{self._prefix}:cache:{key}"

    @staticmethod
    def _validate_payload_size(payload: dict[str, Any]) -> str:
        if "frame" in payload or "raw_bytes" in payload:
            raise ValueError("Do not enqueue raw video frame payloads in Redis; use references only.")
        encoded = json.dumps(payload, separators=(",", ":"), default=str)
        if len(encoded) > 65_536:
            raise ValueError("Queue payload exceeds 64 KB limit; store large artifacts in evidence storage.")
        return encoded

    def enqueue(self, queue_name: str, payload: dict[str, Any]) -> bool:
        """Push a bounded JSON task/event onto queue_name, dropping oldest if at capacity."""
        enriched = {
            "attempt": int(payload.get("attempt", 0)),
            "max_retries": int(payload.get("max_retries", 3)),
            **payload,
        }
        encoded = self._validate_payload_size(enriched)

        with self._lock:
            client = self._client

        if client is not None:
            try:
                q_key = self._q_key(queue_name)
                length = int(client.rpush(q_key, encoded))
                if length > self._max_len:
                    # Keep newest max_len items (drop oldest)
                    client.ltrim(q_key, length - self._max_len, -1)
                    with self._lock:
                        self._dropped_tasks += length - self._max_len
                return True
            except Exception as exc:
                self._handle_redis_disconnect(exc)

        with self._lock:
            q = self._local_queues.setdefault(queue_name, deque(maxlen=self._max_len))
            if len(q) >= self._max_len:
                self._dropped_tasks += 1
            q.append(encoded)
            return True

    def dequeue(self, queue_name: str) -> dict[str, Any] | None:
        """Pop the oldest item from queue_name, or return None if empty."""
        with self._lock:
            client = self._client

        if client is not None:
            try:
                raw = client.lpop(self._q_key(queue_name))
                return json.loads(raw) if raw else None
            except Exception as exc:
                self._handle_redis_disconnect(exc)

        with self._lock:
            q = self._local_queues.get(queue_name)
            if not q:
                return None
            return json.loads(q.popleft())

    def fail_task(self, queue_name: str, payload: dict[str, Any], error: str) -> str:
        """Retry failed task up to max_retries, then move to dead_letter queue."""
        attempt = int(payload.get("attempt", 0)) + 1
        max_retries = int(payload.get("max_retries", 3))
        updated = {**payload, "attempt": attempt, "last_error": error}

        if attempt < max_retries:
            with self._lock:
                self._retried_tasks += 1
            self.enqueue(queue_name, updated)
            return "requeued"

        with self._lock:
            self._failed_tasks += 1
        self.enqueue("dead_letter", {**updated, "source_queue": queue_name})
        return "dead_letter"

    def queue_length(self, queue_name: str) -> int:
        with self._lock:
            client = self._client
        if client is not None:
            try:
                return int(client.llen(self._q_key(queue_name)))
            except Exception as exc:
                self._handle_redis_disconnect(exc)
        with self._lock:
            q = self._local_queues.get(queue_name)
            return len(q) if q is not None else 0

    def set_cache(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store JSON-serializable dashboard/camera status in cache with TTL."""
        ttl = max(1, int(ttl_seconds or self._settings.redis_cache_ttl_seconds))
        encoded = json.dumps(value, default=str)

        with self._lock:
            client = self._client
        if client is not None:
            try:
                client.setex(self._c_key(key), ttl, encoded)
                return
            except Exception as exc:
                self._handle_redis_disconnect(exc)

        with self._lock:
            self._local_cache[key] = (time.monotonic() + ttl, encoded)

    def get_cache(self, key: str) -> Any | None:
        """Retrieve a cached JSON value or None if missing/expired."""
        with self._lock:
            client = self._client
        if client is not None:
            try:
                raw = client.get(self._c_key(key))
                return json.loads(raw) if raw else None
            except Exception as exc:
                self._handle_redis_disconnect(exc)

        with self._lock:
            entry = self._local_cache.get(key)
            if entry is None:
                return None
            expires_at, encoded = entry
            if time.monotonic() >= expires_at:
                self._local_cache.pop(key, None)
                return None
            return json.loads(encoded)

    def delete_cache(self, key: str) -> None:
        with self._lock:
            client = self._client
        if client is not None:
            try:
                client.delete(self._c_key(key))
            except Exception as exc:
                self._handle_redis_disconnect(exc)
        with self._lock:
            self._local_cache.pop(key, None)

    def get_health(self) -> dict[str, Any]:
        """Return broker mode, queue lengths, retry/DLQ stats, and last error."""
        queues = {name: self.queue_length(name) for name in self.KNOWN_QUEUES}
        with self._lock:
            return {
                "status": "healthy" if self._mode == "redis" else "fallback_local",
                "mode": self._mode,
                "redis_configured": bool((self._settings.redis_url or "").strip()),
                "max_queue_length": self._max_len,
                "queues": queues,
                "dropped_tasks": self._dropped_tasks,
                "retried_tasks": self._retried_tasks,
                "failed_tasks": self._failed_tasks,
                "last_error": self._last_error,
            }

    def _handle_redis_disconnect(self, exc: Exception) -> None:
        logger.warning("Redis operation failed (%s); falling back to local mode.", exc)
        with self._lock:
            self._client = None
            self._mode = "fallback_local"
            self._last_error = str(exc)
