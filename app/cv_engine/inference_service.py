"""Shared batched AI inference service with bounded frame queue for multi-camera scale."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import FramePacket
from app.cv_engine.detector import BaseDetector, Detection, TemporalConfirmationFilter, create_detector

logger = logging.getLogger("cityscan.cv_engine.inference_service")


@dataclass(slots=True)
class QueuedFrame:
    """Frame task waiting in the shared inference queue."""

    packet: FramePacket
    camera_location: str
    enqueued_mono: float = field(default_factory=time.monotonic)


@dataclass(slots=True)
class EnqueueResult:
    """Outcome of submitting a frame to the bounded inference queue."""

    accepted: bool
    dropped_camera_id: str | None = None
    queue_depth: int = 0


class BoundedFrameQueue:
    """Thread-safe bounded frame queue with drop-oldest overload protection."""

    def __init__(self, max_size: int = 256) -> None:
        self._max_size = max(1, int(max_size))
        self._items: deque[QueuedFrame] = deque()
        self._cond = threading.Condition()
        self._closed = False

        self.enqueued_total: int = 0
        self.dropped_total: int = 0
        self.peak_depth: int = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    def size(self) -> int:
        with self._cond:
            return len(self._items)

    def put_drop_oldest(self, item: QueuedFrame) -> EnqueueResult:
        """Enqueue a frame without blocking capture threads; evict oldest on overload."""
        dropped_cam: str | None = None
        with self._cond:
            if self._closed:
                return EnqueueResult(accepted=False, queue_depth=len(self._items))
            if len(self._items) >= self._max_size:
                evicted = self._items.popleft()
                dropped_cam = evicted.packet.camera_id
                self.dropped_total += 1
            self._items.append(item)
            self.enqueued_total += 1
            depth = len(self._items)
            if depth > self.peak_depth:
                self.peak_depth = depth
            self._cond.notify(1)
            return EnqueueResult(accepted=True, dropped_camera_id=dropped_cam, queue_depth=depth)

    def get_batch(self, max_batch: int, timeout_seconds: float) -> list[QueuedFrame]:
        """Wait for at least one frame, then collect up to max_batch within timeout."""
        limit = max(1, int(max_batch))
        deadline = time.monotonic() + max(0.005, float(timeout_seconds))

        with self._cond:
            while not self._items and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                self._cond.wait(timeout=remaining)

            if not self._items:
                return []

            batch: list[QueuedFrame] = [self._items.popleft()]
            # Coalesce additional queued frames briefly for higher batch utilization
            while len(batch) < limit and not self._closed:
                if self._items:
                    batch.append(self._items.popleft())
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(remaining, 0.005))
                if not self._items:
                    break
            return batch

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def reopen(self) -> None:
        with self._cond:
            self._closed = False


InferenceResultCallback = Callable[[FramePacket, str, list[Detection]], None]
FrameDropCallback = Callable[[str], None]


class SharedInferenceService:
    """Pool of AI inference workers loading the model once per worker and batching frames."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        detector: BaseDetector | None = None,
        detector_factory: Callable[[], BaseDetector] | None = None,
        on_result: InferenceResultCallback | None = None,
        on_frame_dropped: FrameDropCallback | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._shared_detector = detector
        self._detector_factory = detector_factory or (lambda: create_detector(self._settings))
        self._on_result = on_result
        self._on_frame_dropped = on_frame_dropped

        self._queue = BoundedFrameQueue(max_size=self._settings.frame_queue_max_size)
        self._temporal_filter = TemporalConfirmationFilter(
            confirmation_frames=self._settings.detection_confirmation_frames,
            window_seconds=self._settings.detection_confirmation_window_seconds,
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._workers: list[threading.Thread] = []
        self._worker_detectors: list[BaseDetector] = []
        self._started_at_mono: float | None = None

        # Metrics
        self._processed_frames: int = 0
        self._batches_executed: int = 0
        self._failed_batches: int = 0
        self._detections_total: int = 0
        self._latency_samples_ms: deque[float] = deque(maxlen=500)
        self._last_inference_at: datetime | None = None

    def set_on_result(self, callback: InferenceResultCallback | None) -> None:
        self._on_result = callback

    def set_on_frame_dropped(self, callback: FrameDropCallback | None) -> None:
        self._on_frame_dropped = callback

    @property
    def is_running(self) -> bool:
        with self._lock:
            return any(t.is_alive() for t in self._workers) and not self._stop_event.is_set()

    @property
    def detector_ready(self) -> bool:
        with self._lock:
            if self._worker_detectors:
                return any(d.is_ready for d in self._worker_detectors)
            if self._shared_detector is not None:
                return self._shared_detector.is_ready
            return False

    @property
    def model_name(self) -> str:
        with self._lock:
            if self._worker_detectors:
                return self._worker_detectors[0].model_name
            if self._shared_detector is not None:
                return self._shared_detector.model_name
            return "uninitialized"

    def start(self) -> None:
        """Load one detector per inference worker and start shared batch processing."""
        with self._lock:
            if self._workers and any(t.is_alive() for t in self._workers):
                return

            self._stop_event.clear()
            self._queue.reopen()
            self._started_at_mono = time.monotonic()

            worker_count = max(1, int(self._settings.inference_workers))
            self._worker_detectors = []
            self._workers = []

            for idx in range(worker_count):
                det = (
                    self._shared_detector
                    if self._shared_detector is not None
                    else self._detector_factory()
                )
                self._worker_detectors.append(det)
                thread = threading.Thread(
                    target=self._worker_loop,
                    args=(idx, det),
                    name=f"cityscan-infer-{idx}",
                    daemon=False,
                )
                thread.start()
                self._workers.append(thread)

        logger.info(
            "SharedInferenceService started (%d worker(s), batch_size=%d, queue_max=%d, model=%s, ready=%s).",
            len(self._workers),
            self._settings.inference_batch_size,
            self._queue.max_size,
            self.model_name,
            self.detector_ready,
        )

    def stop(self, timeout: float = 10.0) -> None:
        """Drain remaining work or stop cleanly within timeout."""
        self._stop_event.set()
        self._queue.close()

        with self._lock:
            workers = list(self._workers)

        deadline = time.monotonic() + max(0.5, float(timeout))
        for thread in workers:
            remaining = max(0.05, deadline - time.monotonic())
            thread.join(timeout=remaining)

        with self._lock:
            self._workers = []
        logger.info("SharedInferenceService stopped.")

    def submit(self, packet: FramePacket, camera_location: str) -> EnqueueResult:
        """Queue a captured frame for shared batched inference (non-blocking)."""
        res = self._queue.put_drop_oldest(
            QueuedFrame(packet=packet, camera_location=camera_location)
        )
        if res.dropped_camera_id and self._on_frame_dropped is not None:
            try:
                self._on_frame_dropped(res.dropped_camera_id)
            except Exception:
                pass
        return res

    def infer_now(self, packet: FramePacket) -> list[Detection]:
        """Run synchronous detection on a single frame (for run_once and verification)."""
        det = self._get_sync_detector()
        t0 = time.perf_counter()
        raw = det.detect_raw(packet)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        confirmed = self._temporal_filter.filter(
            camera_id=packet.camera_id,
            captured_at=packet.captured_at,
            detections=raw,
        )
        with self._lock:
            self._processed_frames += 1
            self._batches_executed += 1
            self._detections_total += len(confirmed)
            self._latency_samples_ms.append(elapsed_ms)
            self._last_inference_at = datetime.now(timezone.utc)
        return confirmed

    def get_stats(self) -> dict[str, Any]:
        """Return live throughput, queue depth, drop counters, and latency stats."""
        with self._lock:
            samples = list(self._latency_samples_ms)
            avg_ms = round(sum(samples) / len(samples), 2) if samples else 0.0
            p95_ms = 0.0
            if samples:
                ordered = sorted(samples)
                idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
                p95_ms = round(ordered[idx], 2)

            elapsed_s = (
                max(0.001, time.monotonic() - self._started_at_mono)
                if self._started_at_mono is not None
                else 0.0
            )
            throughput_fps = round(self._processed_frames / elapsed_s, 2) if elapsed_s > 0 else 0.0
            return {
                "is_running": self.is_running,
                "worker_count": len(self._worker_detectors) or self._settings.inference_workers,
                "batch_size": self._settings.inference_batch_size,
                "detector_ready": self.detector_ready,
                "detector_model": self.model_name,
                "queue_depth": self._queue.size(),
                "queue_max_size": self._queue.max_size,
                "peak_queue_depth": self._queue.peak_depth,
                "enqueued_frames": self._queue.enqueued_total,
                "dropped_frames": self._queue.dropped_total,
                "processed_frames": self._processed_frames,
                "batches_executed": self._batches_executed,
                "failed_batches": self._failed_batches,
                "detections_total": self._detections_total,
                "avg_latency_ms": avg_ms,
                "p95_latency_ms": p95_ms,
                "throughput_fps": throughput_fps,
                "last_inference_at": (
                    self._last_inference_at.isoformat() if self._last_inference_at else None
                ),
            }

    def _get_sync_detector(self) -> BaseDetector:
        with self._lock:
            if self._worker_detectors:
                return self._worker_detectors[0]
            if self._shared_detector is None:
                self._shared_detector = self._detector_factory()
            return self._shared_detector

    def _worker_loop(self, worker_idx: int, detector: BaseDetector) -> None:
        batch_size = max(1, int(self._settings.inference_batch_size))
        timeout_s = max(0.005, float(self._settings.inference_batch_timeout_ms) / 1000.0)

        while not self._stop_event.is_set() or self._queue.size() > 0:
            batch = self._queue.get_batch(max_batch=batch_size, timeout_seconds=timeout_s)
            if not batch:
                if self._stop_event.is_set():
                    break
                continue

            packets = [item.packet for item in batch]
            t0 = time.perf_counter()
            try:
                raw_batch = detector.detect_raw_batch(packets)
                batch_ms = (time.perf_counter() - t0) * 1000.0
                per_frame_ms = batch_ms / max(1, len(packets))
            except Exception as exc:
                logger.error(
                    "Inference worker %d batch failure (size=%d): %s",
                    worker_idx,
                    len(packets),
                    exc,
                )
                with self._lock:
                    self._failed_batches += 1
                continue

            confirmed_count = 0
            apply_temporal = getattr(detector, "uses_temporal_confirmation", False)
            for item, raw_dets in zip(batch, raw_batch):
                confirmed = (
                    self._temporal_filter.filter(
                        camera_id=item.packet.camera_id,
                        captured_at=item.packet.captured_at,
                        detections=raw_dets,
                    )
                    if apply_temporal
                    else raw_dets
                )
                confirmed_count += len(confirmed)
                if self._on_result is not None:
                    try:
                        self._on_result(item.packet, item.camera_location, confirmed)
                    except Exception as exc:
                        logger.error(
                            "Result callback failed for camera %s: %s",
                            item.packet.camera_id,
                            exc,
                        )

            with self._lock:
                self._processed_frames += len(batch)
                self._batches_executed += 1
                self._detections_total += confirmed_count
                self._latency_samples_ms.append(per_frame_ms)
                self._last_inference_at = datetime.now(timezone.utc)
