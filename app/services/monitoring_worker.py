"""Continuous background monitoring service with decoupled capture and shared batched inference."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import cv2

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import FramePacket
from app.cv_engine.detector import BaseDetector, Detection, create_detector, draw_detections
from app.cv_engine.inference_service import SharedInferenceService
from app.security import redact_credentials
from app.services.camera_manager import CameraManager
from app.services.incident_service import IncidentService

logger = logging.getLogger("cityscan.services.monitoring_worker")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class CameraWorkerMetrics:
    """Per-camera monitoring counters and status."""

    frames_sampled: int = 0
    detections_count: int = 0
    incidents_created: int = 0
    duplicates_suppressed: int = 0
    errors: int = 0
    last_sampled_at: datetime | None = None
    last_error: str | None = None


@dataclass
class MonitoringStats:
    """Aggregate statistics exposed for health checks and dashboards."""

    is_running: bool = False
    started_at: datetime | None = None
    frames_sampled: int = 0
    detections_count: int = 0
    incidents_created: int = 0
    duplicates_suppressed: int = 0
    camera_errors: int = 0
    last_cycle_at: datetime | None = None
    last_detection_at: datetime | None = None
    per_camera: dict[str, CameraWorkerMetrics] = field(default_factory=dict)


class MonitoringWorker:
    """Continuously samples active cameras and dispatches frames to SharedInferenceService."""

    def __init__(
        self,
        camera_manager: CameraManager,
        incident_service: IncidentService,
        detector: BaseDetector | None = None,
        settings: Settings | None = None,
        notification_service=None,
        inference_service: SharedInferenceService | None = None,
    ) -> None:
        self._camera_manager = camera_manager
        self._incident_service = incident_service
        self._settings = settings or get_settings()
        self._detector: BaseDetector = detector or create_detector(self._settings)
        self._notification_service = notification_service

        if inference_service is not None:
            self._inference_service = inference_service
            self._inference_service.set_on_result(self._handle_inference_result)
            self._inference_service.set_on_frame_dropped(self._camera_manager.record_dropped_frame)
        else:
            # Share explicit test/injected detector or let each worker load its own model once
            self._inference_service = SharedInferenceService(
                settings=self._settings,
                detector=detector,
                detector_factory=None if detector is not None else (lambda: create_detector(self._settings)),
                on_result=self._handle_inference_result,
                on_frame_dropped=self._camera_manager.record_dropped_frame,
            )

        self._state_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._coordinator_thread: threading.Thread | None = None
        self._executor: ThreadPoolExecutor | None = None

        self._in_flight: dict[str, Future[dict[str, int]]] = {}
        self._next_sample_at: dict[str, float] = {}
        self._last_sync_mono: float = 0.0
        self._stats = MonitoringStats()

    @property
    def inference_service(self) -> SharedInferenceService:
        return self._inference_service

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return (
                self._coordinator_thread is not None
                and self._coordinator_thread.is_alive()
                and not self._stop_event.is_set()
            )

    def start(self) -> None:
        """Start shared AI inference workers and continuous multi-camera sampling."""
        with self._state_lock:
            if self._coordinator_thread is not None and self._coordinator_thread.is_alive():
                logger.info("MonitoringWorker is already running.")
                return

            self._stop_event.clear()
            self._next_sample_at.clear()
            self._in_flight.clear()
            self._last_sync_mono = 0.0
            self._stats.is_running = True
            self._stats.started_at = _utc_now()

            self._inference_service.start()
            self._executor = ThreadPoolExecutor(
                max_workers=self._settings.monitoring_max_workers,
                thread_name_prefix="cityscan-cam",
            )
            self._coordinator_thread = threading.Thread(
                target=self._run_loop,
                name="cityscan-monitor-coordinator",
                daemon=False,
            )
            self._coordinator_thread.start()

        logger.info(
            "MonitoringWorker started (default_interval=%.2fs, capture_workers=%d, infer_workers=%d, detector=%s, ready=%s).",
            self._settings.camera_sampling_interval_seconds,
            self._settings.monitoring_max_workers,
            self._settings.inference_workers,
            self._inference_service.model_name,
            self._inference_service.detector_ready,
        )

    def stop(self, timeout: float = 10.0) -> None:
        """Gracefully stop capture threads, drain inference workers, and disconnect cameras."""
        logger.info("Stopping MonitoringWorker...")
        self._stop_event.set()

        with self._state_lock:
            coord = self._coordinator_thread
            executor = self._executor

        if coord is not None and coord.is_alive():
            coord.join(timeout=timeout)

        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)

        self._inference_service.stop(timeout=timeout)
        self._camera_manager.disconnect_all()

        with self._state_lock:
            self._coordinator_thread = None
            self._executor = None
            self._in_flight.clear()
            self._stats.is_running = False

        logger.info("MonitoringWorker stopped cleanly.")

    def run_once(self, camera_ids: list[str] | None = None) -> dict[str, int]:
        """Run one synchronous concurrent sampling + inference pass across active cameras."""
        self._camera_manager.sync_streams_from_db()
        specs = self._camera_manager.get_active_specs()
        if camera_ids is not None:
            target_set = set(camera_ids)
            specs = [spec for spec in specs if spec.id in target_set]

        summary = {
            "sampled": 0,
            "detections": 0,
            "incidents_created": 0,
            "duplicates_suppressed": 0,
            "errors": 0,
        }
        if not specs:
            return summary

        with ThreadPoolExecutor(
            max_workers=min(len(specs), self._settings.monitoring_max_workers),
            thread_name_prefix="cityscan-once",
        ) as pool:
            futures = [
                pool.submit(self._process_camera_sync, spec.id, spec.location, spec.sampling_interval_seconds)
                for spec in specs
            ]
            wait_futures(futures)
            for fut in futures:
                res = fut.result()
                for key in summary:
                    summary[key] += res.get(key, 0)

        with self._state_lock:
            self._stats.last_cycle_at = _utc_now()
        return summary

    def get_stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of worker, inference, and per-camera metrics."""
        health_by_id = {h.camera_id: h for h in self._camera_manager.get_all_health()}
        infer_stats = self._inference_service.get_stats()
        with self._state_lock:
            per_camera: dict[str, dict[str, Any]] = {}
            all_ids = set(self._stats.per_camera.keys()) | set(health_by_id.keys())
            for cam_id in sorted(all_ids):
                metrics = self._stats.per_camera.get(cam_id, CameraWorkerMetrics())
                health = health_by_id.get(cam_id)
                per_camera[cam_id] = {
                    "frames_sampled": metrics.frames_sampled,
                    "detections_count": metrics.detections_count,
                    "incidents_created": metrics.incidents_created,
                    "duplicates_suppressed": metrics.duplicates_suppressed,
                    "errors": metrics.errors,
                    "dropped_frames": health.dropped_frames if health else 0,
                    "last_sampled_at": (
                        metrics.last_sampled_at.isoformat() if metrics.last_sampled_at else None
                    ),
                    "last_error": metrics.last_error,
                    "connection_status": health.connection_status if health else "unknown",
                    "is_simulated": health.is_simulated if health else False,
                    "camera_group": health.camera_group if health else "default",
                    "ingestion_backend": health.ingestion_backend if health else "opencv",
                    "active_backend": health.active_backend if health else "none",
                    "reconnect_count": health.reconnect_count if health else 0,
                }

            return {
                "is_running": self._stats.is_running,
                "started_at": (
                    self._stats.started_at.isoformat() if self._stats.started_at else None
                ),
                "detector_model": infer_stats["detector_model"] if self._stats.is_running else self._detector.model_name,
                "detector_ready": infer_stats["detector_ready"] if self._stats.is_running else self._detector.is_ready,
                "sampling_interval_seconds": self._settings.camera_sampling_interval_seconds,
                "frames_sampled": self._stats.frames_sampled,
                "detections_count": self._stats.detections_count,
                "incidents_created": self._stats.incidents_created,
                "duplicates_suppressed": self._stats.duplicates_suppressed,
                "camera_errors": self._stats.camera_errors,
                "last_cycle_at": (
                    self._stats.last_cycle_at.isoformat() if self._stats.last_cycle_at else None
                ),
                "last_detection_at": (
                    self._stats.last_detection_at.isoformat()
                    if self._stats.last_detection_at
                    else None
                ),
                "inference": infer_stats,
                "per_camera": per_camera,
            }

    def _run_loop(self) -> None:
        tick = self._settings.monitoring_poll_tick_seconds
        while not self._stop_event.is_set():
            try:
                self._dispatch_due_cameras()
            except Exception as exc:
                logger.exception(
                    "Unexpected coordinator loop error: %s",
                    redact_credentials(str(exc)),
                )
            self._stop_event.wait(tick)

    def _dispatch_due_cameras(self) -> None:
        now_mono = time.monotonic()
        if (now_mono - self._last_sync_mono) >= self._settings.camera_sync_interval_seconds:
            self._camera_manager.sync_streams_from_db()
            self._last_sync_mono = now_mono

        specs = self._camera_manager.get_active_specs()

        with self._state_lock:
            completed_ids = [cam_id for cam_id, fut in self._in_flight.items() if fut.done()]
            for cam_id in completed_ids:
                fut = self._in_flight.pop(cam_id)
                try:
                    fut.result()
                except Exception as exc:
                    logger.error(
                        "Camera %s capture task failed: %s",
                        cam_id,
                        redact_credentials(str(exc)),
                    )

            executor = self._executor
            if executor is None or self._stop_event.is_set():
                return

            dispatched = False
            for spec in specs:
                if spec.id in self._in_flight:
                    continue
                due_at = self._next_sample_at.get(spec.id, 0.0)
                if now_mono < due_at:
                    continue

                interval = (
                    float(spec.sampling_interval_seconds)
                    if spec.sampling_interval_seconds > 0
                    else self._settings.camera_sampling_interval_seconds
                )
                self._next_sample_at[spec.id] = now_mono + interval
                self._in_flight[spec.id] = executor.submit(
                    self._capture_and_enqueue,
                    spec.id,
                    spec.location,
                    interval,
                )
                dispatched = True

            if dispatched:
                self._stats.last_cycle_at = _utc_now()

    def _capture_and_enqueue(
        self,
        camera_id: str,
        camera_location: str,
        sampling_interval: float,
    ) -> dict[str, int]:
        counts = {"sampled": 0, "errors": 0}
        try:
            packet = self._capture_packet(camera_id, camera_location, sampling_interval)
            if packet is None:
                counts["errors"] = 1
                return counts

            counts["sampled"] = 1
            self._record_camera_sampled(camera_id)
            self._inference_service.submit(packet, camera_location)
            return counts
        except Exception as exc:
            counts["errors"] = 1
            safe_err = redact_credentials(str(exc))
            logger.exception("Unhandled capture error for camera %s: %s", camera_id, safe_err)
            self._record_camera_error(camera_id, safe_err)
            return counts

    def _process_camera_sync(
        self,
        camera_id: str,
        camera_location: str,
        sampling_interval: float,
    ) -> dict[str, int]:
        counts = {
            "sampled": 0,
            "detections": 0,
            "incidents_created": 0,
            "duplicates_suppressed": 0,
            "errors": 0,
        }
        try:
            packet = self._capture_packet(camera_id, camera_location, sampling_interval)
            if packet is None:
                counts["errors"] = 1
                return counts

            counts["sampled"] = 1
            self._record_camera_sampled(camera_id)
            detections = self._detector.detect(packet)
            det_counts = self._handle_inference_result(packet, camera_location, detections)
            counts["detections"] = det_counts["detections"]
            counts["incidents_created"] = det_counts["incidents_created"]
            counts["duplicates_suppressed"] = det_counts["duplicates_suppressed"]
            return counts
        except Exception as exc:
            counts["errors"] = 1
            safe_err = redact_credentials(str(exc))
            logger.exception("Unhandled error processing camera %s: %s", camera_id, safe_err)
            self._record_camera_error(camera_id, safe_err)
            return counts

    def _capture_packet(
        self,
        camera_id: str,
        camera_location: str,
        sampling_interval: float,
    ) -> FramePacket | None:
        packet = self._camera_manager.read_frame(camera_id, auto_reconnect=True)
        if packet is not None:
            return packet

        health = self._camera_manager.get_health(camera_id)
        err_msg = health.last_error if health else "Frame unavailable"
        self._record_camera_error(camera_id, err_msg or "Frame unavailable")
        if (
            self._notification_service is not None
            and health is not None
            and health.connection_status == "offline"
        ):
            try:
                self._notification_service.notify_camera_offline(
                    camera_id=camera_id,
                    location=camera_location,
                    error_message=err_msg or "Camera offline",
                )
            except Exception as exc:
                logger.error("Failed sending camera_offline alert for %s: %s", camera_id, exc)

        with self._state_lock:
            cooldown = max(sampling_interval, self._settings.camera_offline_retry_seconds)
            self._next_sample_at[camera_id] = time.monotonic() + cooldown
        return None

    def _handle_inference_result(
        self,
        packet: FramePacket,
        camera_location: str,
        detections: list[Detection],
    ) -> dict[str, int]:
        counts = {"detections": len(detections), "incidents_created": 0, "duplicates_suppressed": 0}
        try:
            cam_label = (
                f"{packet.camera_id} [SIMULATED CCTV]"
                if packet.is_simulated
                else packet.camera_id
            )
            annotated = draw_detections(
                packet.frame,
                detections,
                camera_id=cam_label,
                captured_at=packet.captured_at,
                extra_label=f"Detections:{len(detections)}",
            )
            ok_enc, buf = cv2.imencode(".jpg", annotated)
            if ok_enc:
                self._camera_manager.update_annotated_preview(packet.camera_id, buf.tobytes())
        except Exception as exc:
            logger.debug("Annotated preview update skipped for %s: %s", packet.camera_id, exc)

        if detections:
            logger.info(
                "Detected %d issue(s) on camera=%s location=%r (simulated=%s).",
                len(detections),
                packet.camera_id,
                camera_location,
                packet.is_simulated,
            )
            results = self._incident_service.record_detections(
                packet=packet,
                camera_location=camera_location,
                detections=detections,
            )
            for res in results:
                if res.created:
                    counts["incidents_created"] += 1
                else:
                    counts["duplicates_suppressed"] += 1

        self._record_inference_metrics(packet.camera_id, counts)
        return counts

    def _record_camera_sampled(self, camera_id: str) -> None:
        now = _utc_now()
        with self._state_lock:
            metrics = self._stats.per_camera.setdefault(camera_id, CameraWorkerMetrics())
            metrics.frames_sampled += 1
            metrics.last_sampled_at = now
            metrics.last_error = None
            self._stats.frames_sampled += 1
            self._stats.last_cycle_at = now

    def _record_inference_metrics(self, camera_id: str, counts: dict[str, int]) -> None:
        now = _utc_now()
        with self._state_lock:
            metrics = self._stats.per_camera.setdefault(camera_id, CameraWorkerMetrics())
            metrics.detections_count += counts["detections"]
            metrics.incidents_created += counts["incidents_created"]
            metrics.duplicates_suppressed += counts["duplicates_suppressed"]

            self._stats.detections_count += counts["detections"]
            self._stats.incidents_created += counts["incidents_created"]
            self._stats.duplicates_suppressed += counts["duplicates_suppressed"]
            if counts["detections"] > 0:
                self._stats.last_detection_at = now

    def _record_camera_error(self, camera_id: str, error_message: str) -> None:
        with self._state_lock:
            metrics = self._stats.per_camera.setdefault(camera_id, CameraWorkerMetrics())
            metrics.errors += 1
            metrics.last_error = redact_credentials(error_message)
            self._stats.camera_errors += 1
            self._stats.last_cycle_at = _utc_now()
