"""Persistent 24-hour verification scheduler and automated verification service."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import FramePacket
from app.cv_engine.detector import BaseDetector, Detection, UnconfiguredModelDetector, draw_detections
from app.database.models import (
    Camera,
    Incident,
    IncidentStatus,
    ScheduledJob,
    Verification,
    VerificationOutcome,
    ensure_utc,
    utc_now,
)
from app.database.session import session_scope
from app.services.camera_manager import CameraManager

logger = logging.getLogger("cityscan.services.verification_service")


def assess_frame_quality(frame: np.ndarray) -> tuple[bool, str]:
    """Check whether a captured frame is bright and sharp enough for reliable verification."""
    if frame is None or frame.size == 0:
        return False, "Empty frame"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if mean_brightness < 12.0:
        return False, f"Poor visibility: frame too dark (mean={mean_brightness:.1f})"
    if mean_brightness > 250.0 and contrast_std < 3.0:
        return False, f"Poor visibility: frame washed out (mean={mean_brightness:.1f})"
    if contrast_std < 3.0 and lap_var < 2.0:
        return False, f"Possible occlusion or blank feed (std={contrast_std:.1f}, sharp={lap_var:.1f})"
    return True, "ok"


def compare_evidence_frames(
    original_evidence_path: str | Path,
    new_frame: np.ndarray,
    original_bboxes_json: str | None = None,
) -> float | None:
    """Compare HSV histogram similarity (0..1) between original evidence and fresh observation."""
    path = Path(original_evidence_path)
    if not path.is_file():
        return None
    orig = cv2.imread(str(path))
    if orig is None or new_frame is None:
        return None

    target_orig = orig
    target_new = new_frame
    if original_bboxes_json:
        try:
            boxes = json.loads(original_bboxes_json)
            if boxes and isinstance(boxes[0], list) and len(boxes[0]) == 4:
                x1, y1, x2, y2 = [int(v) for v in boxes[0]]
                h, w = orig.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 + 4 and y2 > y1 + 4 and new_frame.shape[:2] == orig.shape[:2]:
                    target_orig = orig[y1:y2, x1:x2]
                    target_new = new_frame[y1:y2, x1:x2]
        except Exception:
            pass

    hsv_orig = cv2.cvtColor(target_orig, cv2.COLOR_BGR2HSV)
    hsv_new = cv2.cvtColor(target_new, cv2.COLOR_BGR2HSV)
    hist_orig = cv2.calcHist([hsv_orig], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist_new = cv2.calcHist([hsv_new], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist_orig, hist_orig, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_new, hist_new, 0, 1, cv2.NORM_MINMAX)
    score = float(cv2.compareHist(hist_orig, hist_new, cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, (score + 1.0) / 2.0))


class VerificationService:
    """Executes persistent 24-hour verification jobs and admin resolution workflows."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        camera_manager: CameraManager,
        detector: BaseDetector | None = None,
        settings: Settings | None = None,
        on_verification_completed: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        storage_service=None,
    ) -> None:
        self._session_factory = session_factory
        self._camera_manager = camera_manager
        self._settings = settings or get_settings()
        self._detector = detector or UnconfiguredModelDetector(self._settings.yolo_model_path)
        self._on_verification_completed = on_verification_completed
        self._sleep = sleep_fn
        self._storage_service = storage_service
        self._lock = threading.RLock()

    def set_on_verification_completed(
        self,
        callback: Callable[[dict[str, Any], dict[str, Any]], None] | None,
    ) -> None:
        self._on_verification_completed = callback

    def schedule_verification(
        self,
        incident_id: str,
        scheduled_at: datetime,
        job_type: str = "verification_24h",
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Persist a verification job in SQLite while preventing duplicate active jobs."""
        due_utc = ensure_utc(scheduled_at)
        with session_scope(self._session_factory) as session:
            existing = session.scalars(
                select(ScheduledJob).where(
                    ScheduledJob.incident_id == incident_id,
                    ScheduledJob.job_type == job_type,
                    ScheduledJob.status.in_(("pending", "running")),
                )
            ).first()
            if existing is not None:
                return existing.to_dict()

            job = ScheduledJob(
                id=f"job-{uuid.uuid4().hex[:12]}",
                incident_id=incident_id,
                job_type=job_type,
                scheduled_at=due_utc,
                status="pending",
                attempts=0,
                max_attempts=max(1, max_attempts or self._settings.verification_max_retries),
            )
            session.add(job)
            session.flush()
            return job.to_dict()

    def recover_due_jobs(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Find all pending or crash-interrupted jobs whose scheduled_at <= now."""
        current = ensure_utc(now or utc_now())
        with session_scope(self._session_factory) as session:
            jobs = session.scalars(
                select(ScheduledJob)
                .where(ScheduledJob.status.in_(("pending", "running")))
                .order_by(ScheduledJob.scheduled_at.asc())
            ).all()
            due: list[dict[str, Any]] = []
            for job in jobs:
                if ensure_utc(job.scheduled_at) <= current:
                    if job.status == "running":
                        job.status = "pending"
                    due.append(job.to_dict())
            session.flush()
            return due

    def run_pending_verifications(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Execute all due/overdue verification jobs persisted in SQLite."""
        due_jobs = self.recover_due_jobs(now=now)
        results: list[dict[str, Any]] = []
        for job_dict in due_jobs:
            results.append(self.execute_job(str(job_dict["id"])))
        return results

    def execute_job(self, job_id: str) -> dict[str, Any]:
        """Run a single verification job, capture fresh frames, compare, and update DB."""
        with self._lock:
            now = utc_now()
            with session_scope(self._session_factory) as session:
                job = session.get(ScheduledJob, job_id)
                if job is None:
                    raise KeyError(f"ScheduledJob {job_id!r} not found.")
                incident = session.get(Incident, job.incident_id)
                if incident is None:
                    job.status = "cancelled"
                    job.last_error = "Parent incident no longer exists."
                    session.flush()
                    return {"job": job.to_dict(), "verification": None, "incident": None}

                job.status = "running"
                job.attempts += 1
                session.flush()

                attempt_num = job.attempts
                max_attempts = job.max_attempts
                incident_data = incident.to_dict()

            camera_id = str(incident_data["camera_id"])
            category = str(incident_data["category"])

            # Capture fresh frames without tearing down an already-connected live stream
            self._camera_manager.sync_streams_from_db()
            health = self._camera_manager.get_health(camera_id)
            connected = (
                True
                if (health is not None and health.connection_status == "connected")
                else self._camera_manager.connect_camera(camera_id)
            )
            packets: list[FramePacket] = []
            if connected:
                sample_count = max(1, self._settings.verification_sample_frames)
                for idx in range(sample_count):
                    pkt = self._camera_manager.read_frame(camera_id, auto_reconnect=True)
                    if pkt is not None:
                        packets.append(pkt)
                    if idx + 1 < sample_count and self._settings.verification_frame_delay_seconds > 0:
                        self._sleep(self._settings.verification_frame_delay_seconds)

            if not packets:
                return self._handle_camera_unavailable(
                    job_id=job_id,
                    incident_id=str(incident_data["id"]),
                    camera_id=camera_id,
                    attempt_num=attempt_num,
                    max_attempts=max_attempts,
                    now=now,
                )

            usable_packets: list[FramePacket] = []
            quality_notes: list[str] = []
            for pkt in packets:
                ok, reason = assess_frame_quality(pkt.frame)
                if ok:
                    usable_packets.append(pkt)
                else:
                    quality_notes.append(reason)

            # Evaluate detections across all usable frames
            matching_detections: list[Detection] = []
            representative_packet = usable_packets[0] if usable_packets else packets[0]
            best_packet = representative_packet
            best_frame_detections: list[Detection] = []

            if self._detector.is_ready and usable_packets:
                for pkt in usable_packets:
                    dets = self._detector.detect_raw(pkt)
                    cat_dets = [d for d in dets if d.category == category]
                    if cat_dets:
                        matching_detections.extend(cat_dets)
                        best_packet = pkt
                        best_frame_detections = cat_dets

            similarity = compare_evidence_frames(
                original_evidence_path=str(incident_data["evidence_path"]),
                new_frame=best_packet.frame,
                original_bboxes_json=incident_data.get("bbox_json"),  # type: ignore[arg-type]
            )

            verify_orig_path, verify_ann_path = self._save_verification_evidence(
                packet=best_packet,
                incident_id=str(incident_data["id"]),
                attempt_num=attempt_num,
                detections=best_frame_detections,
            )

            min_usable = max(1, min(2, self._settings.verification_sample_frames))
            if not self._detector.is_ready:
                outcome = VerificationOutcome.UNCERTAIN.value
                confidence = None
                notes = "Verification uncertain: AI detection model is not loaded."
                new_status = IncidentStatus.IN_PROGRESS.value
                review_status = "pending_review"
                resolved_at = None
            elif len(usable_packets) < min_usable:
                outcome = VerificationOutcome.UNCERTAIN.value
                confidence = None
                notes = (
                    f"Verification uncertain: only {len(usable_packets)}/{len(packets)} "
                    f"usable frames ({'; '.join(quality_notes) or 'insufficient clarity'})."
                )
                new_status = IncidentStatus.IN_PROGRESS.value
                review_status = "pending_review"
                resolved_at = None
            elif matching_detections:
                outcome = VerificationOutcome.STILL_PRESENT.value
                confidence = float(max(d.confidence for d in matching_detections))
                notes = (
                    f"Matching issue '{category}' still detected across "
                    f"{len(usable_packets)} checked frame(s)."
                )
                new_status = IncidentStatus.REOPENED.value
                review_status = "none"
                resolved_at = None
            else:
                outcome = VerificationOutcome.APPARENTLY_RESOLVED.value
                confidence = 0.0
                notes = (
                    f"No matching '{category}' detected across {len(usable_packets)} clear frame(s)."
                )
                new_status = IncidentStatus.RESOLVED.value
                review_status = "pending_review"
                resolved_at = now

            with session_scope(self._session_factory) as session:
                job = session.get(ScheduledJob, job_id)
                incident = session.get(Incident, str(incident_data["id"]))
                assert job is not None and incident is not None

                verification = Verification(
                    id=f"ver-{uuid.uuid4().hex[:12]}",
                    incident_id=incident.id,
                    checked_at=now,
                    outcome=outcome,
                    evidence_path=str(verify_orig_path),
                    annotated_evidence_path=str(verify_ann_path),
                    confidence=confidence,
                    similarity_score=similarity,
                    frames_checked=len(packets),
                    notes=notes,
                )
                session.add(verification)

                incident.status = new_status
                incident.verification_outcome = outcome
                incident.admin_review_status = review_status
                incident.resolved_at = resolved_at

                job.status = "completed"
                job.completed_at = now
                job.last_error = None
                session.flush()

                ver_dict = verification.to_dict()
                inc_dict = incident.to_dict()
                job_dict = job.to_dict()

            if self._storage_service is not None:
                try:
                    self._storage_service.save_bytes(
                        camera_id=camera_id,
                        filename=verify_orig_path.name,
                        data=verify_orig_path.read_bytes(),
                        evidence_kind="verification_original",
                        incident_id=str(inc_dict["id"]),
                        verification_id=str(ver_dict["id"]),
                    )
                    self._storage_service.save_bytes(
                        camera_id=camera_id,
                        filename=verify_ann_path.name,
                        data=verify_ann_path.read_bytes(),
                        evidence_kind="verification_annotated",
                        incident_id=str(inc_dict["id"]),
                        verification_id=str(ver_dict["id"]),
                    )
                except Exception as exc:
                    logger.error("Verification storage mirror failed for %s: %s", inc_dict["id"], exc)

            logger.info(
                "Verification completed for incident=%s camera=%s outcome=%s status=%s frames=%d",
                inc_dict["id"],
                camera_id,
                outcome,
                new_status,
                len(packets),
            )
            self._emit_completed(inc_dict, ver_dict)
            return {"job": job_dict, "verification": ver_dict, "incident": inc_dict}

    def _handle_camera_unavailable(
        self,
        *,
        job_id: str,
        incident_id: str,
        camera_id: str,
        attempt_num: int,
        max_attempts: int,
        now: datetime,
    ) -> dict[str, Any]:
        health = self._camera_manager.get_health(camera_id)
        reason = (health.last_error if health and health.last_error else None) or (
            f"Camera {camera_id!r} unavailable for verification"
        )

        with session_scope(self._session_factory) as session:
            job = session.get(ScheduledJob, job_id)
            incident = session.get(Incident, incident_id)
            assert job is not None and incident is not None

            if attempt_num < max_attempts:
                outcome = VerificationOutcome.CAMERA_UNAVAILABLE.value
                job.status = "pending"
                job.scheduled_at = now + timedelta(
                    seconds=self._settings.verification_retry_interval_seconds
                )
                job.last_error = reason
                incident.verification_outcome = outcome
                # Never mark resolved when camera is unavailable
                if incident.status == IncidentStatus.RESOLVED.value:
                    incident.status = IncidentStatus.REOPENED.value
                notes = (
                    f"Camera unavailable on attempt {attempt_num}/{max_attempts}: {reason}. "
                    f"Retry scheduled at {job.scheduled_at.isoformat()}."
                )
            else:
                outcome = VerificationOutcome.UNVERIFIED.value
                job.status = "failed"
                job.completed_at = now
                job.last_error = reason
                incident.verification_outcome = outcome
                incident.status = IncidentStatus.REOPENED.value
                incident.resolved_at = None
                incident.admin_review_status = "pending_review"
                notes = (
                    f"Verification failed after {attempt_num}/{max_attempts} attempt(s): {reason}. "
                    "Marked Unverified (never Resolved)."
                )

            verification = Verification(
                id=f"ver-{uuid.uuid4().hex[:12]}",
                incident_id=incident.id,
                checked_at=now,
                outcome=outcome,
                evidence_path=None,
                annotated_evidence_path=None,
                confidence=None,
                similarity_score=None,
                frames_checked=0,
                notes=notes,
            )
            session.add(verification)
            session.flush()

            ver_dict = verification.to_dict()
            inc_dict = incident.to_dict()
            job_dict = job.to_dict()

        logger.warning(
            "Verification attempt %d/%d unavailable for incident=%s camera=%s outcome=%s",
            attempt_num,
            max_attempts,
            incident_id,
            camera_id,
            ver_dict["outcome"],
        )
        self._emit_completed(inc_dict, ver_dict)
        return {"job": job_dict, "verification": ver_dict, "incident": inc_dict}

    def admin_confirm_resolution(
        self,
        incident_id: str,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        """Allow an administrator to confirm incident resolution."""
        now = utc_now()
        with session_scope(self._session_factory) as session:
            incident = session.get(Incident, incident_id)
            if incident is None:
                return None
            incident.status = IncidentStatus.RESOLVED.value
            incident.admin_review_status = "confirmed"
            incident.resolved_at = now
            if notes is not None:
                incident.admin_notes = notes
            # Cancel any lingering pending verification jobs
            for job in incident.scheduled_jobs:
                if job.status == "pending":
                    job.status = "cancelled"
                    job.completed_at = now
            session.flush()
            return incident.to_dict()

    def admin_reject_resolution(
        self,
        incident_id: str,
        notes: str | None = None,
        reschedule_delay_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        """Allow an administrator to reject resolution, reopen the incident, and reschedule."""
        now = utc_now()
        with session_scope(self._session_factory) as session:
            incident = session.get(Incident, incident_id)
            if incident is None:
                return None
            incident.status = IncidentStatus.REOPENED.value
            incident.admin_review_status = "rejected"
            incident.verification_outcome = VerificationOutcome.STILL_PRESENT.value
            incident.resolved_at = None
            if notes is not None:
                incident.admin_notes = notes

            if reschedule_delay_seconds is not None:
                next_due = now + timedelta(seconds=reschedule_delay_seconds)
            elif self._settings.demo_mode:
                next_due = now + timedelta(seconds=self._settings.demo_verification_interval_seconds)
            else:
                next_due = now + timedelta(hours=self._settings.verification_interval_hours)

            incident.verification_due_at = next_due
            session.flush()

        self.schedule_verification(incident_id=incident_id, scheduled_at=next_due)
        with session_scope(self._session_factory) as session:
            refreshed = session.get(Incident, incident_id)
            return refreshed.to_dict() if refreshed is not None else None

    def list_verifications(self, incident_id: str | None = None) -> list[dict[str, Any]]:
        with session_scope(self._session_factory) as session:
            stmt = select(Verification).order_by(Verification.checked_at.desc())
            if incident_id is not None:
                stmt = stmt.where(Verification.incident_id == incident_id)
            return [v.to_dict() for v in session.scalars(stmt).all()]

    def list_scheduled_jobs(
        self,
        status: str | None = None,
        incident_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with session_scope(self._session_factory) as session:
            stmt = select(ScheduledJob).order_by(ScheduledJob.scheduled_at.asc())
            if status is not None:
                stmt = stmt.where(ScheduledJob.status == status)
            if incident_id is not None:
                stmt = stmt.where(ScheduledJob.incident_id == incident_id)
            return [j.to_dict() for j in session.scalars(stmt).all()]

    def _save_verification_evidence(
        self,
        packet: FramePacket,
        incident_id: str,
        attempt_num: int,
        detections: list[Detection],
    ) -> tuple[Path, Path]:
        camera_dir = Path(self._settings.evidence_dir) / packet.camera_id
        camera_dir.mkdir(parents=True, exist_ok=True)
        orig_path = camera_dir / f"{incident_id}_verify_{attempt_num}.jpg"
        ann_path = camera_dir / f"{incident_id}_verify_{attempt_num}_annotated.jpg"
        cv2.imwrite(str(orig_path), packet.frame)
        annotated = draw_detections(
            packet.frame,
            detections,
            camera_id=packet.camera_id,
            captured_at=packet.captured_at,
        )
        cv2.imwrite(str(ann_path), annotated)
        return orig_path, ann_path

    def _emit_completed(self, incident_dict: dict[str, Any], ver_dict: dict[str, Any]) -> None:
        if self._on_verification_completed is not None:
            try:
                self._on_verification_completed(incident_dict, ver_dict)
            except Exception as exc:
                logger.error("on_verification_completed hook failed: %s", exc)


class VerificationScheduler:
    """Database-backed background scheduler executing due 24-hour verification jobs."""

    def __init__(
        self,
        verification_service: VerificationService,
        poll_interval_seconds: float = 10.0,
    ) -> None:
        self._service = verification_service
        self._poll_interval = max(0.05, float(poll_interval_seconds))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="cityscan-verification-scheduler",
                daemon=False,
            )
            self._thread.start()
        logger.info("VerificationScheduler started (poll_interval=%.2fs).", self._poll_interval)

    def stop(self, timeout: float = 10.0) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._thread = None
        logger.info("VerificationScheduler stopped.")

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._service.run_pending_verifications()
            except Exception as exc:
                logger.exception("VerificationScheduler cycle failed: %s", exc)
            self._stop_event.wait(self._poll_interval)
