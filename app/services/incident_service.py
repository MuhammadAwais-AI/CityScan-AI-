"""Incident creation, evidence persistence, and duplicate-prevention service."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import cv2
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import FramePacket
from app.cv_engine.detector import Detection, draw_detections
from app.database.models import (
    DetectionResult,
    Incident,
    IncidentStatus,
    ScheduledJob,
    VerificationOutcome,
    ensure_utc,
    utc_now,
)
from app.database.session import session_scope

logger = logging.getLogger("cityscan.services.incident_service")

ACTIVE_INCIDENT_STATUSES = (
    IncidentStatus.DETECTED.value,
    IncidentStatus.NEW.value,
    IncidentStatus.UNDER_REVIEW.value,
    IncidentStatus.ASSIGNED.value,
    IncidentStatus.REPORTED.value,
    IncidentStatus.IN_PROGRESS.value,
    IncidentStatus.RESOLVED_PENDING_VERIFICATION.value,
    IncidentStatus.REOPENED.value,
    IncidentStatus.UNABLE_TO_VERIFY.value,
    "open",
    "verification_pending",
    "awaiting_resolution_confirmation",
    "unresolved",
)

RESOLVED_INCIDENT_STATUSES = (
    IncidentStatus.RESOLVED.value,
    IncidentStatus.VERIFIED_RESOLVED.value,
)

VALID_INCIDENT_STATUSES = tuple(s.value for s in IncidentStatus)


def default_department_for_category(category: str) -> str:
    """Map an incident category to its default responsible municipal department ID."""
    cat = (category or "").strip().lower()
    if cat == "road_damage" or "pothole" in cat or "crack" in cat:
        return "dept-roads"
    if cat in ("garbage_accumulation", "street_litter", "overflowing_dustbin") or "garbage" in cat or "litter" in cat:
        return "dept-sanitation"
    return "dept-municipal"


def estimate_bbox_area_pct(
    detections: list[Detection],
    frame_width: int,
    frame_height: int,
) -> float:
    """Estimate combined bounding-box pixel coverage as a percentage of the image frame (0-100).

    NOTE: This is purely a 2D image-space ratio and MUST NOT be interpreted as physical
    dimensions (cm/meters) without camera calibration.
    """
    frame_area = max(1, int(frame_width) * int(frame_height))
    total_box_area = 0
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cx1 = max(0, min(frame_width, int(x1)))
        cy1 = max(0, min(frame_height, int(y1)))
        cx2 = max(0, min(frame_width, int(x2)))
        cy2 = max(0, min(frame_height, int(y2)))
        total_box_area += max(0, cx2 - cx1) * max(0, cy2 - cy1)
    return round(min(100.0, (total_box_area / frame_area) * 100.0), 2)


def compute_incident_severity(
    category: str,
    detections: list[Detection],
    area_pct: float,
    confidence: float,
    fallback_severity: str = "medium",
) -> str:
    """Compute documented rule-based severity (low | medium | high | critical).

    Uses 2D bounding-box frame coverage (%) and object count only — never claims physical sizes.
    Never downgrades an explicit higher severity passed by the detector.
    """
    order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    base_sev = fallback_severity.strip().lower() if fallback_severity else "medium"
    if base_sev not in order:
        base_sev = "medium"

    cat = (category or "").strip().lower()
    count = len(detections)
    computed = base_sev
    if cat == "road_damage" or "pothole" in cat:
        if area_pct >= 12.0 or (confidence >= 0.85 and area_pct >= 6.0):
            computed = "critical"
        elif area_pct >= 6.0 or confidence >= 0.70:
            computed = "high"
        elif area_pct >= 2.0:
            computed = "medium"
        else:
            computed = "low"
    elif cat in ("garbage_accumulation", "street_litter", "overflowing_dustbin") or "garbage" in cat:
        if area_pct >= 20.0 or count >= 4:
            computed = "critical"
        elif area_pct >= 10.0 or count >= 2:
            computed = "high"
        elif area_pct >= 3.0:
            computed = "medium"
        else:
            computed = "low"
    return computed if order[computed] >= order[base_sev] else base_sev


@dataclass(slots=True)
class IncidentCreationResult:
    """Outcome of processing a category detection group for a frame."""

    incident: dict[str, Any]
    created: bool
    reason: str


class IncidentService:
    """Persists incidents with evidence images and prevents duplicate ongoing alerts."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings | None = None,
        on_incident_created: Callable[[dict[str, Any]], None] | None = None,
        storage_service=None,
        redis_broker=None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings or get_settings()
        self._on_incident_created = on_incident_created
        self._storage_service = storage_service
        self._redis_broker = redis_broker
        self._lock = threading.RLock()

    def set_on_incident_created(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        """Attach or replace the callback invoked after a new incident is persisted."""
        self._on_incident_created = callback

    def record_detections(
        self,
        packet: FramePacket,
        camera_location: str,
        detections: list[Detection],
    ) -> list[IncidentCreationResult]:
        """Persist new incidents or suppress duplicates within the configured cooldown."""
        if not detections:
            return []

        grouped: dict[str, list[Detection]] = {}
        for det in detections:
            grouped.setdefault(det.category, []).append(det)

        results: list[IncidentCreationResult] = []
        with self._lock:
            for category, cat_detections in grouped.items():
                primary = max(cat_detections, key=lambda d: d.confidence)
                result = self._process_category_group(
                    packet=packet,
                    camera_location=camera_location,
                    category=category,
                    primary=primary,
                    all_detections=cat_detections,
                )
                results.append(result)
        return results

    def _process_category_group(
        self,
        packet: FramePacket,
        camera_location: str,
        category: str,
        primary: Detection,
        all_detections: list[Detection],
    ) -> IncidentCreationResult:
        detected_at = ensure_utc(packet.captured_at)
        cooldown_seconds = self._settings.incident_cooldown_seconds

        with session_scope(self._session_factory) as session:
            stmt = (
                select(Incident)
                .where(
                    Incident.camera_id == packet.camera_id,
                    Incident.category == category,
                    Incident.status.in_(ACTIVE_INCIDENT_STATUSES),
                )
                .order_by(Incident.last_detected_at.desc())
            )
            existing = session.scalars(stmt).first()

            if existing is not None:
                elapsed = (detected_at - ensure_utc(existing.last_detected_at)).total_seconds()
                if elapsed <= cooldown_seconds:
                    existing.last_detected_at = detected_at
                    existing.observation_count += 1
                    existing.confidence = max(existing.confidence, float(primary.confidence))
                    session.flush()
                    logger.info(
                        "Duplicate suppressed for camera=%s category=%s incident=%s "
                        "(observations=%d, elapsed=%.1fs <= cooldown=%.1fs)",
                        packet.camera_id,
                        category,
                        existing.id,
                        existing.observation_count,
                        elapsed,
                        cooldown_seconds,
                    )
                    return IncidentCreationResult(
                        incident=existing.to_dict(),
                        created=False,
                        reason="cooldown_duplicate_suppressed",
                    )

            incident_id = f"inc-{detected_at.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
            evidence_path, annotated_path = self._save_evidence_images(
                packet=packet,
                incident_id=incident_id,
                detections=all_detections,
            )

            if self._settings.demo_mode:
                due_at = detected_at + timedelta(
                    seconds=self._settings.demo_verification_interval_seconds
                )
            else:
                due_at = detected_at + timedelta(hours=self._settings.verification_interval_hours)

            area_pct = estimate_bbox_area_pct(all_detections, packet.width, packet.height)
            computed_severity = compute_incident_severity(
                category=category,
                detections=all_detections,
                area_pct=area_pct,
                confidence=float(primary.confidence),
                fallback_severity=primary.severity,
            )
            default_dept_id = default_department_for_category(category)

            metadata = {
                "frame_index": packet.frame_index,
                "source_type": packet.source_type.value,
                "is_simulated": packet.is_simulated,
                "detection_count_in_frame": len(all_detections),
                "labels": [d.label for d in all_detections],
                "affected_area_pct_note": "2D image pixel ratio only; not physical dimensions.",
            }
            incident = Incident(
                id=incident_id,
                camera_id=packet.camera_id,
                location=camera_location,
                category=category,
                detection_class=primary.label,
                severity=computed_severity,
                confidence=float(primary.confidence),
                affected_area_pct=area_pct,
                department_id=default_dept_id,
                evidence_path=str(evidence_path),
                annotated_evidence_path=str(annotated_path),
                created_at=detected_at,
                last_detected_at=detected_at,
                verification_due_at=due_at,
                status=IncidentStatus.NEW.value,
                verification_outcome=VerificationOutcome.PENDING.value,
                is_simulated=packet.is_simulated,
                observation_count=1,
                bbox_json=json.dumps([list(d.bbox) for d in all_detections]),
                metadata_json=json.dumps(metadata),
            )
            session.add(incident)
            session.flush()

            # Persist the 24-hour (or demo) verification job in the same transaction
            job = ScheduledJob(
                id=f"job-{uuid.uuid4().hex[:12]}",
                incident_id=incident_id,
                job_type="verification_24h",
                scheduled_at=due_at,
                status="pending",
                attempts=0,
                max_attempts=max(1, self._settings.verification_max_retries),
            )
            session.add(job)

            for det in all_detections:
                session.add(
                    DetectionResult(
                        id=f"det-{uuid.uuid4().hex[:12]}",
                        incident_id=incident_id,
                        camera_id=packet.camera_id,
                        category=det.category,
                        label=det.label,
                        confidence=float(det.confidence),
                        severity=det.severity,
                        bbox_json=json.dumps(list(det.bbox)),
                        model_name=str(det.metadata.get("model_name", "yolo")),
                        detected_at=detected_at,
                    )
                )

            session.flush()
            data = incident.to_dict()

        if self._storage_service is not None:
            try:
                self._storage_service.save_bytes(
                    camera_id=packet.camera_id,
                    filename=Path(evidence_path).name,
                    data=Path(evidence_path).read_bytes(),
                    evidence_kind="incident_original",
                    incident_id=incident_id,
                )
                self._storage_service.save_bytes(
                    camera_id=packet.camera_id,
                    filename=Path(annotated_path).name,
                    data=Path(annotated_path).read_bytes(),
                    evidence_kind="incident_annotated",
                    incident_id=incident_id,
                )
            except Exception as exc:
                logger.error("EvidenceStorageService mirror failed for %s: %s", incident_id, exc)

        if self._redis_broker is not None:
            try:
                self._redis_broker.enqueue(
                    "notification_events",
                    {
                        "event": "incident_created",
                        "incident_id": incident_id,
                        "camera_id": packet.camera_id,
                        "category": category,
                        "severity": computed_severity,
                    },
                )
                self._redis_broker.delete_cache("dashboard:overview")
            except Exception as exc:
                logger.debug("Redis incident event publish skipped: %s", exc)

        mode_tag = "SIMULATED" if packet.is_simulated else packet.source_type.value.upper()
        logger.warning(
            "INCIDENT CREATED [%s] id=%s camera=%s location=%r category=%s "
            "severity=%s confidence=%.2f verification_due=%s evidence=%s",
            mode_tag,
            incident_id,
            packet.camera_id,
            camera_location,
            category,
            computed_severity,
            primary.confidence,
            data["verification_due_at"],
            evidence_path,
        )
        if self._on_incident_created is not None:
            try:
                self._on_incident_created(data)
                with session_scope(self._session_factory) as session:
                    persisted = session.get(Incident, incident_id)
                    if persisted is not None and persisted.status == IncidentStatus.NEW.value:
                        persisted.status = IncidentStatus.REPORTED.value
                        session.flush()
                        data = persisted.to_dict()
            except Exception as exc:
                logger.error("on_incident_created hook failed for %s: %s", incident_id, exc)
        return IncidentCreationResult(
            incident=data,
            created=True,
            reason="created",
        )

    def _save_evidence_images(
        self,
        packet: FramePacket,
        incident_id: str,
        detections: list[Detection],
    ) -> tuple[Path, Path]:
        camera_dir = Path(self._settings.evidence_dir) / packet.camera_id
        camera_dir.mkdir(parents=True, exist_ok=True)

        original_path = camera_dir / f"{incident_id}.jpg"
        annotated_path = camera_dir / f"{incident_id}_annotated.jpg"

        if not cv2.imwrite(str(original_path), packet.frame):
            raise OSError(f"Failed to write evidence image to {original_path}")

        annotated_frame = draw_detections(
            packet.frame,
            detections,
            camera_id=packet.camera_id,
            captured_at=packet.captured_at,
        )
        if not cv2.imwrite(str(annotated_path), annotated_frame):
            raise OSError(f"Failed to write annotated evidence image to {annotated_path}")

        return original_path, annotated_path

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        """Fetch a single incident by ID."""
        with session_scope(self._session_factory) as session:
            incident = session.get(Incident, incident_id)
            return incident.to_dict() if incident is not None else None

    def list_incidents(
        self,
        camera_id: str | None = None,
        status: str | None = None,
        category: str | None = None,
        severity: str | None = None,
        department_id: str | None = None,
        team_id: str | None = None,
        query: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """List incidents ordered newest-first with optional multi-criteria filters."""
        with session_scope(self._session_factory) as session:
            stmt = select(Incident).order_by(Incident.created_at.desc())
            if camera_id:
                stmt = stmt.where(Incident.camera_id == camera_id)
            if status:
                stmt = stmt.where(Incident.status == status)
            if category:
                stmt = stmt.where(Incident.category == category)
            if severity:
                stmt = stmt.where(Incident.severity == severity.lower())
            if department_id:
                stmt = stmt.where(Incident.department_id == department_id)
            if team_id:
                stmt = stmt.where(Incident.team_id == team_id)
            items = [inc.to_dict() for inc in session.scalars(stmt).all()]

        if query:
            q_low = query.strip().lower()
            if q_low:
                items = [
                    item
                    for item in items
                    if q_low in str(item["id"]).lower()
                    or q_low in str(item["location"]).lower()
                    or q_low in str(item["category"]).lower()
                    or q_low in str(item["camera_id"]).lower()
                    or q_low in str(item.get("detection_class") or "").lower()
                    or q_low in str(item.get("assigned_to") or "").lower()
                ]
        if start_date:
            items = [item for item in items if str(item["created_at"])[:10] >= start_date]
        if end_date:
            items = [item for item in items if str(item["created_at"])[:10] <= end_date]
        return items

    def create_manual_incident(
        self,
        *,
        camera_id: str,
        location: str,
        category: str,
        severity: str = "medium",
        department_id: str | None = None,
        detection_class: str | None = None,
        admin_notes: str | None = None,
        evidence_path: str | None = None,
        is_simulated: bool = True,
    ) -> dict[str, Any]:
        """Allow authorized administrators to manually register an incident with audit metadata."""
        now = utc_now()
        inc_id = f"inc-{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        due_at = (
            now + timedelta(seconds=self._settings.demo_verification_interval_seconds)
            if self._settings.demo_mode
            else now + timedelta(hours=self._settings.verification_interval_hours)
        )
        dept = department_id or default_department_for_category(category)
        sev = severity.lower() if severity.lower() in ("low", "medium", "high", "critical") else "medium"
        with session_scope(self._session_factory) as session:
            incident = Incident(
                id=inc_id,
                camera_id=camera_id,
                location=location.strip(),
                category=category.strip(),
                detection_class=detection_class or category.strip(),
                severity=sev,
                confidence=1.0,
                department_id=dept,
                evidence_path=evidence_path or "",
                annotated_evidence_path=evidence_path,
                created_at=now,
                last_detected_at=now,
                verification_due_at=due_at,
                status=IncidentStatus.NEW.value,
                verification_outcome=VerificationOutcome.PENDING.value,
                admin_notes=admin_notes,
                is_simulated=is_simulated,
                observation_count=1,
                metadata_json=json.dumps({"manual_entry": True}),
            )
            session.add(incident)
            session.add(
                ScheduledJob(
                    id=f"job-{uuid.uuid4().hex[:12]}",
                    incident_id=inc_id,
                    job_type="verification_24h",
                    scheduled_at=due_at,
                    status="pending",
                    attempts=0,
                    max_attempts=max(1, self._settings.verification_max_retries),
                )
            )
            session.flush()
            return incident.to_dict()

    def update_incident(
        self,
        incident_id: str,
        *,
        severity: str | None = None,
        department_id: str | None = None,
        team_id: str | None = None,
        assigned_to: str | None = None,
        location: str | None = None,
        admin_notes: str | None = None,
        rejection_reason: str | None = None,
    ) -> dict[str, Any] | None:
        """Edit incident fields without deleting any historical evidence."""
        with session_scope(self._session_factory) as session:
            incident = session.get(Incident, incident_id)
            if incident is None:
                return None
            if severity is not None:
                sev = severity.strip().lower()
                if sev not in ("low", "medium", "high", "critical"):
                    raise ValueError(f"Invalid severity {severity!r}.")
                incident.severity = sev
            if department_id is not None:
                incident.department_id = department_id or None
            if team_id is not None:
                incident.team_id = team_id or None
            if assigned_to is not None:
                incident.assigned_to = assigned_to.strip() or None
            if location is not None and location.strip():
                incident.location = location.strip()
            if admin_notes is not None:
                incident.admin_notes = admin_notes
            if rejection_reason is not None:
                incident.rejection_reason = rejection_reason
            session.flush()
            return incident.to_dict()

    def update_status(
        self,
        incident_id: str,
        new_status: str,
        admin_notes: str | None = None,
    ) -> dict[str, Any] | None:
        """Update an incident's workflow status cleanly."""
        if new_status not in VALID_INCIDENT_STATUSES:
            raise ValueError(
                f"Invalid incident status {new_status!r}. Must be one of {VALID_INCIDENT_STATUSES}."
            )
        with session_scope(self._session_factory) as session:
            incident = session.get(Incident, incident_id)
            if incident is None:
                return None
            now = utc_now()
            incident.status = new_status
            if new_status in (
                IncidentStatus.RESOLVED.value,
                IncidentStatus.RESOLVED_PENDING_VERIFICATION.value,
                IncidentStatus.VERIFIED_RESOLVED.value,
            ):
                incident.resolved_at = now
                if new_status == IncidentStatus.VERIFIED_RESOLVED.value:
                    incident.admin_review_status = "confirmed"
                else:
                    if self._settings.demo_mode:
                        due_at = now + timedelta(
                            seconds=self._settings.demo_verification_interval_seconds
                        )
                    else:
                        due_at = now + timedelta(hours=self._settings.verification_interval_hours)
                    incident.verification_due_at = due_at
                    incident.verification_outcome = VerificationOutcome.PENDING.value
                    incident.admin_review_status = "pending_review"

                    # Ensure a pending 24h verification job exists anchored to resolution time
                    existing_job = session.scalars(
                        select(ScheduledJob).where(
                            ScheduledJob.incident_id == incident_id,
                            ScheduledJob.job_type == "verification_24h",
                            ScheduledJob.status.in_(("pending", "running")),
                        )
                    ).first()
                    if existing_job is not None:
                        if existing_job.status == "pending":
                            existing_job.scheduled_at = due_at
                    else:
                        session.add(
                            ScheduledJob(
                                id=f"job-{uuid.uuid4().hex[:12]}",
                                incident_id=incident_id,
                                job_type="verification_24h",
                                scheduled_at=due_at,
                                status="pending",
                                attempts=0,
                                max_attempts=max(1, self._settings.verification_max_retries),
                            )
                        )
            elif new_status == IncidentStatus.REOPENED.value:
                incident.resolved_at = None
            if admin_notes is not None:
                incident.admin_notes = admin_notes
            session.flush()
            return incident.to_dict()

    def assign_incident(
        self,
        incident_id: str,
        assigned_to: str | None,
        notes: str | None = None,
        department_id: str | None = None,
        team_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Assign (or unassign) an incident to a department, team, or operator."""
        assignee = assigned_to.strip() if assigned_to and assigned_to.strip() else None
        with session_scope(self._session_factory) as session:
            incident = session.get(Incident, incident_id)
            if incident is None:
                return None
            incident.assigned_to = assignee
            if department_id is not None:
                incident.department_id = department_id or None
            if team_id is not None:
                incident.team_id = team_id or None
            if (assignee or department_id or team_id) and incident.status in (
                IncidentStatus.NEW.value,
                IncidentStatus.DETECTED.value,
                IncidentStatus.REPORTED.value,
            ):
                incident.status = IncidentStatus.ASSIGNED.value if not assignee else IncidentStatus.IN_PROGRESS.value
            if notes is not None:
                incident.admin_notes = notes
            session.flush()
            return incident.to_dict()
