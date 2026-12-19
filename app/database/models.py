"""SQLAlchemy ORM models for CityScan AI."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base
from app.security import mask_rtsp_url


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC (handles naive SQLite values)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class Camera(Base):
    """Registered CCTV/IP, webcam, or simulated video camera source."""

    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    rtsp_url: Mapped[str] = mapped_column(String(512), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="rtsp", nullable=False, index=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    location: Mapped[str] = mapped_column(String(255), nullable=False)
    camera_group: Mapped[str] = mapped_column(
        String(64),
        default="default",
        nullable=False,
        index=True,
    )
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_fps: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    sampling_interval_seconds: Mapped[float] = mapped_column(Float, default=5.0, nullable=False)
    frame_width: Mapped[int] = mapped_column(Integer, default=640, nullable=False)
    frame_height: Mapped[int] = mapped_column(Integer, default=480, nullable=False)
    ingestion_backend: Mapped[str] = mapped_column(String(32), default="opencv", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    last_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    connection_status: Mapped[str] = mapped_column(
        String(32),
        default="disconnected",
        nullable=False,
        index=True,
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    consecutive_failures: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    incidents: Mapped[list[Incident]] = relationship(
        "Incident",
        back_populates="camera",
        cascade="all, delete-orphan",
    )

    @property
    def masked_source(self) -> str:
        """Return the stream source with any embedded credentials masked."""
        return mask_rtsp_url(self.rtsp_url)

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize camera metadata without exposing raw credentials."""
        return {
            "id": self.id,
            "name": self.name,
            "source_type": self.source_type,
            "is_simulated": self.is_simulated,
            "masked_source": self.masked_source,
            "location": self.location,
            "camera_group": self.camera_group,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "target_fps": self.target_fps,
            "sampling_interval_seconds": self.sampling_interval_seconds,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "ingestion_backend": self.ingestion_backend,
            "is_active": self.is_active,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "connection_status": self.connection_status,
            "last_error": self.last_error,
            "consecutive_failures": self.consecutive_failures,
        }

    def __repr__(self) -> str:
        return (
            f"<Camera id={self.id!r} name={self.name!r} "
            f"source_type={self.source_type!r} status={self.connection_status!r}>"
        )


class IncidentStatus(str, Enum):
    """Lifecycle states for a tracked cleanliness or road-damage incident."""

    DETECTED = "Detected"
    NEW = "New"
    UNDER_REVIEW = "Under review"
    REPORTED = "Reported"
    ASSIGNED = "Assigned"
    IN_PROGRESS = "In Progress"
    RESOLVED_PENDING_VERIFICATION = "Resolved — Pending Verification"
    RESOLVED = "Resolved"
    VERIFIED_RESOLVED = "Verified Resolved"
    REOPENED = "Reopened"
    REJECTED = "Rejected"
    UNABLE_TO_VERIFY = "Unable to Verify"


class VerificationOutcome(str, Enum):
    """Possible outcomes of a 24-hour verification check."""

    PENDING = "pending"
    APPARENTLY_RESOLVED = "apparently_resolved"
    STILL_PRESENT = "still_present"
    UNCERTAIN = "uncertain"
    CAMERA_UNAVAILABLE = "camera_unavailable"
    UNVERIFIED = "unverified"


class Incident(Base):
    """Detected cleanliness or environmental incident linked to a monitored camera."""

    __tablename__ = "incidents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    camera_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    location: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    evidence_path: Mapped[str] = mapped_column(String(512), nullable=False)
    annotated_evidence_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )
    last_detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )
    verification_due_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(48),
        default=IncidentStatus.NEW.value,
        nullable=False,
        index=True,
    )
    verification_outcome: Mapped[str] = mapped_column(
        String(48),
        default=VerificationOutcome.PENDING.value,
        nullable=False,
        index=True,
    )
    admin_review_status: Mapped[str] = mapped_column(
        String(32),
        default="none",
        nullable=False,
    )
    admin_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    assigned_to: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    department_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    team_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    detection_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    affected_area_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    observation_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    bbox_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    camera: Mapped[Camera] = relationship("Camera", back_populates="incidents")
    verifications: Mapped[list[Verification]] = relationship(
        "Verification",
        back_populates="incident",
        cascade="all, delete-orphan",
        order_by="Verification.checked_at.desc()",
    )
    scheduled_jobs: Mapped[list[ScheduledJob]] = relationship(
        "ScheduledJob",
        back_populates="incident",
        cascade="all, delete-orphan",
        order_by="ScheduledJob.scheduled_at.asc()",
    )
    notifications: Mapped[list[Notification]] = relationship(
        "Notification",
        back_populates="incident",
        cascade="all, delete-orphan",
        order_by="Notification.sent_at.desc()",
    )

    def to_dict(self) -> dict[str, object]:
        """Serialize incident fields into a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "location": self.location,
            "category": self.category,
            "severity": self.severity,
            "confidence": self.confidence,
            "evidence_path": self.evidence_path,
            "annotated_evidence_path": self.annotated_evidence_path,
            "created_at": ensure_utc(self.created_at).isoformat(),
            "last_detected_at": ensure_utc(self.last_detected_at).isoformat(),
            "verification_due_at": ensure_utc(self.verification_due_at).isoformat(),
            "status": self.status,
            "verification_outcome": self.verification_outcome,
            "admin_review_status": self.admin_review_status,
            "admin_notes": self.admin_notes,
            "assigned_to": self.assigned_to,
            "department_id": self.department_id,
            "team_id": self.team_id,
            "detection_class": self.detection_class,
            "affected_area_pct": self.affected_area_pct,
            "rejection_reason": self.rejection_reason,
            "resolved_at": ensure_utc(self.resolved_at).isoformat() if self.resolved_at else None,
            "is_simulated": self.is_simulated,
            "observation_count": self.observation_count,
            "bbox_json": self.bbox_json,
            "metadata_json": self.metadata_json,
        }

    def __repr__(self) -> str:
        return (
            f"<Incident id={self.id!r} camera_id={self.camera_id!r} "
            f"category={self.category!r} status={self.status!r}>"
        )


class Verification(Base):
    """Record of an automated 24-hour verification check for an incident."""

    __tablename__ = "verifications"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("incidents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )
    outcome: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    evidence_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    annotated_evidence_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    frames_checked: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_source: Mapped[str] = mapped_column(String(64), default="camera", nullable=False)
    original_detection_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    new_detection_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comparison_result: Mapped[str | None] = mapped_column(String(64), nullable=True)

    incident: Mapped[Incident] = relationship("Incident", back_populates="verifications")

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "incident_id": self.incident_id,
            "checked_at": ensure_utc(self.checked_at).isoformat(),
            "outcome": self.outcome,
            "evidence_path": self.evidence_path,
            "annotated_evidence_path": self.annotated_evidence_path,
            "confidence": self.confidence,
            "similarity_score": self.similarity_score,
            "frames_checked": self.frames_checked,
            "notes": self.notes,
            "evidence_source": self.evidence_source,
            "original_detection_count": self.original_detection_count,
            "new_detection_count": self.new_detection_count,
            "comparison_result": self.comparison_result,
        }


class ScheduledJob(Base):
    """Persistent database-backed job for 24-hour incident verification."""

    __tablename__ = "scheduled_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("incidents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    job_type: Mapped[str] = mapped_column(
        String(48),
        default="verification_24h",
        nullable=False,
        index=True,
    )
    scheduled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    incident: Mapped[Incident] = relationship("Incident", back_populates="scheduled_jobs")

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "incident_id": self.incident_id,
            "job_type": self.job_type,
            "scheduled_at": ensure_utc(self.scheduled_at).isoformat(),
            "status": self.status,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "last_error": self.last_error,
            "created_at": ensure_utc(self.created_at).isoformat(),
            "updated_at": ensure_utc(self.updated_at).isoformat(),
            "completed_at": ensure_utc(self.completed_at).isoformat() if self.completed_at else None,
        }


class Notification(Base):
    """Persistent alert and authority notification log."""

    __tablename__ = "notifications"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("incidents.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    camera_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    notification_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    recipient: Mapped[str] = mapped_column(String(255), nullable=False)
    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    sent_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )
    delivery_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_read: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    incident: Mapped[Incident | None] = relationship("Incident", back_populates="notifications")

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "incident_id": self.incident_id,
            "camera_id": self.camera_id,
            "notification_type": self.notification_type,
            "recipient": self.recipient,
            "subject": self.subject,
            "body": self.body,
            "sent_at": ensure_utc(self.sent_at).isoformat(),
            "delivery_status": self.delivery_status,
            "attempts": self.attempts,
            "last_error": self.last_error,
            "is_simulated": self.is_simulated,
            "is_read": self.is_read,
            "read_at": ensure_utc(self.read_at).isoformat() if self.read_at else None,
        }


class NotificationConfig(Base):
    """Administrator-controlled runtime notification configuration."""

    __tablename__ = "notification_config"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    authority_emails: Mapped[str] = mapped_column(
        String(512),
        default="municipal-control@example.local",
        nullable=False,
    )
    notify_on_new_incident: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notify_on_unresolved: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notify_on_resolved: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notify_on_camera_offline: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notify_on_verification_failure: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "authority_emails": self.authority_emails,
            "notify_on_new_incident": self.notify_on_new_incident,
            "notify_on_unresolved": self.notify_on_unresolved,
            "notify_on_resolved": self.notify_on_resolved,
            "notify_on_camera_offline": self.notify_on_camera_offline,
            "notify_on_verification_failure": self.notify_on_verification_failure,
            "updated_at": ensure_utc(self.updated_at).isoformat(),
        }


class Role(Base):
    """RBAC role with serialized permission list."""

    __tablename__ = "roles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    description: Mapped[str] = mapped_column(String(255), nullable=False)
    permissions_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    users: Mapped[list[User]] = relationship("User", back_populates="role")

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "permissions_json": self.permissions_json,
        }


class User(Base):
    """Authenticated platform user with salted PBKDF2 password hash and role."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("roles.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    department_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    role: Mapped[Role] = relationship("Role", back_populates="users")

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "role": self.role.name if self.role else "viewer",
            "department_id": self.department_id,
            "is_active": self.is_active,
            "created_at": ensure_utc(self.created_at).isoformat(),
            "last_login_at": ensure_utc(self.last_login_at).isoformat() if self.last_login_at else None,
        }


class CameraHealthLog(Base):
    """Historical connection health and failure tracking per camera."""

    __tablename__ = "camera_health_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    camera_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    connection_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    consecutive_failures: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    dropped_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    active_backend: Mapped[str] = mapped_column(String(32), default="opencv", nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "connection_status": self.connection_status,
            "consecutive_failures": self.consecutive_failures,
            "dropped_frames": self.dropped_frames,
            "active_backend": self.active_backend,
            "last_error": self.last_error,
            "recorded_at": ensure_utc(self.recorded_at).isoformat(),
        }


class DetectionResult(Base):
    """Individual AI detection result persisted for audit and analytics."""

    __tablename__ = "detection_results"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("incidents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    camera_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    bbox_json: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), default="yolo", nullable=False)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "incident_id": self.incident_id,
            "camera_id": self.camera_id,
            "category": self.category,
            "label": self.label,
            "confidence": self.confidence,
            "severity": self.severity,
            "bbox_json": self.bbox_json,
            "model_name": self.model_name,
            "detected_at": ensure_utc(self.detected_at).isoformat(),
        }


class EvidenceRecord(Base):
    """Metadata for stored evidence artifacts (MinIO/S3 or local disk)."""

    __tablename__ = "evidence_records"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    camera_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    incident_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("incidents.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    verification_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    evidence_kind: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    storage_backend: Mapped[str] = mapped_column(String(32), nullable=False)
    object_key: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    local_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    content_type: Mapped[str] = mapped_column(String(64), default="image/jpeg", nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    retention_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "incident_id": self.incident_id,
            "verification_id": self.verification_id,
            "evidence_kind": self.evidence_kind,
            "storage_backend": self.storage_backend,
            "object_key": self.object_key,
            "local_path": self.local_path,
            "content_type": self.content_type,
            "size_bytes": self.size_bytes,
            "retention_until": ensure_utc(self.retention_until).isoformat() if self.retention_until else None,
            "created_at": ensure_utc(self.created_at).isoformat(),
        }


class AuditLog(Base):
    """Security and administrative audit trail."""

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor_role: Mapped[str] = mapped_column(String(32), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="success", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "actor": self.actor,
            "actor_role": self.actor_role,
            "action": self.action,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "details_json": self.details_json,
            "status": self.status,
            "created_at": ensure_utc(self.created_at).isoformat(),
        }


class Department(Base):
    """Municipal department responsible for urban issue categories."""

    __tablename__ = "departments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    code: Mapped[str] = mapped_column(String(16), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    contact_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    teams: Mapped[list[Team]] = relationship(
        "Team",
        back_populates="department",
        cascade="all, delete-orphan",
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "code": self.code,
            "name": self.name,
            "description": self.description,
            "contact_email": self.contact_email,
            "is_active": self.is_active,
            "created_at": ensure_utc(self.created_at).isoformat(),
        }


class Team(Base):
    """Operational field team belonging to a municipal department."""

    __tablename__ = "teams"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    department_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("departments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    zone: Mapped[str] = mapped_column(String(64), default="All Zones", nullable=False)
    lead_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    contact_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    department: Mapped[Department] = relationship("Department", back_populates="teams")

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "department_id": self.department_id,
            "department_name": self.department.name if self.department else self.department_id,
            "name": self.name,
            "zone": self.zone,
            "lead_name": self.lead_name,
            "contact_email": self.contact_email,
            "is_active": self.is_active,
            "created_at": ensure_utc(self.created_at).isoformat(),
        }


class SystemSetting(Base):
    """Non-secret persistent system settings (AI thresholds, severity rules, retention)."""

    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "value_json": self.value_json,
            "description": self.description,
            "updated_by": self.updated_by,
            "updated_at": ensure_utc(self.updated_at).isoformat(),
        }
