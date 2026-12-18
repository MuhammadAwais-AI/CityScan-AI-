"""Repository abstractions over SQLAlchemy ORM models."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.database.models import (
    AuditLog,
    Camera,
    CameraHealthLog,
    DetectionResult,
    EvidenceRecord,
    Incident,
    Role,
    User,
    utc_now,
)
from app.database.session import session_scope


class CameraRepository:
    """Data-access repository for Camera and CameraHealthLog records."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def get(self, camera_id: str) -> dict[str, Any] | None:
        with session_scope(self._sf) as session:
            cam = session.get(Camera, camera_id)
            return cam.to_safe_dict() if cam is not None else None

    def list(self, active_only: bool = False, group: str | None = None) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            stmt = select(Camera).order_by(Camera.id)
            if active_only:
                stmt = stmt.where(Camera.is_active.is_(True))
            if group is not None:
                stmt = stmt.where(Camera.camera_group == group)
            return [cam.to_safe_dict() for cam in session.scalars(stmt).all()]

    def record_health_event(
        self,
        *,
        camera_id: str,
        connection_status: str,
        consecutive_failures: int,
        dropped_frames: int = 0,
        active_backend: str = "opencv",
        last_error: str | None = None,
    ) -> dict[str, Any]:
        with session_scope(self._sf) as session:
            entry = CameraHealthLog(
                id=f"chl-{uuid.uuid4().hex[:12]}",
                camera_id=camera_id,
                connection_status=connection_status,
                consecutive_failures=consecutive_failures,
                dropped_frames=dropped_frames,
                active_backend=active_backend,
                last_error=last_error,
                recorded_at=utc_now(),
            )
            session.add(entry)
            session.flush()
            return entry.to_dict()

    def list_health_history(self, camera_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            stmt = select(CameraHealthLog).order_by(CameraHealthLog.recorded_at.desc()).limit(limit)
            if camera_id is not None:
                stmt = stmt.where(CameraHealthLog.camera_id == camera_id)
            return [row.to_dict() for row in session.scalars(stmt).all()]


class IncidentRepository:
    """Data-access repository for Incident and DetectionResult records."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def get(self, incident_id: str) -> dict[str, Any] | None:
        with session_scope(self._sf) as session:
            inc = session.get(Incident, incident_id)
            return inc.to_dict() if inc is not None else None

    def list_detections(self, incident_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            stmt = select(DetectionResult).order_by(DetectionResult.detected_at.desc()).limit(limit)
            if incident_id is not None:
                stmt = stmt.where(DetectionResult.incident_id == incident_id)
            return [row.to_dict() for row in session.scalars(stmt).all()]


class EvidenceRepository:
    """Data-access repository for EvidenceRecord metadata."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def create(
        self,
        *,
        camera_id: str,
        evidence_kind: str,
        storage_backend: str,
        object_key: str,
        local_path: str | None,
        content_type: str,
        size_bytes: int,
        incident_id: str | None = None,
        verification_id: str | None = None,
        retention_until: datetime | None = None,
    ) -> dict[str, Any]:
        with session_scope(self._sf) as session:
            rec = EvidenceRecord(
                id=f"evd-{uuid.uuid4().hex[:12]}",
                camera_id=camera_id,
                incident_id=incident_id,
                verification_id=verification_id,
                evidence_kind=evidence_kind,
                storage_backend=storage_backend,
                object_key=object_key,
                local_path=local_path,
                content_type=content_type,
                size_bytes=size_bytes,
                retention_until=retention_until,
                created_at=utc_now(),
            )
            session.add(rec)
            session.flush()
            return rec.to_dict()

    def list_for_incident(self, incident_id: str) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            stmt = (
                select(EvidenceRecord)
                .where(EvidenceRecord.incident_id == incident_id)
                .order_by(EvidenceRecord.created_at.asc())
            )
            return [row.to_dict() for row in session.scalars(stmt).all()]


class UserRepository:
    """Data-access repository for RBAC Roles and Users."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def ensure_default_roles(self) -> dict[str, int]:
        defaults = {
            "admin": (
                "Full system administration, user management, cameras, incidents, and config.",
                ["*"],
            ),
            "operator": (
                "Manage cameras, monitor streams, verify and update incidents.",
                ["cameras:write", "incidents:write", "monitoring:control", "read"],
            ),
            "viewer": (
                "Read-only access to overview, live previews, incidents, and reports.",
                ["read"],
            ),
        }
        role_ids: dict[str, int] = {}
        with session_scope(self._sf) as session:
            for name, (desc, perms) in defaults.items():
                role = session.scalars(select(Role).where(Role.name == name)).first()
                if role is None:
                    role = Role(
                        name=name,
                        description=desc,
                        permissions_json=json.dumps(perms),
                    )
                    session.add(role)
                    session.flush()
                role_ids[name] = role.id
        return role_ids

    def get_by_username(self, username: str) -> tuple[dict[str, Any], str] | None:
        with session_scope(self._sf) as session:
            user = session.scalars(select(User).where(User.username == username)).first()
            if user is None:
                return None
            return user.to_safe_dict(), user.password_hash

    def upsert_user(
        self,
        *,
        username: str,
        password_hash: str,
        role_name: str = "viewer",
        email: str | None = None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        role_ids = self.ensure_default_roles()
        if role_name not in role_ids:
            raise ValueError(f"Unknown role {role_name!r}. Allowed: {sorted(role_ids.keys())}")
        with session_scope(self._sf) as session:
            user = session.scalars(select(User).where(User.username == username)).first()
            if user is None:
                user = User(
                    id=f"usr-{uuid.uuid4().hex[:12]}",
                    username=username,
                    email=email,
                    password_hash=password_hash,
                    role_id=role_ids[role_name],
                    is_active=is_active,
                )
                session.add(user)
            else:
                user.password_hash = password_hash
                user.role_id = role_ids[role_name]
                user.email = email
                user.is_active = is_active
            session.flush()
            return user.to_safe_dict()

    def update_role(self, username: str, role_name: str) -> dict[str, Any] | None:
        role_ids = self.ensure_default_roles()
        if role_name not in role_ids:
            raise ValueError(f"Unknown role {role_name!r}. Allowed: {sorted(role_ids.keys())}")
        with session_scope(self._sf) as session:
            user = session.scalars(select(User).where(User.username == username)).first()
            if user is None:
                return None
            user.role_id = role_ids[role_name]
            session.flush()
            return user.to_safe_dict()

    def record_login(self, username: str) -> None:
        with session_scope(self._sf) as session:
            user = session.scalars(select(User).where(User.username == username)).first()
            if user is not None:
                user.last_login_at = utc_now()

    def list_users(self) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            users = session.scalars(select(User).order_by(User.username)).all()
            return [u.to_safe_dict() for u in users]


class AuditRepository:
    """Data-access repository for security and administrative audit logs."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def log(
        self,
        *,
        actor: str,
        actor_role: str,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        details: dict[str, Any] | None = None,
        status: str = "success",
    ) -> dict[str, Any]:
        with session_scope(self._sf) as session:
            entry = AuditLog(
                id=f"aud-{uuid.uuid4().hex[:12]}",
                actor=actor,
                actor_role=actor_role,
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                details_json=json.dumps(details) if details else None,
                status=status,
                created_at=utc_now(),
            )
            session.add(entry)
            session.flush()
            return entry.to_dict()

    def list_logs(self, limit: int = 100, actor: str | None = None) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            stmt = select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)
            if actor is not None:
                stmt = stmt.where(AuditLog.actor == actor)
            return [row.to_dict() for row in session.scalars(stmt).all()]
