"""Repository abstractions over SQLAlchemy ORM models."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from app.database.models import (
    AuditLog,
    Camera,
    CameraHealthLog,
    Department,
    DetectionResult,
    EvidenceRecord,
    Incident,
    Role,
    SystemSetting,
    Team,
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

    def count_detection_stats(self) -> dict[str, Any]:
        """Compute accurate SQL aggregates across all persisted DetectionResult rows."""
        with session_scope(self._sf) as session:
            total = int(session.scalar(select(func.count(DetectionResult.id))) or 0)
            pothole_count = int(
                session.scalar(
                    select(func.count(DetectionResult.id)).where(
                        or_(
                            func.lower(DetectionResult.label).like("%pothole%"),
                            DetectionResult.category == "road_damage",
                        )
                    )
                )
                or 0
            )
            garbage_count = int(
                session.scalar(
                    select(func.count(DetectionResult.id)).where(
                        or_(
                            func.lower(DetectionResult.label).like("%garbage%"),
                            func.lower(DetectionResult.label).like("%litter%"),
                            DetectionResult.category.in_(
                                ("garbage_accumulation", "street_litter", "overflowing_dustbin")
                            ),
                        )
                    )
                )
                or 0
            )
            avg_conf_raw = session.scalar(select(func.avg(DetectionResult.confidence)))
            avg_conf = round(float(avg_conf_raw), 4) if avg_conf_raw is not None else 0.0
            return {
                "total_detections": total,
                "pothole_count": pothole_count,
                "garbage_count": garbage_count,
                "avg_confidence": avg_conf,
            }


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
            "super_admin": (
                "Super Administrator with full platform, department, camera, and security control.",
                ["*"],
            ),
            "department_admin": (
                "Department Administrator managing department incidents, teams, and reports.",
                ["incidents:write", "teams:write", "verification:write", "reports:read", "read"],
            ),
            "operator": (
                "Manage cameras, monitor streams, verify and update incidents.",
                ["cameras:write", "incidents:write", "monitoring:control", "read"],
            ),
            "department_operator": (
                "Department Operator viewing assigned incidents and submitting progress updates.",
                ["incidents:write", "read"],
            ),
            "inspection_officer": (
                "Inspection Officer reviewing incidents and uploading 24h verification evidence.",
                ["verification:write", "incidents:read", "read"],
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
        department_id: str | None = None,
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
                    department_id=department_id,
                    is_active=is_active,
                )
                session.add(user)
            else:
                user.password_hash = password_hash
                user.role_id = role_ids[role_name]
                user.email = email
                user.department_id = department_id
                user.is_active = is_active
            session.flush()
            return user.to_safe_dict()

    def update_role(
        self,
        username: str,
        role_name: str,
        department_id: str | None = None,
    ) -> dict[str, Any] | None:
        role_ids = self.ensure_default_roles()
        if role_name not in role_ids:
            raise ValueError(f"Unknown role {role_name!r}. Allowed: {sorted(role_ids.keys())}")
        with session_scope(self._sf) as session:
            user = session.scalars(select(User).where(User.username == username)).first()
            if user is None:
                return None
            user.role_id = role_ids[role_name]
            if department_id is not None:
                user.department_id = department_id or None
            session.flush()
            return user.to_safe_dict()

    def set_active(self, username: str, is_active: bool) -> dict[str, Any] | None:
        with session_scope(self._sf) as session:
            user = session.scalars(select(User).where(User.username == username)).first()
            if user is None:
                return None
            user.is_active = bool(is_active)
            session.flush()
            return user.to_safe_dict()

    def reset_password(self, username: str, password_hash: str) -> dict[str, Any] | None:
        with session_scope(self._sf) as session:
            user = session.scalars(select(User).where(User.username == username)).first()
            if user is None:
                return None
            user.password_hash = password_hash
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


DEFAULT_DEPARTMENTS: tuple[tuple[str, str, str, str], ...] = (
    ("dept-sanitation", "SAN", "Sanitation Department", "Garbage, litter, and waste accumulation cleanup."),
    ("dept-roads", "ROAD", "Road Maintenance Department", "Pothole repair, resurfacing, and road safety."),
    ("dept-municipal", "MUNI", "Municipal Services", "General urban maintenance, waterlogging, and civic issues."),
    ("dept-inspection", "INSP", "Inspection and Verification Team", "Independent 24-hour resolution verification and audits."),
    ("dept-admin", "SYS", "System Administration", "Platform administration, camera network, and access control."),
)

DEFAULT_TEAMS: tuple[tuple[str, str, str, str], ...] = (
    ("team-san-alpha", "dept-sanitation", "Sanitation Team Alpha", "Central Zone"),
    ("team-road-1", "dept-roads", "Road Repair Crew 1", "Central Zone"),
    ("team-muni-gen", "dept-municipal", "General Municipal Squad", "All Zones"),
    ("team-insp-field", "dept-inspection", "Field Verification Unit", "All Zones"),
)


class DepartmentRepository:
    """Data-access repository for municipal departments and operational teams."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def ensure_defaults(self) -> None:
        with session_scope(self._sf) as session:
            for dept_id, code, name, desc in DEFAULT_DEPARTMENTS:
                if session.get(Department, dept_id) is None:
                    existing_code = session.scalars(
                        select(Department).where(Department.code == code)
                    ).first()
                    if existing_code is None:
                        session.add(
                            Department(
                                id=dept_id,
                                code=code,
                                name=name,
                                description=desc,
                                is_active=True,
                            )
                        )
            session.flush()
            for team_id, dept_id, name, zone in DEFAULT_TEAMS:
                if session.get(Team, team_id) is None and session.get(Department, dept_id) is not None:
                    session.add(
                        Team(
                            id=team_id,
                            department_id=dept_id,
                            name=name,
                            zone=zone,
                            is_active=True,
                        )
                    )

    def list_departments(self, active_only: bool = False) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            stmt = select(Department).order_by(Department.name)
            if active_only:
                stmt = stmt.where(Department.is_active.is_(True))
            return [d.to_dict() for d in session.scalars(stmt).all()]

    def get_department(self, dept_id: str) -> dict[str, Any] | None:
        with session_scope(self._sf) as session:
            dept = session.get(Department, dept_id)
            return dept.to_dict() if dept is not None else None

    def create_department(
        self,
        *,
        code: str,
        name: str,
        description: str | None = None,
        contact_email: str | None = None,
    ) -> dict[str, Any]:
        clean_code = code.strip().upper()[:16]
        clean_name = name.strip()
        if not clean_code or not clean_name:
            raise ValueError("Department code and name are required.")
        with session_scope(self._sf) as session:
            dup = session.scalars(
                select(Department).where(or_(Department.code == clean_code, Department.name == clean_name))
            ).first()
            if dup is not None:
                raise ValueError(f"Department with code {clean_code!r} or name {clean_name!r} already exists.")
            dept = Department(
                id=f"dept-{uuid.uuid4().hex[:8]}",
                code=clean_code,
                name=clean_name,
                description=description,
                contact_email=contact_email,
                is_active=True,
            )
            session.add(dept)
            session.flush()
            return dept.to_dict()

    def update_department(
        self,
        dept_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        contact_email: str | None = None,
        is_active: bool | None = None,
    ) -> dict[str, Any] | None:
        with session_scope(self._sf) as session:
            dept = session.get(Department, dept_id)
            if dept is None:
                return None
            if name is not None and name.strip():
                dept.name = name.strip()
            if description is not None:
                dept.description = description
            if contact_email is not None:
                dept.contact_email = contact_email
            if is_active is not None:
                dept.is_active = bool(is_active)
            session.flush()
            return dept.to_dict()

    def list_teams(self, department_id: str | None = None, active_only: bool = False) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            stmt = select(Team).order_by(Team.name)
            if department_id:
                stmt = stmt.where(Team.department_id == department_id)
            if active_only:
                stmt = stmt.where(Team.is_active.is_(True))
            return [t.to_dict() for t in session.scalars(stmt).all()]

    def get_team(self, team_id: str) -> dict[str, Any] | None:
        with session_scope(self._sf) as session:
            team = session.get(Team, team_id)
            return team.to_dict() if team is not None else None

    def create_team(
        self,
        *,
        department_id: str,
        name: str,
        zone: str = "All Zones",
        lead_name: str | None = None,
        contact_email: str | None = None,
    ) -> dict[str, Any]:
        with session_scope(self._sf) as session:
            dept = session.get(Department, department_id)
            if dept is None:
                raise ValueError(f"Department {department_id!r} not found.")
            team = Team(
                id=f"team-{uuid.uuid4().hex[:8]}",
                department_id=department_id,
                name=name.strip(),
                zone=(zone or "All Zones").strip(),
                lead_name=lead_name,
                contact_email=contact_email,
                is_active=True,
            )
            session.add(team)
            session.flush()
            return team.to_dict()

    def update_team(
        self,
        team_id: str,
        *,
        name: str | None = None,
        zone: str | None = None,
        lead_name: str | None = None,
        contact_email: str | None = None,
        is_active: bool | None = None,
    ) -> dict[str, Any] | None:
        with session_scope(self._sf) as session:
            team = session.get(Team, team_id)
            if team is None:
                return None
            if name is not None and name.strip():
                team.name = name.strip()
            if zone is not None:
                team.zone = zone.strip()
            if lead_name is not None:
                team.lead_name = lead_name
            if contact_email is not None:
                team.contact_email = contact_email
            if is_active is not None:
                team.is_active = bool(is_active)
            session.flush()
            return team.to_dict()


class SystemSettingRepository:
    """Data-access repository for persistent non-secret system settings."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def get(self, key: str, default: Any = None) -> Any:
        with session_scope(self._sf) as session:
            row = session.get(SystemSetting, key)
            if row is None:
                return default
            try:
                return json.loads(row.value_json)
            except Exception:
                return default

    def set(
        self,
        key: str,
        value: Any,
        *,
        description: str | None = None,
        updated_by: str | None = None,
    ) -> dict[str, Any]:
        serialized = json.dumps(value)
        with session_scope(self._sf) as session:
            row = session.get(SystemSetting, key)
            if row is None:
                row = SystemSetting(
                    key=key,
                    value_json=serialized,
                    description=description,
                    updated_by=updated_by,
                )
                session.add(row)
            else:
                row.value_json = serialized
                if description is not None:
                    row.description = description
                if updated_by is not None:
                    row.updated_by = updated_by
            session.flush()
            return row.to_dict()

    def list_all(self) -> list[dict[str, Any]]:
        with session_scope(self._sf) as session:
            return [r.to_dict() for r in session.scalars(select(SystemSetting)).all()]
