"""Shared authentication and RBAC helpers reused by Streamlit and backend services."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.security import (
    create_access_token,
    verify_access_token,
    verify_admin_credentials,
    verify_password,
)

ADMIN_ROLES: frozenset[str] = frozenset({"admin", "super_admin"})
OPERATOR_ROLES: frozenset[str] = frozenset(
    {"admin", "super_admin", "department_admin", "operator", "department_operator"}
)
VERIFIER_ROLES: frozenset[str] = frozenset(
    {"admin", "super_admin", "department_admin", "operator", "inspection_officer"}
)
VIEWER_ROLES: frozenset[str] = frozenset(
    {
        "admin",
        "super_admin",
        "department_admin",
        "operator",
        "department_operator",
        "inspection_officer",
        "viewer",
    }
)


@dataclass(slots=True)
class AuthResult:
    """Outcome of a credential verification attempt."""

    authenticated: bool
    username: str = ""
    role: str = "viewer"
    access_token: str = ""
    expires_at: int = 0
    error: str = ""


def authenticate_credentials(runtime: Any, username: str, password: str) -> AuthResult:
    """Verify username/password against RBAC UserRepository or configured admin fallback.

    Mirrors FastAPI's POST /api/auth/login behavior and writes audit logs.
    """
    clean_user = (username or "").strip()
    if not clean_user or not password:
        return AuthResult(authenticated=False, error="Username and password are required.")

    user_record = runtime.user_repo.get_by_username(clean_user)
    role = "viewer"
    authenticated = False

    if user_record is not None:
        user_dict, password_hash = user_record
        if user_dict.get("is_active") and verify_password(password, password_hash):
            authenticated = True
            role = str(user_dict.get("role") or "viewer")
            runtime.user_repo.record_login(clean_user)
    elif verify_admin_credentials(
        clean_user,
        password,
        runtime.settings.admin_username,
        runtime.settings.admin_password,
    ):
        authenticated = True
        role = "admin"

    if not authenticated:
        try:
            runtime.audit_repo.log(
                actor=clean_user,
                actor_role="anonymous",
                action="login_failed",
                resource_type="auth",
                status="denied",
            )
        except Exception:
            pass
        return AuthResult(
            authenticated=False,
            error="Invalid username or password (or account is deactivated).",
        )

    token, expires_at = create_access_token(
        username=clean_user,
        secret_key=runtime.settings.auth_secret_key,
        ttl_minutes=runtime.settings.auth_token_ttl_minutes,
        role=role,
    )
    try:
        runtime.audit_repo.log(
            actor=clean_user,
            actor_role=role,
            action="login_success",
            resource_type="auth",
        )
    except Exception:
        pass
    return AuthResult(
        authenticated=True,
        username=clean_user,
        role=role,
        access_token=token,
        expires_at=expires_at,
    )


def verify_session_token(runtime: Any, token: str | None) -> dict[str, object] | None:
    """Validate an active HMAC session token against the runtime secret key."""
    if not token:
        return None
    return verify_access_token(token, runtime.settings.auth_secret_key)


def has_role(payload: dict[str, object] | None, allowed_roles: frozenset[str]) -> bool:
    """Return True when the verified token payload carries one of allowed_roles."""
    if not payload:
        return False
    return str(payload.get("role") or "") in allowed_roles


def log_audit_event(
    runtime: Any,
    actor_payload: dict[str, object] | None,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    details: dict[str, Any] | None = None,
    status_label: str = "success",
) -> None:
    """Write an audit log entry safely without breaking UI flows."""
    try:
        actor = str((actor_payload or {}).get("sub") or "unknown")
        role = str((actor_payload or {}).get("role") or "unknown")
        runtime.audit_repo.log(
            actor=actor,
            actor_role=role,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            details=details,
            status=status_label,
        )
    except Exception:
        pass
