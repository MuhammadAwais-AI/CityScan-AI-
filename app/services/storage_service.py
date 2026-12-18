"""MinIO / S3-compatible evidence storage service with local disk fallback."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.database.repositories import EvidenceRepository

logger = logging.getLogger("cityscan.services.storage_service")


@dataclass(slots=True)
class StoredArtifact:
    """Descriptor for an evidence image or clip saved to local disk and/or S3/MinIO."""

    storage_backend: str
    object_key: str
    local_path: str
    size_bytes: int
    content_type: str
    retention_until: datetime


def _default_s3_client_factory(settings: Settings) -> Any:
    import boto3
    from botocore.client import Config

    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint_url or None,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name=settings.s3_region,
        use_ssl=settings.s3_use_ssl,
        config=Config(s3={"addressing_style": "path"}, connect_timeout=3, read_timeout=10),
    )


class EvidenceStorageService:
    """Persists incident/verification snapshots & short clips in MinIO/S3 with local fallback."""

    def __init__(
        self,
        session_factory: sessionmaker[Session] | None = None,
        settings: Settings | None = None,
        s3_client_factory: Callable[[Settings], Any] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._evidence_repo = EvidenceRepository(session_factory) if session_factory is not None else None
        self._s3_client_factory = s3_client_factory or _default_s3_client_factory
        self._lock = threading.RLock()

        self._s3_client: Any = None
        self._mode: str = "local"
        self._last_error: str | None = None
        self._upload_errors: int = 0

        Path(self._settings.evidence_dir).mkdir(parents=True, exist_ok=True)
        self._init_s3()

    def _s3_configured(self) -> bool:
        return bool(
            self._settings.s3_endpoint_url.strip()
            and self._settings.s3_access_key.strip()
            and self._settings.s3_secret_key.strip()
            and self._settings.s3_bucket.strip()
        )

    def _init_s3(self) -> None:
        requested = (self._settings.storage_backend or "auto").strip().lower()
        if requested == "local":
            self._mode = "local"
            return
        if requested == "auto" and not self._s3_configured():
            self._mode = "local"
            return
        if not self._s3_configured():
            self._mode = "local"
            self._last_error = "S3 credentials or bucket missing; using local disk fallback."
            return

        try:
            client = self._s3_client_factory(self._settings)
            bucket = self._settings.s3_bucket
            try:
                client.head_bucket(Bucket=bucket)
            except Exception:
                client.create_bucket(Bucket=bucket)
            with self._lock:
                self._s3_client = client
                self._mode = "s3"
                self._last_error = None
            logger.info("EvidenceStorageService connected to S3/MinIO bucket %r.", bucket)
        except Exception as exc:
            with self._lock:
                self._s3_client = None
                self._mode = "local"
                self._last_error = str(exc)
            logger.warning("MinIO/S3 unavailable (%s); falling back to local evidence storage.", exc)

    def save_bytes(
        self,
        *,
        camera_id: str,
        filename: str,
        data: bytes,
        evidence_kind: str = "snapshot",
        content_type: str = "image/jpeg",
        incident_id: str | None = None,
        verification_id: str | None = None,
    ) -> StoredArtifact:
        """Persist bytes locally (for fast serving) and mirror to MinIO/S3 when enabled."""
        safe_name = Path(filename).name
        camera_dir = Path(self._settings.evidence_dir) / camera_id
        camera_dir.mkdir(parents=True, exist_ok=True)
        local_file = camera_dir / safe_name
        local_file.write_bytes(data)

        object_key = f"{camera_id}/{safe_name}"
        retention_until = datetime.now(timezone.utc) + timedelta(
            days=max(1, int(self._settings.evidence_retention_days))
        )
        backend_used = "local"

        with self._lock:
            client = self._s3_client

        if client is not None:
            try:
                client.put_object(
                    Bucket=self._settings.s3_bucket,
                    Key=object_key,
                    Body=data,
                    ContentType=content_type,
                )
                backend_used = "s3"
            except Exception as exc:
                with self._lock:
                    self._upload_errors += 1
                    self._last_error = str(exc)
                logger.error("MinIO/S3 upload failed for %s (%s); kept local copy.", object_key, exc)

        if self._evidence_repo is not None:
            self._evidence_repo.create(
                camera_id=camera_id,
                incident_id=incident_id,
                verification_id=verification_id,
                evidence_kind=evidence_kind,
                storage_backend=backend_used,
                object_key=object_key,
                local_path=str(local_file),
                content_type=content_type,
                size_bytes=len(data),
                retention_until=retention_until,
            )

        return StoredArtifact(
            storage_backend=backend_used,
            object_key=object_key,
            local_path=str(local_file),
            size_bytes=len(data),
            content_type=content_type,
            retention_until=retention_until,
        )

    def read_evidence_bytes(self, path_or_key: str) -> tuple[bytes, str] | None:
        """Retrieve evidence bytes safely from local evidence_dir or S3/MinIO object key."""
        evidence_root = Path(self._settings.evidence_dir).resolve()
        candidate = Path(path_or_key)
        resolved = (candidate if candidate.is_absolute() else (Path.cwd() / candidate)).resolve()
        if resolved.is_relative_to(evidence_root) and resolved.is_file():
            ctype = "video/mp4" if resolved.suffix.lower() == ".mp4" else "image/jpeg"
            return resolved.read_bytes(), ctype

        # Allow safe relative object key lookup like "<camera_id>/<file>.jpg"
        clean_key = path_or_key.replace("\\", "/").lstrip("/")
        if ".." in clean_key.split("/"):
            return None

        local_by_key = (evidence_root / clean_key).resolve()
        if local_by_key.is_relative_to(evidence_root) and local_by_key.is_file():
            ctype = "video/mp4" if local_by_key.suffix.lower() == ".mp4" else "image/jpeg"
            return local_by_key.read_bytes(), ctype

        with self._lock:
            client = self._s3_client
        if client is not None:
            try:
                obj = client.get_object(Bucket=self._settings.s3_bucket, Key=clean_key)
                body = obj["Body"].read()
                ctype = str(obj.get("ContentType") or "image/jpeg")
                return body, ctype
            except Exception as exc:
                logger.debug("S3 read miss for key %r: %s", clean_key, exc)
        return None

    def get_health(self) -> dict[str, Any]:
        """Return active storage backend status, bucket info, and error count."""
        evidence_root = Path(self._settings.evidence_dir)
        file_count = sum(1 for p in evidence_root.rglob("*") if p.is_file() and p.name != ".gitkeep")
        with self._lock:
            return {
                "status": "healthy",
                "mode": self._mode,
                "s3_configured": self._s3_configured(),
                "bucket": self._settings.s3_bucket if self._mode == "s3" else None,
                "local_dir": str(evidence_root),
                "local_artifact_count": file_count,
                "retention_days": self._settings.evidence_retention_days,
                "upload_errors": self._upload_errors,
                "last_error": self._last_error,
            }
