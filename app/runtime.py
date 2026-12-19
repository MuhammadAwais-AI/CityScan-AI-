"""Shared application runtime wiring all CityScan AI production and fallback services."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import CaptureFactory
from app.cv_engine.detector import BaseDetector, create_detector
from app.cv_engine.ingestion import PopenFactory, get_ingestion_capabilities
from app.database.repositories import (
    AuditRepository,
    CameraRepository,
    DepartmentRepository,
    EvidenceRepository,
    IncidentRepository,
    SystemSettingRepository,
    UserRepository,
)
from app.database.session import (
    check_db_health,
    create_db_engine,
    create_session_factory,
    init_db,
)
from app.logging_config import setup_logging
from app.scale_profiles import apply_scale_profile
from app.security import hash_password
from app.services.camera_manager import CameraManager
from app.services.incident_service import IncidentService
from app.services.monitoring_worker import MonitoringWorker
from app.services.notification_service import NotificationService, SMTPTransport
from app.services.redis_service import RedisBroker
from app.services.storage_service import EvidenceStorageService
from app.services.verification_service import VerificationScheduler, VerificationService

logger = logging.getLogger("cityscan.runtime")


class AppRuntime:
    """Lifecycle-managed container for DB, Redis, Storage, AI inference, and workers."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        detector: BaseDetector | None = None,
        capture_factory: CaptureFactory | None = None,
        smtp_transport: SMTPTransport | None = None,
        popen_factory: PopenFactory | None = None,
        redis_factory=None,
        s3_client_factory=None,
    ) -> None:
        base_settings = settings or get_settings()
        self.settings: Settings = apply_scale_profile(base_settings)
        self.settings.ensure_directories()
        setup_logging(self.settings.log_level)

        self.engine: Engine = init_db(
            create_db_engine(self.settings.database_url, settings=self.settings)
        )
        self.session_factory: sessionmaker[Session] = create_session_factory(self.engine)

        # Repositories & RBAC bootstrap
        self.camera_repo = CameraRepository(self.session_factory)
        self.incident_repo = IncidentRepository(self.session_factory)
        self.evidence_repo = EvidenceRepository(self.session_factory)
        self.user_repo = UserRepository(self.session_factory)
        self.audit_repo = AuditRepository(self.session_factory)
        self.dept_repo = DepartmentRepository(self.session_factory)
        self.settings_repo = SystemSettingRepository(self.session_factory)
        self.dept_repo.ensure_defaults()
        self._bootstrap_rbac_users()

        # Distributed Queue/Cache & Evidence Object Storage (with local fallbacks)
        self.redis_broker = RedisBroker(settings=self.settings, redis_factory=redis_factory)
        self.storage_service = EvidenceStorageService(
            session_factory=self.session_factory,
            settings=self.settings,
            s3_client_factory=s3_client_factory,
        )

        self.camera_manager = CameraManager(
            session_factory=self.session_factory,
            settings=self.settings,
            capture_factory=capture_factory,
            popen_factory=popen_factory,
            redis_broker=self.redis_broker,
        )
        self.detector: BaseDetector = detector or create_detector(self.settings)
        self._apply_persisted_thresholds()
        self.notification_service = NotificationService(
            session_factory=self.session_factory,
            settings=self.settings,
            smtp_transport=smtp_transport,
        )
        self.incident_service = IncidentService(
            session_factory=self.session_factory,
            settings=self.settings,
            on_incident_created=self.notification_service.notify_new_incident,
            storage_service=self.storage_service,
            redis_broker=self.redis_broker,
        )
        self.verification_service = VerificationService(
            session_factory=self.session_factory,
            camera_manager=self.camera_manager,
            detector=self.detector,
            settings=self.settings,
            on_verification_completed=self.notification_service.notify_verification_result,
            storage_service=self.storage_service,
        )
        self.monitoring_worker = MonitoringWorker(
            camera_manager=self.camera_manager,
            incident_service=self.incident_service,
            detector=self.detector,
            settings=self.settings,
            notification_service=self.notification_service,
        )
        poll_interval = (
            min(self.settings.verification_poll_interval_seconds, 2.0)
            if self.settings.demo_mode
            else self.settings.verification_poll_interval_seconds
        )
        self.verification_scheduler = VerificationScheduler(
            verification_service=self.verification_service,
            poll_interval_seconds=poll_interval,
        )

    def _apply_persisted_thresholds(self) -> None:
        """Reload admin-saved YOLO/cooldown thresholds from the database on startup."""
        try:
            saved = self.settings_repo.get("detection_thresholds", None)
            if not isinstance(saved, dict):
                return
            if "confidence_threshold" in saved:
                conf = float(saved["confidence_threshold"])
                if 0.0 <= conf <= 1.0:
                    self.settings.confidence_threshold = conf
                    if hasattr(self.detector, "_conf"):
                        self.detector._conf = conf
            if "iou_threshold" in saved:
                iou = float(saved["iou_threshold"])
                if 0.0 <= iou <= 1.0:
                    self.settings.iou_threshold = iou
                    if hasattr(self.detector, "_iou"):
                        self.detector._iou = iou
            if "incident_cooldown_seconds" in saved:
                cooldown = float(saved["incident_cooldown_seconds"])
                if cooldown >= 0.0:
                    self.settings.incident_cooldown_seconds = cooldown
        except Exception as exc:
            logger.debug("Could not load persisted detection thresholds: %s", exc)

    def _bootstrap_rbac_users(self) -> None:
        """Ensure default roles and primary admin user exist in the database."""
        self.user_repo.ensure_default_roles()
        existing = self.user_repo.get_by_username(self.settings.admin_username)
        if existing is None:
            self.user_repo.upsert_user(
                username=self.settings.admin_username,
                password_hash=hash_password(self.settings.admin_password),
                role_name="admin",
            )

    def load_configured_cameras(self, config_path: str | Path | None = None) -> dict[str, int]:
        """Load cameras from SQLite/PostgreSQL, JSON config file, and optional CAMERA_SOURCE env."""
        synced = self.camera_manager.sync_streams_from_db()
        target_cfg = Path(config_path or self.settings.cameras_config_path)
        json_loaded = self.camera_manager.load_from_json_config(target_cfg) if target_cfg.is_file() else 0
        env_loaded = 1 if self.camera_manager.load_from_env() else 0
        return {"db_synced": synced, "json_loaded": json_loaded, "env_loaded": env_loaded}

    def start_background_services(self) -> None:
        """Start both continuous camera monitoring and persistent 24h verification scheduler."""
        self.monitoring_worker.start()
        self.verification_scheduler.start()

    def stop_background_services(self, timeout: float = 10.0) -> None:
        """Gracefully stop background workers and release camera handles."""
        self.monitoring_worker.stop(timeout=timeout)
        self.verification_scheduler.stop(timeout=timeout)

    def shutdown(self, timeout: float = 10.0) -> None:
        """Full graceful shutdown including Redis disconnect and DB engine disposal."""
        self.stop_background_services(timeout=timeout)
        self.redis_broker.close()
        self.engine.dispose()

    def infrastructure_health(self) -> dict[str, Any]:
        """Return live health status for Database, Redis, Evidence Storage, Ingestion, and Workers."""
        return {
            "database": check_db_health(self.engine),
            "redis": self.redis_broker.get_health(),
            "storage": self.storage_service.get_health(),
            "ingestion": get_ingestion_capabilities(
                ffmpeg_path=self.settings.ffmpeg_path,
                gst_launch_path=self.settings.gst_launch_path,
                mediamtx_rtsp_base=self.settings.mediamtx_rtsp_base,
            ),
            "scale_profile": self.settings.scale_profile,
        }

    def status_summary(self) -> dict[str, Any]:
        return {
            "monitoring_running": self.monitoring_worker.is_running,
            "scheduler_running": self.verification_scheduler.is_running,
            "detector_ready": self.detector.is_ready,
            "detector_model": self.detector.model_name,
            "demo_mode": self.settings.demo_mode,
            "scale_profile": self.settings.scale_profile,
        }
