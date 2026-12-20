"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration for CityScan AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "CityScan AI"
    app_env: str = "development"
    debug: bool = True
    log_level: str = "INFO"

    # Backend & Dashboard
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    streamlit_port: int = 8501
    api_base_url: str = "http://127.0.0.1:8000"
    auto_start_monitoring: bool = True
    cors_allowed_origins: str = (
        "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:8501,http://localhost:8501"
    )
    allow_iframe_embedding: bool = False

    # Admin Authentication (change ADMIN_PASSWORD and AUTH_SECRET_KEY in production)
    admin_username: str = "admin"
    admin_password: str = "cityscan-admin"
    auth_secret_key: str = "change-this-cityscan-secret-key-before-deployment"
    auth_token_ttl_minutes: int = Field(default=480, ge=5)
    rate_limit_requests_per_minute: int = Field(default=300, ge=10)
    login_rate_limit_per_minute: int = Field(default=20, ge=3)
    max_upload_mb: int = Field(default=100, ge=1)

    # Database (PostgreSQL in production, SQLite fallback for local dev/demo)
    database_url: str = "sqlite:///./data/cityscan.db"
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=20, ge=0)
    db_pool_timeout: int = Field(default=30, ge=1)
    db_pool_recycle: int = Field(default=1800, ge=60)

    # Redis Queue & Caching (falls back locally when Redis is unavailable)
    redis_enabled: bool = True
    redis_url: str = ""
    redis_queue_max_length: int = Field(default=1000, ge=10)
    redis_cache_ttl_seconds: int = Field(default=15, ge=1)
    redis_key_prefix: str = "cityscan"

    # Evidence Storage (MinIO / S3-compatible with local disk fallback)
    storage_backend: str = "auto"  # auto | local | s3
    s3_endpoint_url: str = ""
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_bucket: str = "cityscan-evidence"
    s3_region: str = "us-east-1"
    s3_use_ssl: bool = False
    evidence_retention_days: int = Field(default=90, ge=1)

    # Deployment Scale Profile (custom | 4cam | 10cam | 25cam | 50cam | 100cam)
    scale_profile: str = "custom"

    # Computer Vision (YOLO + OpenCV)
    yolo_model_path: str = "./models/cityscan_detector_v2.pt"
    yolo_model_profile: str = "cleanliness_custom"  # cleanliness_custom | coco_general
    yolo_allow_coco_fallback: bool = False
    yolo_coco_model_name: str = "yolo11n.pt"
    yolo_imgsz: int = Field(default=640, ge=160, le=1920)
    cv_device: str = "auto"
    confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    detection_confirmation_frames: int = Field(default=2, ge=1)
    detection_confirmation_window_seconds: float = Field(default=20.0, gt=0.0)
    yolo_class_mapping_json: str = ""
    yolo_category_thresholds_json: str = ""

    # Storage
    evidence_dir: str = "./data/evidence"
    uploads_dir: str = "./data/uploads"

    # Live / Simulated Camera Settings
    camera_id: str = "cam-default"
    camera_source_type: str = ""  # "" (auto) | video | simulated | webcam | rtsp
    camera_source: str = ""
    cameras_config_path: str = "./cameras.json"
    camera_sampling_interval_seconds: float = Field(default=5.0, gt=0.0)
    camera_frame_width: int = Field(default=640, ge=160)
    camera_frame_height: int = Field(default=480, ge=120)
    camera_reconnect_delay_seconds: float = Field(default=2.0, ge=0.0)
    camera_max_reconnect_attempts: int = Field(default=3, ge=0)
    camera_read_timeout_seconds: float = Field(default=10.0, gt=0.0)

    # Modular Video Ingestion (FFmpeg / GStreamer / MediaMTX / OpenCV)
    default_ingestion_backend: str = "opencv"  # auto | opencv | ffmpeg | gstreamer | mediamtx
    ingestion_fallback_to_opencv: bool = True
    ffmpeg_path: str = "ffmpeg"
    rtsp_transport: str = "tcp"  # tcp | udp
    gst_launch_path: str = "gst-launch-1.0"
    mediamtx_rtsp_base: str = ""  # e.g. rtsp://127.0.0.1:8554

    # Continuous Monitoring & Incident Settings
    monitoring_poll_tick_seconds: float = Field(default=0.25, gt=0.0)
    monitoring_max_workers: int = Field(default=8, ge=1)
    camera_sync_interval_seconds: float = Field(default=5.0, ge=0.0)
    camera_health_flush_interval_seconds: float = Field(default=5.0, ge=0.0)
    camera_offline_retry_seconds: float = Field(default=15.0, ge=0.0)

    # Shared Batched AI Inference Pool (Scalable Multi-Camera)
    inference_workers: int = Field(default=2, ge=1)
    inference_batch_size: int = Field(default=8, ge=1)
    inference_batch_timeout_ms: int = Field(default=50, ge=1)
    frame_queue_max_size: int = Field(default=256, ge=1)
    incident_cooldown_seconds: float = Field(default=300.0, ge=0.0)
    verification_interval_hours: float = Field(default=24.0, gt=0.0)
    verification_poll_interval_seconds: float = Field(default=10.0, gt=0.0)
    verification_retry_interval_seconds: float = Field(default=300.0, ge=0.0)
    verification_max_retries: int = Field(default=3, ge=0)
    verification_sample_frames: int = Field(default=3, ge=1)
    verification_frame_delay_seconds: float = Field(default=0.25, ge=0.0)
    demo_mode: bool = False
    demo_verification_interval_seconds: float = Field(default=120.0, gt=0.0)

    # Authority Notifications (SMTP + Safe Simulated Mode)
    notifications_enabled: bool = True
    notification_mode: str = "auto"  # auto | smtp | simulated
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_use_tls: bool = True
    smtp_from_email: str = ""
    authority_emails: str = "municipal-control@example.local"
    notification_max_retries: int = Field(default=3, ge=1)
    notification_retry_delay_seconds: float = Field(default=1.0, ge=0.0)
    notification_cooldown_seconds: float = Field(default=1800.0, ge=0.0)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        Path(self.evidence_dir).mkdir(parents=True, exist_ok=True)
        Path(self.uploads_dir).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = self.database_url.removeprefix("sqlite:///")
            if db_path and db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
