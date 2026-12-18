"""Configurable deployment scaling profiles for 4 to 100 cameras."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from app.config import Settings


@dataclass(frozen=True, slots=True)
class ScaleProfile:
    """Recommended worker, queue, resolution, and sampling settings per camera tier."""

    name: str
    target_cameras: int
    monitoring_max_workers: int
    inference_workers: int
    inference_batch_size: int
    inference_batch_timeout_ms: int
    frame_queue_max_size: int
    camera_sampling_interval_seconds: float
    camera_frame_width: int
    camera_frame_height: int
    db_pool_size: int
    db_max_overflow: int
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SCALE_PROFILES: dict[str, ScaleProfile] = {
    "4cam": ScaleProfile(
        name="4cam",
        target_cameras=4,
        monitoring_max_workers=4,
        inference_workers=1,
        inference_batch_size=4,
        inference_batch_timeout_ms=40,
        frame_queue_max_size=64,
        camera_sampling_interval_seconds=5.0,
        camera_frame_width=640,
        camera_frame_height=480,
        db_pool_size=5,
        db_max_overflow=10,
        notes="Laptop CPU-friendly profile for 1-4 cameras (default dev/demo).",
    ),
    "10cam": ScaleProfile(
        name="10cam",
        target_cameras=10,
        monitoring_max_workers=8,
        inference_workers=2,
        inference_batch_size=8,
        inference_batch_timeout_ms=50,
        frame_queue_max_size=128,
        camera_sampling_interval_seconds=5.0,
        camera_frame_width=640,
        camera_frame_height=480,
        db_pool_size=10,
        db_max_overflow=15,
        notes="Small ward deployment (10 cameras).",
    ),
    "25cam": ScaleProfile(
        name="25cam",
        target_cameras=25,
        monitoring_max_workers=16,
        inference_workers=2,
        inference_batch_size=8,
        inference_batch_timeout_ms=50,
        frame_queue_max_size=256,
        camera_sampling_interval_seconds=6.0,
        camera_frame_width=640,
        camera_frame_height=480,
        db_pool_size=15,
        db_max_overflow=20,
        notes="Medium zone deployment (25 cameras; PostgreSQL + Redis recommended).",
    ),
    "50cam": ScaleProfile(
        name="50cam",
        target_cameras=50,
        monitoring_max_workers=24,
        inference_workers=4,
        inference_batch_size=16,
        inference_batch_timeout_ms=60,
        frame_queue_max_size=512,
        camera_sampling_interval_seconds=8.0,
        camera_frame_width=640,
        camera_frame_height=360,
        db_pool_size=20,
        db_max_overflow=30,
        notes="District deployment (50 cameras; GPU/multi-worker inference + MediaMTX recommended).",
    ),
    "100cam": ScaleProfile(
        name="100cam",
        target_cameras=100,
        monitoring_max_workers=32,
        inference_workers=4,
        inference_batch_size=16,
        inference_batch_timeout_ms=60,
        frame_queue_max_size=1024,
        camera_sampling_interval_seconds=10.0,
        camera_frame_width=640,
        camera_frame_height=360,
        db_pool_size=30,
        db_max_overflow=40,
        notes="City-scale target architecture (100 cameras; requires benchmarked GPU/server hardware).",
    ),
}


def apply_scale_profile(settings: Settings, profile_name: str | None = None) -> Settings:
    """Apply a named scaling profile to a Settings copy without mutating unrelated fields."""
    name = (profile_name or settings.scale_profile or "custom").strip().lower()
    if name in ("", "custom"):
        return settings
    profile = SCALE_PROFILES.get(name)
    if profile is None:
        raise ValueError(
            f"Unknown scale profile {name!r}. Available: {sorted(SCALE_PROFILES.keys())}"
        )
    return settings.model_copy(
        update={
            "scale_profile": profile.name,
            "monitoring_max_workers": profile.monitoring_max_workers,
            "inference_workers": profile.inference_workers,
            "inference_batch_size": profile.inference_batch_size,
            "inference_batch_timeout_ms": profile.inference_batch_timeout_ms,
            "frame_queue_max_size": profile.frame_queue_max_size,
            "camera_sampling_interval_seconds": profile.camera_sampling_interval_seconds,
            "camera_frame_width": profile.camera_frame_width,
            "camera_frame_height": profile.camera_frame_height,
            "db_pool_size": profile.db_pool_size,
            "db_max_overflow": profile.db_max_overflow,
        }
    )


def list_scale_profiles() -> list[dict[str, Any]]:
    """Return all built-in deployment scaling profiles."""
    return [profile.to_dict() for profile in SCALE_PROFILES.values()]
