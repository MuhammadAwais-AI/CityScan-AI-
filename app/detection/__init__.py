"""Detection package exporting CityScanDetector for reusable image and video inference."""

from app.detection.cityscan_detector import CityScanDetector, VideoEpisode, VideoProcessingSummary

__all__ = ["CityScanDetector", "VideoEpisode", "VideoProcessingSummary"]
