"""Reusable custom-trained YOLO detector module (pothole + garbage) for CityScan AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import psutil

from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import (
    DEFAULT_CLASS_TO_CATEGORY,
    BaseDetector,
    Detection,
    ModelLoader,
    YOLODetector,
    draw_detections,
)

logger = logging.getLogger("cityscan.detection.cityscan_detector")

_SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(slots=True)
class VideoEpisode:
    """Clean deduplicated detection episode extracted during streaming video processing."""

    frame_index: int
    captured_at: datetime
    frame: np.ndarray
    detections: list[Detection]
    evidence_path: str | None = None
    categories: list[str] = field(default_factory=list)


@dataclass(slots=True)
class VideoProcessingSummary:
    """Actual measured results from running CityScanDetector over a video file."""

    video_path: str
    output_video_path: str | None
    total_video_frames: int
    frames_processed: int
    total_detections: int
    pothole_detections: int
    garbage_detections: int
    unique_event_episodes: int
    pothole_episodes: int
    garbage_episodes: int
    processing_fps: float
    avg_inference_ms: float
    p95_inference_ms: float
    peak_rss_mb: float
    device: str
    is_simulated: bool
    evidence_paths: list[str]
    episodes: list[VideoEpisode] = field(default_factory=list)


class CityScanDetector(YOLODetector):
    """Reusable single-load YOLO engine specialized for CityScan AI urban detection.

    Loads custom YOLO weights (default `models/cityscan_detector_v2.pt`) once per instance
    and reuses the loaded checkpoint across images, prerecorded videos, and CCTV feeds.
    Never silently substitutes a generic COCO model or fabricates detections.
    """

    def __init__(
        self,
        model_path: str | Path = "./models/cityscan_detector_v2.pt",
        *,
        device: str = "auto",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        confirmation_frames: int = 1,
        confirmation_window_seconds: float = 20.0,
        class_mapping: dict[str, str] | None = None,
        category_thresholds: dict[str, float] | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        self.load_time_seconds: float = 0.0
        merged_map = dict(DEFAULT_CLASS_TO_CATEGORY)
        if class_mapping:
            merged_map.update({k.strip().lower(): v.strip() for k, v in class_mapping.items()})
        t0 = time.perf_counter()
        super().__init__(
            model_path=model_path,
            device=device,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            confirmation_frames=confirmation_frames,
            confirmation_window_seconds=confirmation_window_seconds,
            class_mapping=merged_map,
            category_thresholds=category_thresholds,
            model_loader=model_loader,
            model_profile="cleanliness_custom",
            allow_missing_file_for_pretrained=False,
            imgsz=imgsz,
        )
        self.load_time_seconds = round(time.perf_counter() - t0, 4)

    @property
    def class_names(self) -> dict[int, str]:
        """Inspect actual class ID -> label mapping embedded in the loaded YOLO checkpoint."""
        if self._model is None:
            return {}
        raw = getattr(self._model, "names", {}) or {}
        if isinstance(raw, dict):
            return {int(k): str(v) for k, v in raw.items()}
        if isinstance(raw, (list, tuple)):
            return {idx: str(name) for idx, name in enumerate(raw)}
        return {}

    def get_health(self) -> dict[str, Any]:
        payload = super().get_health()
        classes = self.class_names
        size_mb = (
            round(self._model_path.stat().st_size / (1024 * 1024), 2)
            if self._model_path.is_file()
            else None
        )
        payload["class_names"] = classes
        payload["num_classes"] = len(classes)
        payload["model_size_mb"] = size_mb
        payload["load_time_seconds"] = self.load_time_seconds
        return payload

    def _classify_counts(self, detections: list[Detection]) -> tuple[int, int]:
        potholes = 0
        garbage = 0
        for det in detections:
            lbl = det.label.strip().lower()
            cat = det.category.strip().lower()
            if "pothole" in lbl or cat == "road_damage":
                potholes += 1
            elif "garbage" in lbl or "litter" in lbl or "bin" in lbl or cat in (
                "garbage_accumulation",
                "street_litter",
                "overflowing_dustbin",
            ):
                garbage += 1
        return potholes, garbage

    def detect_image(
        self,
        image_input: str | Path | np.ndarray,
        *,
        camera_id: str = "IMAGE_INPUT",
        conf: float | None = None,
        imgsz: int | None = None,
        resize_to: tuple[int, int] | None = None,
        draw: bool = True,
    ) -> dict[str, Any]:
        """Run inference on an image file path or BGR numpy array with safe error handling."""
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.is_file():
                return {
                    "success": False,
                    "error": f"Image file not found: {img_path}",
                    "total_detections": 0,
                    "pothole_count": 0,
                    "garbage_count": 0,
                    "detections": [],
                    "annotated_image": None,
                }
            if img_path.suffix.lower() not in _SUPPORTED_IMAGE_SUFFIXES:
                return {
                    "success": False,
                    "error": f"Unsupported image format {img_path.suffix!r}",
                    "total_detections": 0,
                    "pothole_count": 0,
                    "garbage_count": 0,
                    "detections": [],
                    "annotated_image": None,
                }
            frame = cv2.imread(str(img_path))
        elif isinstance(image_input, np.ndarray):
            frame = image_input.copy()
        else:
            frame = None

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return {
                "success": False,
                "error": "Invalid or unreadable image input.",
                "total_detections": 0,
                "pothole_count": 0,
                "garbage_count": 0,
                "detections": [],
                "annotated_image": None,
            }

        if not self.is_ready:
            return {
                "success": False,
                "error": self._load_error or f"Model weights not loaded from {self._model_path}.",
                "total_detections": 0,
                "pothole_count": 0,
                "garbage_count": 0,
                "detections": [],
                "annotated_image": frame.copy() if draw else None,
            }

        if resize_to is not None:
            tw, th = int(resize_to[0]), int(resize_to[1])
            if frame.shape[1] != tw or frame.shape[0] != th:
                frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)

        now = datetime.now(timezone.utc)
        packet = FramePacket(
            camera_id=camera_id,
            frame=frame,
            captured_at=now,
            source_type=SourceType.SIMULATED,
            is_simulated=True,
            width=frame.shape[1],
            height=frame.shape[0],
            frame_index=1,
        )

        # Allow per-call override safely while restoring configured defaults
        prev_conf, prev_imgsz = self._conf, self._imgsz
        t0 = time.perf_counter()
        try:
            with self._lock:
                if conf is not None:
                    self._conf = float(conf)
                if imgsz is not None:
                    self._imgsz = max(160, int(imgsz))
                detections = self.detect_raw(packet)
        except Exception as exc:
            logger.error("Image detection failed for %s: %s", camera_id, exc)
            return {
                "success": False,
                "error": str(exc),
                "total_detections": 0,
                "pothole_count": 0,
                "garbage_count": 0,
                "detections": [],
                "annotated_image": frame.copy() if draw else None,
            }
        finally:
            self._conf = prev_conf
            self._imgsz = prev_imgsz

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        potholes, garbage = self._classify_counts(detections)
        annotated = (
            draw_detections(frame, detections, camera_id=camera_id, captured_at=now)
            if draw
            else None
        )
        return {
            "success": True,
            "error": None,
            "width": frame.shape[1],
            "height": frame.shape[0],
            "device": self._device,
            "model_name": self.model_name,
            "class_names": self.class_names,
            "inference_ms": infer_ms,
            "total_detections": len(detections),
            "pothole_count": potholes,
            "garbage_count": garbage,
            "detections": [
                {
                    "class_id": det.metadata.get("model_class_id"),
                    "class_name": det.label,
                    "category": det.category,
                    "confidence": round(float(det.confidence), 4),
                    "confidence_pct": round(float(det.confidence) * 100.0, 1),
                    "severity": det.severity,
                    "bbox": list(det.bbox),
                }
                for det in detections
            ],
            "raw_detections": detections,
            "annotated_image": annotated,
        }

    def process_video(
        self,
        video_path: str | Path,
        *,
        camera_id: str = "SIM_VIDEO_01",
        output_video_path: str | Path | None = None,
        evidence_dir: str | Path | None = None,
        sample_every_n_frames: int = 1,
        max_frames: int | None = None,
        conf: float | None = None,
        imgsz: int | None = None,
        resize_width: int = 640,
        resize_height: int = 480,
        episode_gap_frames: int = 15,
    ) -> VideoProcessingSummary:
        """Stream-process a video file frame-by-frame without buffering full footage in RAM."""
        prev_conf, prev_imgsz = self._conf, self._imgsz
        try:
            with self._lock:
                if conf is not None:
                    self._conf = float(conf)
                if imgsz is not None:
                    self._imgsz = max(160, int(imgsz))
                return stream_process_video(
                    self,
                    video_path,
                    camera_id=camera_id,
                    output_video_path=output_video_path,
                    evidence_dir=evidence_dir,
                    sample_every_n_frames=sample_every_n_frames,
                    max_frames=max_frames,
                    resize_width=resize_width,
                    resize_height=resize_height,
                    episode_gap_frames=episode_gap_frames,
                )
        finally:
            self._conf = prev_conf
            self._imgsz = prev_imgsz


def stream_process_video(
    detector: BaseDetector,
    video_path: str | Path,
    *,
    camera_id: str = "SIM_VIDEO_01",
    output_video_path: str | Path | None = None,
    evidence_dir: str | Path | None = None,
    sample_every_n_frames: int = 1,
    max_frames: int | None = None,
    resize_width: int = 640,
    resize_height: int = 480,
    episode_gap_frames: int = 15,
) -> VideoProcessingSummary:
    """Shared streaming video processor for any BaseDetector without loading full video into RAM."""
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    if not detector.is_ready:
        raise RuntimeError(getattr(detector, "load_error", None) or "Model weights are not loaded.")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise OSError(f"Failed to open video stream: {src}")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    if src_fps <= 0.1 or src_fps > 120.0:
        src_fps = 10.0
    stride = max(1, int(sample_every_n_frames))

    writer: cv2.VideoWriter | None = None
    resolved_out_video: Path | None = None
    if output_video_path is not None:
        resolved_out_video = Path(output_video_path)
        resolved_out_video.parent.mkdir(parents=True, exist_ok=True)
        out_fps = max(1.0, src_fps / stride)
        writer = cv2.VideoWriter(
            str(resolved_out_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            out_fps,
            (resize_width, resize_height),
        )
        if not writer.isOpened():
            resolved_out_video = resolved_out_video.with_suffix(".avi")
            writer = cv2.VideoWriter(
                str(resolved_out_video),
                cv2.VideoWriter_fourcc(*"MJPG"),
                out_fps,
                (resize_width, resize_height),
            )

    ev_dir = Path(evidence_dir) if evidence_dir else None
    if ev_dir is not None:
        ev_dir.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process()
    rss_peak_mb = proc.memory_info().rss / (1024 * 1024)
    latencies_ms: list[float] = []
    evidence_paths: list[str] = []
    episodes: list[VideoEpisode] = []
    total_dets = 0
    pothole_dets = 0
    garbage_dets = 0
    processed_frames = 0
    frame_idx = 0
    unique_episodes = 0
    pothole_episodes = 0
    garbage_episodes = 0
    last_episode_seen: dict[str, int] = {}

    t_start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            if (frame_idx - 1) % stride != 0:
                continue
            if max_frames is not None and processed_frames >= max_frames:
                break

            if frame.shape[1] != resize_width or frame.shape[0] != resize_height:
                frame = cv2.resize(
                    frame, (resize_width, resize_height), interpolation=cv2.INTER_AREA
                )

            now = datetime.now(timezone.utc)
            pkt = FramePacket(
                camera_id=camera_id,
                frame=frame,
                captured_at=now,
                source_type=SourceType.SIMULATED,
                is_simulated=True,
                width=resize_width,
                height=resize_height,
                frame_index=frame_idx,
            )
            t_inf = time.perf_counter()
            dets = detector.detect_raw(pkt)
            latencies_ms.append((time.perf_counter() - t_inf) * 1000.0)

            frame_potholes = 0
            frame_garbage = 0
            for d in dets:
                lbl = d.label.strip().lower()
                cat = d.category.strip().lower()
                if "pothole" in lbl or cat == "road_damage":
                    pothole_dets += 1
                    frame_potholes += 1
                elif "garbage" in lbl or "litter" in lbl or "bin" in lbl or cat in (
                    "garbage_accumulation",
                    "street_litter",
                    "overflowing_dustbin",
                ):
                    garbage_dets += 1
                    frame_garbage += 1
            total_dets += len(dets)

            new_categories: list[str] = []
            seen_this_frame: set[str] = set()
            for det in dets:
                cat_key = det.category
                if cat_key in seen_this_frame:
                    continue
                seen_this_frame.add(cat_key)
                last_idx = last_episode_seen.get(cat_key, -episode_gap_frames - 1)
                if (processed_frames - last_idx) > episode_gap_frames:
                    unique_episodes += 1
                    new_categories.append(cat_key)
                    lbl = det.label.strip().lower()
                    cat_l = cat_key.strip().lower()
                    if "pothole" in lbl or cat_l == "road_damage":
                        pothole_episodes += 1
                    elif "garbage" in lbl or "litter" in lbl or "bin" in lbl or cat_l in (
                        "garbage_accumulation",
                        "street_litter",
                        "overflowing_dustbin",
                    ):
                        garbage_episodes += 1
                last_episode_seen[cat_key] = processed_frames

            new_episode_dets = [d for d in dets if d.category in new_categories]

            count_label = f"Pothole:{frame_potholes} Garbage:{frame_garbage}"
            annotated = draw_detections(
                frame,
                dets,
                camera_id=f"{camera_id} [SIMULATED CCTV]",
                captured_at=now,
                extra_label=count_label,
            )
            if writer is not None and writer.isOpened():
                writer.write(annotated)

            if new_episode_dets:
                ev_path_str: str | None = None
                if ev_dir is not None:
                    ev_path = ev_dir / f"{camera_id}_frame_{frame_idx:05d}.jpg"
                    cv2.imwrite(str(ev_path), annotated)
                    ev_path_str = str(ev_path)
                    evidence_paths.append(ev_path_str)
                # Keep at most 10 clean episode frames in memory to stay RAM-safe on huge videos
                if len(episodes) < 10:
                    episodes.append(
                        VideoEpisode(
                            frame_index=frame_idx,
                            captured_at=now,
                            frame=frame.copy(),
                            detections=list(new_episode_dets),
                            evidence_path=ev_path_str,
                            categories=new_categories,
                        )
                    )

            processed_frames += 1
            rss_now = proc.memory_info().rss / (1024 * 1024)
            if rss_now > rss_peak_mb:
                rss_peak_mb = rss_now
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    elapsed_s = max(0.001, time.perf_counter() - t_start)
    sorted_lat = sorted(latencies_ms)
    avg_ms = round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1))) if sorted_lat else 0
    p95_ms = round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0

    health_dev = getattr(detector, "_device", "cpu")
    return VideoProcessingSummary(
        video_path=str(src),
        output_video_path=str(resolved_out_video) if resolved_out_video else None,
        total_video_frames=total_video_frames,
        frames_processed=processed_frames,
        total_detections=total_dets,
        pothole_detections=pothole_dets,
        garbage_detections=garbage_dets,
        unique_event_episodes=unique_episodes,
        pothole_episodes=pothole_episodes,
        garbage_episodes=garbage_episodes,
        processing_fps=round(processed_frames / elapsed_s, 2),
        avg_inference_ms=avg_ms,
        p95_inference_ms=p95_ms,
        peak_rss_mb=round(rss_peak_mb, 1),
        device=str(health_dev),
        is_simulated=True,
        evidence_paths=evidence_paths,
        episodes=episodes,
    )
