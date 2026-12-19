"""Computer vision detection interfaces, YOLO integration, and temporal filtering."""

from __future__ import annotations

import inspect
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket

logger = logging.getLogger("cityscan.cv_engine.detector")

# Canonical urban cleanliness categories mapped from supported model labels.
DEFAULT_CLASS_TO_CATEGORY: dict[str, str] = {
    "street_litter": "street_litter",
    "litter": "street_litter",
    "trash": "street_litter",
    "plastic_bottle": "street_litter",
    "plastic_bag": "street_litter",
    "waste": "street_litter",
    "garbage": "garbage_accumulation",
    "garbage_pile": "garbage_accumulation",
    "garbage_accumulation": "garbage_accumulation",
    "waste_dumping": "garbage_accumulation",
    "dump": "garbage_accumulation",
    "rubbish": "garbage_accumulation",
    "overflowing_dustbin": "overflowing_dustbin",
    "overflowing_bin": "overflowing_dustbin",
    "dustbin_overflow": "overflowing_dustbin",
    "smoke": "visible_smoke",
    "visible_smoke": "visible_smoke",
    "dust": "visible_dust_cloud",
    "dust_cloud": "visible_dust_cloud",
    "visible_dust": "visible_dust_cloud",
    "visible_dust_cloud": "visible_dust_cloud",
    "pothole": "road_damage",
    "road_damage": "road_damage",
    "road_crack": "road_damage",
    "broken_road": "road_damage",
    "asphalt_damage": "road_damage",
    "waterlogging": "waterlogging",
    "flooded_road": "waterlogging",
}

CATEGORY_SEVERITY_DEFAULTS: dict[str, str] = {
    "street_litter": "medium",
    "garbage_accumulation": "high",
    "overflowing_dustbin": "medium",
    "visible_smoke": "high",
    "visible_dust_cloud": "medium",
    "road_damage": "high",
    "waterlogging": "high",
}

COCO_GENERAL_PROXY_MAPPING: dict[str, str] = {
    "bottle": "street_litter",
    "cup": "street_litter",
}

PUBLIC_DATASET_CATALOG: tuple[dict[str, str], ...] = (
    {
        "name": "TACO (Trash Annotations in Context)",
        "focus": "Street litter, bottles, wrappers, bags",
        "suitability": "Strong seed dataset for street_litter; needs CCTV overhead angle augmentation.",
    },
    {
        "name": "UAVVaste / Municipal Dump Datasets",
        "focus": "Garbage piles and roadside waste dumping",
        "suitability": "Well suited for garbage_accumulation from elevated angles.",
    },
    {
        "name": "RDD2022 (Road Damage Dataset)",
        "focus": "Potholes, alligator cracks, longitudinal road damage",
        "suitability": "Standard public dataset for road_damage detection.",
    },
    {
        "name": "Custom Municipal CCTV Dataset",
        "focus": "City-specific overflowing bins, waterlogging, day/night glare",
        "suitability": "Required for high-precision production deployment on target cameras.",
    },
)


@dataclass(slots=True)
class Detection:
    """Normalized AI detection output for a single frame region."""

    category: str
    confidence: float
    bbox: tuple[int, int, int, int]
    label: str
    severity: str = "medium"
    metadata: dict[str, Any] = field(default_factory=dict)


def bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0 else 0.0


def apply_class_nms(detections: list[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    """Suppress overlapping duplicate boxes per category using greedy Non-Maximum Suppression."""
    if len(detections) <= 1:
        return detections
    threshold = max(0.05, min(1.0, float(iou_threshold)))
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for candidate in ordered:
        suppressed = False
        for existing in kept:
            if existing.category == candidate.category and bbox_iou(existing.bbox, candidate.bbox) >= threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return kept


def _detection_color_bgr(det: Detection) -> tuple[int, int, int]:
    """Return high-contrast BGR box color based on detected class/category."""
    lbl = det.label.strip().lower()
    cat = det.category.strip().lower()
    if "pothole" in lbl or cat == "road_damage":
        return (36, 68, 239)  # Red-orange for potholes / road damage
    if "garbage" in lbl or "litter" in lbl or "bin" in lbl or cat in (
        "garbage_accumulation",
        "street_litter",
        "overflowing_dustbin",
    ):
        return (11, 158, 245)  # Amber-orange for garbage / litter
    return (0, 165, 255)


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    camera_id: str | None = None,
    captured_at: datetime | None = None,
    extra_label: str | None = None,
) -> np.ndarray:
    """Return a copy of frame annotated with bounding boxes, class %, and optional stamp."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w - 1, int(x2)))
        y2 = max(0, min(h - 1, int(y2)))
        color = _detection_color_bgr(det)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        display_name = det.label.strip() if det.label and det.label.strip() else det.category
        text = f"{display_name} {det.confidence * 100.0:.1f}%"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        box_y1 = max(26 if (camera_id or captured_at or extra_label) else 0, y1 - th - baseline - 6)
        cv2.rectangle(
            annotated,
            (x1, box_y1),
            (min(w - 1, x1 + tw + 8), min(h - 1, box_y1 + th + baseline + 6)),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            text,
            (x1 + 4, box_y1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if camera_id or captured_at or extra_label:
        stamp_parts = []
        if camera_id:
            stamp_parts.append(camera_id)
        if captured_at:
            stamp_parts.append(captured_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
        if extra_label:
            stamp_parts.append(extra_label)
        stamp = " | ".join(stamp_parts)
        cv2.rectangle(annotated, (0, 0), (w, 26), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            stamp,
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


def get_hardware_capabilities() -> dict[str, Any]:
    """Inspect whether PyTorch and CUDA GPU acceleration are available on this host."""
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count()) if cuda_ok else 0
        device_name = str(torch.cuda.get_device_name(0)) if cuda_ok and device_count > 0 else None
        return {
            "torch_available": True,
            "cuda_available": cuda_ok,
            "device_count": device_count,
            "device_name": device_name,
        }
    except Exception:
        return {
            "torch_available": False,
            "cuda_available": False,
            "device_count": 0,
            "device_name": None,
        }


def resolve_compute_device(requested_device: str = "cpu") -> str:
    """Resolve 'cpu', 'auto', or 'cuda[:idx]' safely with automatic CPU fallback."""
    normalized = (requested_device or "cpu").strip().lower()
    if normalized == "cpu":
        return "cpu"

    caps = get_hardware_capabilities()
    if normalized == "auto":
        if caps["cuda_available"]:
            logger.info("Using CUDA GPU device (%s) for YOLO inference.", caps["device_name"])
            return "cuda:0"
        return "cpu"

    if normalized.startswith("cuda"):
        if caps["cuda_available"]:
            return normalized
        logger.warning(
            "Requested device %r is unavailable (CUDA not detected). Falling back to CPU.",
            requested_device,
        )
        return "cpu"

    return "cpu"


class TemporalConfirmationFilter:
    """Requires repeated observations across sampled frames to reduce transient false alerts."""

    def __init__(
        self,
        confirmation_frames: int = 2,
        window_seconds: float = 20.0,
    ) -> None:
        self._required = max(1, int(confirmation_frames))
        self._window = timedelta(seconds=max(0.1, float(window_seconds)))
        self._lock = threading.RLock()
        self._history: dict[tuple[str, str], deque[datetime]] = {}

    def filter(self, camera_id: str, captured_at: datetime, detections: list[Detection]) -> list[Detection]:
        """Return only detections whose category reached confirmation_frames within the window."""
        if self._required <= 1 or not detections:
            return detections

        confirmed_categories: set[str] = set()
        seen_in_frame = {det.category for det in detections}
        cutoff = captured_at - self._window

        with self._lock:
            for category in seen_in_frame:
                key = (camera_id, category)
                q = self._history.setdefault(key, deque())
                while q and q[0] < cutoff:
                    q.popleft()
                q.append(captured_at)
                if len(q) >= self._required:
                    confirmed_categories.add(category)

        return [det for det in detections if det.category in confirmed_categories]


class BaseDetector(ABC):
    """Abstract detector interface used by the continuous monitoring worker."""

    uses_temporal_confirmation: bool = False

    @property
    @abstractmethod
    def is_ready(self) -> bool:
        """Whether a real trained model is loaded and ready for inference."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable identifier for the active detection backend."""

    @abstractmethod
    def detect(self, frame_packet: FramePacket) -> list[Detection]:
        """Run detection on a captured frame packet and return normalized detections."""

    def detect_raw(self, frame_packet: FramePacket) -> list[Detection]:
        """Run single-frame detection without temporal-confirmation lag (used by verification)."""
        return self.detect(frame_packet)

    def detect_raw_batch(self, frame_packets: list[FramePacket]) -> list[list[Detection]]:
        """Run batch inference without temporal confirmation, preserving input order."""
        return [self.detect_raw(pkt) for pkt in frame_packets]

    def get_health(self) -> dict[str, Any]:
        """Return structured model readiness, configuration, and execution health."""
        caps = get_hardware_capabilities()
        return {
            "ready": self.is_ready,
            "status": "ready" if self.is_ready else "unavailable",
            "model_name": self.model_name,
            "model_path": None,
            "model_profile": "unconfigured",
            "is_cleanliness_specialized": False,
            "device": "cpu",
            "confidence_threshold": None,
            "iou_threshold": None,
            "supported_categories": sorted(CATEGORY_SEVERITY_DEFAULTS.keys()),
            "public_datasets": list(PUBLIC_DATASET_CATALOG),
            "load_error": None if self.is_ready else "Model not configured.",
            "inference_calls": 0,
            "failed_calls": 0,
            "last_inference_ms": None,
            "cuda_available": bool(caps.get("cuda_available")),
        }


class UnconfiguredModelDetector(BaseDetector):
    """Safe no-op detector used until a trained YOLO model is provided.

    Never fabricates or simulates detections.
    """

    def __init__(self, model_path: str | Path, reason: str | None = None) -> None:
        self._model_path = str(model_path)
        self._reason = reason or f"Trained YOLO weights not found at {self._model_path}"
        self._warned = False

    @property
    def is_ready(self) -> bool:
        return False

    @property
    def model_name(self) -> str:
        return "unconfigured"

    def get_health(self) -> dict[str, Any]:
        caps = get_hardware_capabilities()
        return {
            "ready": False,
            "status": "unavailable",
            "model_name": self.model_name,
            "model_path": self._model_path,
            "model_profile": "unconfigured",
            "is_cleanliness_specialized": False,
            "device": "cpu",
            "confidence_threshold": None,
            "iou_threshold": None,
            "supported_categories": sorted(CATEGORY_SEVERITY_DEFAULTS.keys()),
            "public_datasets": list(PUBLIC_DATASET_CATALOG),
            "load_error": self._reason,
            "inference_calls": 0,
            "failed_calls": 0,
            "last_inference_ms": None,
            "cuda_available": bool(caps.get("cuda_available")),
        }

    def detect(self, frame_packet: FramePacket) -> list[Detection]:
        if not self._warned:
            logger.warning(
                "No trained detection model is loaded (expected at %s). "
                "Monitoring continues capturing frames without generating detections.",
                self._model_path,
            )
            self._warned = True
        return []


ModelLoader = Callable[[str], Any]


def _default_yolo_loader(model_path: str) -> Any:
    from ultralytics import YOLO

    return YOLO(model_path)


class YOLODetector(BaseDetector):
    """Ultralytics YOLO detector with class filtering, CPU/GPU selection, and temporal confirmation."""

    uses_temporal_confirmation: bool = True

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        confirmation_frames: int = 2,
        confirmation_window_seconds: float = 20.0,
        class_mapping: dict[str, str] | None = None,
        category_thresholds: dict[str, float] | None = None,
        model_loader: ModelLoader | None = None,
        model_profile: str = "cleanliness_custom",
        allow_missing_file_for_pretrained: bool = False,
        imgsz: int = 640,
    ) -> None:
        self._model_path = Path(model_path)
        self._model_profile = model_profile
        self._allow_missing_file = allow_missing_file_for_pretrained
        self._imgsz = max(160, int(imgsz))
        self._device = resolve_compute_device(device)
        self._conf = float(confidence_threshold)
        self._iou = float(iou_threshold)
        self._class_mapping = {
            k.strip().lower(): v.strip()
            for k, v in (class_mapping or DEFAULT_CLASS_TO_CATEGORY).items()
        }
        self._category_thresholds = {
            k.strip(): float(v) for k, v in (category_thresholds or {}).items()
        }
        self._temporal_filter = TemporalConfirmationFilter(
            confirmation_frames=confirmation_frames,
            window_seconds=confirmation_window_seconds,
        )
        self._loader = model_loader or _default_yolo_loader
        self._lock = threading.RLock()
        self._model: Any = None
        self._load_error: str | None = None
        self._warned_unready = False
        self._inference_calls: int = 0
        self._failed_calls: int = 0
        self._last_inference_ms: float | None = None

        self._load_model()

    def _load_model(self) -> None:
        if not self._allow_missing_file and not self._model_path.is_file():
            self._load_error = f"Model weights not found at {self._model_path}"
            logger.warning("%s. Real AI detection is disabled until weights are provided.", self._load_error)
            return
        try:
            self._model = self._loader(str(self._model_path))
            self._load_error = None
            logger.info(
                "Loaded YOLO model from %s on device=%s (conf=%.2f, iou=%.2f).",
                self._model_path,
                self._device,
                self._conf,
                self._iou,
            )
        except Exception as exc:
            self._model = None
            self._load_error = str(exc)
            logger.error("Failed to load YOLO model from %s: %s", self._model_path, exc)

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        if self._model is None:
            return "yolo-unloaded"
        return f"yolo:{self._model_path.name} ({self._device})"

    @property
    def load_error(self) -> str | None:
        return self._load_error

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
        """Return YOLO model status, thresholds, category map, and latency telemetry."""
        caps = get_hardware_capabilities()
        is_specialized = self._model_profile == "cleanliness_custom" and self.is_ready
        with self._lock:
            return {
                "ready": self.is_ready,
                "status": "ready" if self.is_ready else "error",
                "model_name": self.model_name,
                "model_path": str(self._model_path),
                "model_profile": self._model_profile,
                "is_cleanliness_specialized": is_specialized,
                "device": self._device,
                "imgsz": self._imgsz,
                "confidence_threshold": self._conf,
                "iou_threshold": self._iou,
                "supported_categories": sorted(set(self._class_mapping.values())),
                "category_thresholds": dict(self._category_thresholds),
                "public_datasets": list(PUBLIC_DATASET_CATALOG),
                "load_error": self._load_error,
                "inference_calls": self._inference_calls,
                "failed_calls": self._failed_calls,
                "last_inference_ms": self._last_inference_ms,
                "cuda_available": bool(caps.get("cuda_available")),
            }

    def _parse_result(self, result: Any) -> list[Detection]:
        """Parse a single YOLO prediction result into normalized urban detections."""
        names = getattr(result, "names", None) or getattr(self._model, "names", {}) or {}
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        parsed: list[Detection] = []
        for box in boxes:
            cls_id = int(self._scalar(box.cls))
            conf = float(self._scalar(box.conf))
            xyxy = [int(round(v)) for v in self._vector(box.xyxy)]
            if len(xyxy) != 4:
                continue

            raw_label = str(names.get(cls_id, cls_id)).strip()
            normalized_label = raw_label.lower().replace(" ", "_")
            category = self._class_mapping.get(normalized_label)
            if not category:
                continue

            min_cat_conf = self._category_thresholds.get(category, self._conf)
            if conf < min_cat_conf:
                continue

            parsed.append(
                Detection(
                    category=category,
                    confidence=conf,
                    bbox=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    label=raw_label,
                    severity=CATEGORY_SEVERITY_DEFAULTS.get(category, "medium"),
                    metadata={
                        "model_class_id": cls_id,
                        "model_name": self.model_name,
                        "device": self._device,
                        "model_profile": self._model_profile,
                    },
                )
            )
        return apply_class_nms(parsed, iou_threshold=self._iou)

    def detect_raw_batch(self, frame_packets: list[FramePacket]) -> list[list[Detection]]:
        """Run batched YOLO inference over multiple frames in one forward call."""
        if not frame_packets:
            return []
        if self._model is None:
            if not self._warned_unready:
                logger.warning("YOLODetector not ready (%s); returning no detections.", self._load_error)
                self._warned_unready = True
            return [[] for _ in frame_packets]

        sources = [pkt.frame for pkt in frame_packets]
        predict_kwargs: dict[str, Any] = {
            "source": sources if len(sources) > 1 else sources[0],
            "conf": self._conf,
            "iou": self._iou,
            "device": self._device,
            "verbose": False,
        }
        try:
            sig = inspect.signature(self._model.predict)
            accepts_imgsz = "imgsz" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_imgsz:
                predict_kwargs["imgsz"] = self._imgsz
        except (TypeError, ValueError):
            predict_kwargs["imgsz"] = self._imgsz

        t0 = time.perf_counter()
        try:
            with self._lock:
                results = self._model.predict(**predict_kwargs)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._inference_calls += len(frame_packets)
                self._last_inference_ms = elapsed_ms
        except Exception as exc:
            with self._lock:
                self._failed_calls += 1
            logger.error("YOLO batch prediction failed: %s", exc)
            raise

        results_list = list(results or [])
        if len(results_list) != len(frame_packets):
            # Fallback pad/truncate safely if a custom/stub model returned mismatched count
            outputs = [self._parse_result(r) for r in results_list[: len(frame_packets)]]
            while len(outputs) < len(frame_packets):
                outputs.append([])
            return outputs
        return [self._parse_result(r) for r in results_list]

    def detect_raw(self, frame_packet: FramePacket) -> list[Detection]:
        """Run YOLO inference on a single frame without temporal-confirmation filtering."""
        return self.detect_raw_batch([frame_packet])[0]

    def detect(self, frame_packet: FramePacket) -> list[Detection]:
        """Run YOLO inference on frame_packet and return confirmed urban-cleanliness detections."""
        raw_detections = self.detect_raw(frame_packet)
        return self._temporal_filter.filter(
            camera_id=frame_packet.camera_id,
            captured_at=frame_packet.captured_at,
            detections=raw_detections,
        )

    @staticmethod
    def _scalar(val: Any) -> float:
        if hasattr(val, "item"):
            return float(val.item())
        if isinstance(val, (list, tuple, np.ndarray)):
            return float(val[0])
        return float(val)

    @staticmethod
    def _vector(val: Any) -> list[float]:
        if hasattr(val, "tolist"):
            data = val.tolist()
            if data and isinstance(data[0], list):
                return [float(x) for x in data[0]]
            return [float(x) for x in data]
        return [float(x) for x in val]


def _parse_json_dict(raw: str) -> dict[str, Any] | None:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object for YOLO mapping/thresholds configuration.")
    return parsed


def create_detector(
    settings: Settings,
    model_loader: ModelLoader | None = None,
) -> BaseDetector:
    """Build the configured detector, safely falling back if weights are missing."""
    model_path = Path(settings.yolo_model_path)
    class_mapping = dict(DEFAULT_CLASS_TO_CATEGORY)
    custom_map = _parse_json_dict(settings.yolo_class_mapping_json)
    if custom_map:
        class_mapping.update({str(k).lower(): str(v) for k, v in custom_map.items()})

    category_thresholds = _parse_json_dict(settings.yolo_category_thresholds_json)

    if not model_path.is_file():
        if settings.yolo_allow_coco_fallback:
            coco_map = dict(COCO_GENERAL_PROXY_MAPPING)
            coco_map.update(class_mapping)
            coco_det = YOLODetector(
                model_path=settings.yolo_coco_model_name,
                device=settings.cv_device,
                confidence_threshold=settings.confidence_threshold,
                iou_threshold=settings.iou_threshold,
                confirmation_frames=settings.detection_confirmation_frames,
                confirmation_window_seconds=settings.detection_confirmation_window_seconds,
                class_mapping=coco_map,
                category_thresholds=category_thresholds,
                model_loader=model_loader,
                model_profile="coco_general",
                allow_missing_file_for_pretrained=True,
                imgsz=settings.yolo_imgsz,
            )
            if coco_det.is_ready:
                logger.warning(
                    "Running general COCO pretrained model (%s) because custom cleanliness weights "
                    "were not found at %s. COCO does NOT detect arbitrary waste dumping or road damage.",
                    settings.yolo_coco_model_name,
                    model_path,
                )
                return coco_det
        return UnconfiguredModelDetector(model_path)

    from app.detection.cityscan_detector import CityScanDetector

    if settings.yolo_model_profile == "cleanliness_custom":
        detector: YOLODetector = CityScanDetector(
            model_path=model_path,
            device=settings.cv_device,
            confidence_threshold=settings.confidence_threshold,
            iou_threshold=settings.iou_threshold,
            confirmation_frames=settings.detection_confirmation_frames,
            confirmation_window_seconds=settings.detection_confirmation_window_seconds,
            class_mapping=class_mapping,
            category_thresholds=category_thresholds,
            model_loader=model_loader,
            imgsz=settings.yolo_imgsz,
        )
    else:
        detector = YOLODetector(
            model_path=model_path,
            device=settings.cv_device,
            confidence_threshold=settings.confidence_threshold,
            iou_threshold=settings.iou_threshold,
            confirmation_frames=settings.detection_confirmation_frames,
            confirmation_window_seconds=settings.detection_confirmation_window_seconds,
            class_mapping=class_mapping,
            category_thresholds=category_thresholds,
            model_loader=model_loader,
            model_profile=settings.yolo_model_profile,
            imgsz=settings.yolo_imgsz,
        )
    if not detector.is_ready:
        return UnconfiguredModelDetector(model_path, reason=detector.load_error)
    return detector


_CLEANLINESS_KEYWORDS = {
    "litter",
    "street_litter",
    "garbage",
    "garbage_pile",
    "garbage_accumulation",
    "overflowing_bin",
    "overflowing_dustbin",
    "pothole",
    "road_crack",
    "road_damage",
    "waterlogging",
    "waste",
}


def discover_models(
    *,
    models_dir: str | Path = "./models",
    configured_model_path: str | Path | None = None,
    device: str = "cpu",
    inspect_weights: bool = True,
) -> dict[str, Any]:
    """Scan local model directories for .pt, .onnx, and .engine files and inspect compatibility."""
    search_root = Path(models_dir)
    candidates: list[Path] = []
    if search_root.is_dir():
        for ext in ("*.pt", "*.onnx", "*.engine"):
            candidates.extend(sorted(search_root.rglob(ext)))

    cfg_path = Path(configured_model_path) if configured_model_path else None
    if cfg_path and cfg_path.is_file() and cfg_path.resolve() not in {c.resolve() for c in candidates}:
        candidates.append(cfg_path)

    caps = get_hardware_capabilities()
    resolved_dev = resolve_compute_device(device)
    discovered: list[dict[str, Any]] = []

    for path in candidates:
        entry: dict[str, Any] = {
            "filename": path.name,
            "path": str(path),
            "format": path.suffix.lstrip(".").lower(),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "compatible": False,
            "status": "discovered",
            "task": "unknown",
            "classes": [],
            "has_cleanliness_classes": False,
            "error": None,
        }
        if inspect_weights:
            try:
                from ultralytics import YOLO

                model = YOLO(str(path))
                names = getattr(model, "names", {}) or {}
                class_list = (
                    [str(names[k]) for k in sorted(names.keys())]
                    if isinstance(names, dict)
                    else [str(x) for x in names]
                )
                normalized = {c.strip().lower().replace(" ", "_") for c in class_list}
                has_clean = bool(normalized & _CLEANLINESS_KEYWORDS)
                entry.update(
                    {
                        "compatible": True,
                        "status": "cleanliness_ready" if has_clean else "coco_general_or_other",
                        "task": str(getattr(model, "task", "detect")),
                        "classes": class_list,
                        "has_cleanliness_classes": has_clean,
                    }
                )
            except Exception as exc:
                entry.update({"compatible": False, "status": "incompatible", "error": str(exc)})
        discovered.append(entry)

    return {
        "models_dir": str(search_root),
        "configured_model_path": str(cfg_path) if cfg_path else None,
        "configured_model_exists": bool(cfg_path and cfg_path.is_file()),
        "discovered_count": len(discovered),
        "models": discovered,
        "resolved_device": resolved_dev,
        "cuda_available": bool(caps.get("cuda_available")),
        "custom_training_required": not any(m.get("has_cleanliness_classes") for m in discovered),
    }
