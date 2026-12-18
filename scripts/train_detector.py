"""Ultralytics YOLO training entrypoint for CityScan AI urban cleanliness classes."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.cv_engine.detector import resolve_compute_device

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_dataset_images(dataset_dir: Path) -> dict[str, int]:
    """Count real image files inside train and val splits."""
    train_dir = dataset_dir / "images" / "train"
    val_dir = dataset_dir / "images" / "val"
    train_count = sum(1 for p in train_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if train_dir.is_dir() else 0
    val_count = sum(1 for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if val_dir.is_dir() else 0
    return {"train": train_count, "val": val_count}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train CityScan AI urban-cleanliness YOLO model")
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "datasets" / "cityscan_urban" / "dataset.yaml"))
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base YOLO checkpoint or architecture YAML.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", help="cpu | auto | cuda:0")
    parser.add_argument("--single-cls", action="store_true", help="Train all objects as a single class when starting small.")
    parser.add_argument("--export-dest", type=str, default=str(PROJECT_ROOT / "models" / "garbage_detector.pt"))
    parser.add_argument("--check-only", action="store_true", help="Validate dataset readiness without running training.")
    args = parser.parse_args(argv)

    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        print(f"ERROR: Dataset YAML not found: {data_yaml}", file=sys.stderr)
        return 2

    counts = count_dataset_images(data_yaml.parent)
    resolved_dev = resolve_compute_device(args.device)
    print(f"Dataset: {data_yaml} | train_images={counts['train']} | val_images={counts['val']} | device={resolved_dev}")

    if args.check_only:
        return 0

    if counts["train"] == 0 or counts["val"] == 0:
        print(
            "ERROR: No labeled training/validation images found in datasets/cityscan_urban/images/{train,val}. "
            "Populate YOLO-formatted images and labels first (see docs/AI_MODEL_GUIDE.md).",
            file=sys.stderr,
        )
        return 2

    from ultralytics import YOLO

    yolo = YOLO(args.model)
    results = yolo.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=resolved_dev,
        single_cls=args.single_cls,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="cityscan_train",
    )
    save_dir = Path(getattr(results, "save_dir", PROJECT_ROOT / "runs" / "detect" / "cityscan_train"))
    best_pt = save_dir / "weights" / "best.pt"
    if best_pt.is_file():
        dest = Path(args.export_dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"Exported trained weights to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
