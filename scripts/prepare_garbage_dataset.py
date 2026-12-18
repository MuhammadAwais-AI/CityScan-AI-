"""Dataset inspection, annotation verification, and split utility for CityScan AI garbage detection.

Does NOT fabricate fake training images or fake labels. Only organizes and validates
real user-supplied YOLO images + .txt label files under datasets/cityscan_garbage/
or datasets/cityscan_urban/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_yolo_label_file(label_path: Path, num_classes: int) -> list[str]:
    """Validate normalized YOLO label lines: <class_id> <xc> <yc> <w> <h>."""
    errors: list[str] = []
    if not label_path.is_file():
        return [f"Missing label file: {label_path}"]
    for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        cleaned = raw.strip()
        if not cleaned:
            continue
        parts = cleaned.split()
        if len(parts) != 5:
            errors.append(f"{label_path.name}:{line_no}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            errors.append(f"{label_path.name}:{line_no}: non-numeric token")
            continue
        if cls_id < 0 or cls_id >= num_classes:
            errors.append(f"{label_path.name}:{line_no}: class_id {cls_id} out of [0, {num_classes - 1}]")
        if any(c < 0.0 or c > 1.0 for c in coords):
            errors.append(f"{label_path.name}:{line_no}: normalized coordinates out of [0, 1]")
    return errors


def inspect_dataset(dataset_dir: Path, num_classes: int) -> dict[str, Any]:
    """Inspect existing train/val splits and return real image/annotation counts."""
    summary: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "num_classes": num_classes,
        "splits": {},
        "validation_errors": [],
        "ready_to_train": False,
    }
    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        imgs = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS] if img_dir.is_dir() else []
        matched = 0
        for img in imgs:
            lbl = lbl_dir / f"{img.stem}.txt"
            if lbl.is_file():
                matched += 1
                summary["validation_errors"].extend(validate_yolo_label_file(lbl, num_classes)[:5])
        summary["splits"][split] = {"images": len(imgs), "matched_labels": matched}

    summary["ready_to_train"] = (
        summary["splits"]["train"]["matched_labels"] > 0
        and summary["splits"]["val"]["matched_labels"] > 0
        and len(summary["validation_errors"]) == 0
    )
    return summary


def split_raw_folder(
    *,
    raw_images: Path,
    raw_labels: Path,
    dataset_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, int]:
    """Copy verified image+label pairs from a raw annotated folder into train/val splits."""
    pairs: list[tuple[Path, Path]] = []
    if not raw_images.is_dir() or not raw_labels.is_dir():
        raise FileNotFoundError("Both --raw-images and --raw-labels directories must exist.")
    for img in sorted(raw_images.iterdir()):
        if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
            lbl = raw_labels / f"{img.stem}.txt"
            if lbl.is_file():
                pairs.append((img, lbl))
    if not pairs:
        raise ValueError(f"No matching image+.txt label pairs found under {raw_images} and {raw_labels}.")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    val_count = max(1, int(round(len(pairs) * max(0.05, min(0.5, val_ratio))))) if len(pairs) > 1 else 0
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    for split_name, subset in (("train", train_pairs), ("val", val_pairs)):
        img_out = dataset_dir / "images" / split_name
        lbl_out = dataset_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img, lbl in subset:
            shutil.copy2(img, img_out / img.name)
            shutil.copy2(lbl, lbl_out / lbl.name)

    return {"train_copied": len(train_pairs), "val_copied": len(val_pairs)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and validate CityScan AI garbage YOLO dataset")
    parser.add_argument("--dataset-dir", type=str, default=str(PROJECT_ROOT / "datasets" / "cityscan_garbage"))
    parser.add_argument("--num-classes", type=int, default=1)
    parser.add_argument("--raw-images", type=str, default=None, help="Optional folder of annotated images to split.")
    parser.add_argument("--raw-labels", type=str, default=None, help="Optional folder of matching YOLO .txt labels.")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args(argv)

    ds_dir = Path(args.dataset_dir)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (ds_dir / sub).mkdir(parents=True, exist_ok=True)

    if args.raw_images and args.raw_labels:
        res = split_raw_folder(
            raw_images=Path(args.raw_images),
            raw_labels=Path(args.raw_labels),
            dataset_dir=ds_dir,
            val_ratio=args.val_ratio,
        )
        print("Split result:", json.dumps(res))

    report = inspect_dataset(ds_dir, num_classes=args.num_classes)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
