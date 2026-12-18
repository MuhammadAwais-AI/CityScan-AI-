"""Validate trained YOLO weights against datasets/cityscan_urban and emit honest JSON/Markdown evaluation reports."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.cv_engine.detector import resolve_compute_device
from scripts.train_detector import count_dataset_images


def render_eval_markdown(report: dict[str, Any]) -> str:
    metrics = report.get("metrics", {})
    lines = [
        "# CityScan AI — Model Validation Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Weights:** `{report['weights_path']}`",
        f"- **Dataset YAML:** `{report['data_yaml']}`",
        f"- **Device:** `{report['device']}`",
        f"- **Status:** `{report['status']}`",
        "",
        "## Metrics",
        "",
        f"- **mAP@50:** `{metrics.get('map50', 'N/A')}`",
        f"- **mAP@50-95:** `{metrics.get('map', 'N/A')}`",
        f"- **Precision:** `{metrics.get('precision', 'N/A')}`",
        f"- **Recall:** `{metrics.get('recall', 'N/A')}`",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate trained YOLO urban-cleanliness weights")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "models" / "garbage_detector.pt"))
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "datasets" / "cityscan_urban" / "dataset.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--report-dir", type=str, default=str(PROJECT_ROOT / "data" / "benchmarks"))
    args = parser.parse_args(argv)

    weights = Path(args.weights)
    data_yaml = Path(args.data)
    if not weights.is_file():
        print(f"ERROR: Trained weights not found at {weights}. Train or provide a .pt file first.", file=sys.stderr)
        return 2
    if not data_yaml.is_file():
        print(f"ERROR: Dataset YAML not found at {data_yaml}.", file=sys.stderr)
        return 2

    counts = count_dataset_images(data_yaml.parent)
    if counts["val"] == 0:
        print("ERROR: Validation image directory datasets/cityscan_urban/images/val has 0 images.", file=sys.stderr)
        return 2

    from ultralytics import YOLO

    dev = resolve_compute_device(args.device)
    model = YOLO(str(weights))
    val_res = model.val(data=str(data_yaml), imgsz=args.imgsz, device=dev)
    box = getattr(val_res, "box", None)

    metrics = {
        "map50": round(float(getattr(box, "map50", 0.0)), 4) if box is not None else None,
        "map": round(float(getattr(box, "map", 0.0)), 4) if box is not None else None,
        "precision": round(float(getattr(box, "mp", 0.0)), 4) if box is not None else None,
        "recall": round(float(getattr(box, "mr", 0.0)), 4) if box is not None else None,
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "weights_path": str(weights),
        "data_yaml": str(data_yaml),
        "device": dev,
        "imgsz": args.imgsz,
        "status": "validated",
        "metrics": metrics,
    }
    out_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "model_eval.md").write_text(render_eval_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
