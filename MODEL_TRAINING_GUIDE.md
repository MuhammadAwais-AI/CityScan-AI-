# CityScan AI — AI Model Training & Dataset Guide

## Current AI Model Status

- **Trained urban-cleanliness weights are NOT bundled in this repository.**
- By default, `YOLO_MODEL_PATH=./models/garbage_detector.pt`. When that file is absent, CityScan AI loads `UnconfiguredModelDetector`, keeps camera monitoring operational, reports `detector_ready: false` at `/api/detector/health`, and **never fabricates fake detections**.
- Generic COCO weights (`yolo11n.pt`) do not accurately detect municipal waste piles, street litter, overflowing dustbins, potholes, or waterlogging.

## Target Detection Classes

CityScan AI maps predicted labels (case-insensitive) via `DEFAULT_CLASS_TO_CATEGORY` in `app/cv_engine/detector.py`:

| Canonical Category | Supported Model Class Labels | Default Severity |
|---|---|---|
| `street_litter` | `street_litter`, `litter`, `trash`, `plastic_bottle`, `plastic_bag`, `waste` | `medium` |
| `garbage_accumulation` | `garbage`, `garbage_pile`, `garbage_accumulation`, `waste_dumping`, `dump`, `rubbish` | `high` |
| `overflowing_dustbin` | `overflowing_dustbin`, `overflowing_bin`, `dustbin_overflow` | `medium` |
| `road_damage` | `pothole`, `road_damage`, `road_crack`, `broken_road`, `asphalt_damage` | `high` |
| `waterlogging` | `waterlogging`, `flooded_road` | `high` |
| `visible_smoke` | `smoke`, `visible_smoke` | `high` |
| `visible_dust_cloud` | `dust`, `dust_cloud`, `visible_dust`, `visible_dust_cloud` | `medium` |

You can extend mappings and per-category confidence thresholds at runtime without editing code using:
- `YOLO_CLASS_MAPPING_JSON`
- `YOLO_CATEGORY_THRESHOLDS_JSON`

## Recommended Training Datasets

1. **Urban Garbage & Litter:**
   - **TACO (Trash Annotations in Context)** — litter in street scenes.
   - **UAVVaste / Litterati / Roboflow Municipal Waste datasets** — roadside waste piles, bags, bottles, and overflowing bins.
   - **Custom CCTV footage** captured at city camera angles (critical to reduce domain shift between close-up smartphone datasets and elevated CCTV views).
2. **Road Damage & Waterlogging:**
   - **RDD2022 (Road Damage Dataset)** — potholes, cracks, and surface damage across diverse road conditions.
   - Local municipal road inspection frames during monsoon/dry seasons.
3. **Smoke (Optional):**
   - Open-fire/open-waste burning smoke datasets (CCTV horizon perspective).

## Recommended Training Workflow (Ultralytics YOLO)

1. Organize your YOLO-format dataset (`images/train`, `images/val`, `labels/train`, `labels/val`) with `dataset.yaml`:
   ```yaml
   path: ./datasets/cityscan_urban
   train: images/train
   val: images/val
   names:
     0: street_litter
     1: garbage_accumulation
     2: overflowing_dustbin
     3: road_damage
     4: waterlogging
   ```
2. Train on a GPU workstation (recommended: `yolo11s.pt` or `yolo11n.pt` for CPU edge deployment):
   ```bash
   yolo detect train data=dataset.yaml model=yolo11n.pt imgsz=640 epochs=100 batch=16
   ```
3. Validate precision, recall, and false-positive rate on **real CCTV night/rain/glare test clips**, then export/copy `best.pt`:
   ```powershell
   Copy-Item runs\detect\train\weights\best.pt models\garbage_detector.pt
   ```
4. Verify model health in CityScan AI:
   - Restart the server or worker and check `GET /api/detector/health` (`ready: true`, `supported_categories`, `device`).
   - Tune `CONFIDENCE_THRESHOLD`, `DETECTION_CONFIRMATION_FRAMES`, and `INCIDENT_COOLDOWN_SECONDS` to minimize false alerts.
