# CityScan AI — AI Model & Dataset Guide (`docs/AI_MODEL_GUIDE.md`)

See also [MODEL_TRAINING_GUIDE.md](../MODEL_TRAINING_GUIDE.md).

## Modular Detector Architecture (`app/cv_engine/detector.py`)
CityScan AI defines three explicit runtime states exposed at `GET /api/detector/health`:
1. **`unconfigured` (`UnconfiguredModelDetector`):** Default when `./models/garbage_detector.pt` does not exist. Streams remain healthy and **zero fake detections are generated**.
2. **`coco_general` (`YOLODetector`, `YOLO_ALLOW_COCO_FALLBACK=true`):** Uses general pretrained COCO weights (`yolo11n.pt`) for basic object demos, clearly tagged `is_cleanliness_specialized: false`. Generic COCO does **not** detect garbage piles, overflowing bins, road potholes, or waterlogging.
3. **`cleanliness_custom` (`YOLODetector`, recommended production):** Loads custom-trained YOLO weights from `YOLO_MODEL_PATH`, runs `detect_raw_batch()`, applies `apply_class_nms()` (`IOU_THRESHOLD`) and `TemporalConfirmationFilter` (`DETECTION_CONFIRMATION_FRAMES`), and maps classes across `street_litter`, `garbage_accumulation`, `overflowing_dustbin`, `road_damage`, `waterlogging`, `visible_smoke`, and `visible_dust_cloud`.

## Public Dataset Evaluation
- **TACO:** Street litter objects (`bottle`, `wrapper`, `plastic bag`) — good seed data, requires top-down CCTV viewpoint augmentation.
- **UAVVaste / Municipal Dump Datasets:** Roadside garbage piles and illegal dumping scenes.
- **RDD2022:** Potholes and road surface cracks for `road_damage`.
- **Municipal CCTV Clips:** Essential fine-tuning data for real camera angles, night infrared, rain reflections, and local bin shapes.
