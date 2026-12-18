# Garbage Dataset Collection & Annotation Guide

## Directory Layout
```text
datasets/cityscan_garbage/
├── dataset.yaml          # Single-class starter config (0: garbage)
├── images/
│   ├── train/            # Training images (.jpg/.png)
│   └── val/              # Validation images (.jpg/.png)
└── labels/
    ├── train/            # YOLO .txt files (0 xc yc w h)
    └── val/              # YOLO .txt files
```

## How to Obtain & Annotate Real Garbage Images
1. **Public Datasets (Download Directly):**
   - **TACO** (`tacodataset.org`) — Litter & waste objects in urban scenes.
   - **UAVVaste** — Aerial/elevated waste pile dataset (closer to overhead CCTV perspective).
   - **Roboflow Universe** (filter for permissive MIT/CC-BY licenses, search `"garbage detection"` or `"trash street"` and export in **YOLO v11 / YOLOv8** format).
2. **Capture Your Own Local Street Test Frames:**
   - Record short outdoor MP4 clips from a phone/webcam at elevated street angle (avoid private faces/plates) and extract frames cleanly, or use frames saved from `data/uploads/`.
3. **Annotate Locally with Free Open-Source Tools:**
   - **Label Studio** (`pip install label-studio` -> Object Detection template -> Export YOLO format) or **CVAT** (`cvat.ai` / Docker).
   - Use class `0: garbage` when starting with a focused single-class model, or switch to `datasets/cityscan_urban/dataset.yaml` for all 5 urban classes (`litter`, `garbage_pile`, `overflowing_bin`, `pothole`, `road_crack`).
4. **Validate Split & Train:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\prepare_garbage_dataset.py --raw-images <img_dir> --raw-labels <lbl_dir>
   .\.venv\Scripts\python.exe scripts\train_detector.py --data datasets\cityscan_garbage\dataset.yaml --single-cls --epochs 50 --imgsz 640 --device cpu
   .\.venv\Scripts\python.exe scripts\validate_detector.py --data datasets\cityscan_garbage\dataset.yaml
   ```
   `garbage_detector.pt` is written to `models/garbage_detector.pt` **only after real training completes**.
