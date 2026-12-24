# CityScan AI

Autonomous 24/7 smart-city cleanliness & urban-issue monitoring, evidence capture, authority alerting, and 24-hour resolution verification platform.

> **Honesty & Readiness Note:** CityScan AI includes both a **Streamlit Community Cloud** interface (`streamlit_app.py`) and the full **FastAPI + Web Command Center** backend (`app/main.py`). The custom-trained YOLO model at `models/cityscan_detector_v2.pt` (`25.36 MB`, classes `{0: 'garbage', 1: 'pothole'}`) is included in this repository and loaded directly without retraining or duplicating weights. It supports **2** trained classes (`garbage` and `pothole`) only — `poor-sanitation` is **not** present in these weights and is not fabricated. When `YOLO_MODEL_PATH` is missing, CityScan AI falls back to `UnconfiguredModelDetector` without fabricating fake detections. **No physical CCTV cameras are attached** — uploaded images, prerecorded videos, and uploaded before/after 24-hour verification checks are explicitly labeled `SIMULATED`, `SIMULATED CCTV`, or `ADMIN UPLOADED — DEMO MODE`.

## Problem Statement

Municipal sanitation teams rely heavily on reactive citizen complaints and manual inspections, making it difficult to detect roadside dumping, overflowing bins, road potholes, or waterlogging continuously—and even harder to confirm whether reported issues stay clean after dispatch. CityScan AI closes that loop by turning existing RTSP camera infrastructure into an automated detect → alert → 24-hour re-verify pipeline.

## Key Features

- **Autonomous 24/7 Monitoring:** Continuous background stream sampling (default 5s interval) across RTSP cameras, local webcams, or clearly labeled simulated street videos.
- **Modular Video Ingestion:** Supports `OpenCV`, `FFmpeg`, `GStreamer`, and `MediaMTX` with automatic OpenCV fallback, credential redaction, disconnect detection, and auto-reconnect.
- **Shared Batched AI Inference:** `BoundedFrameQueue` (`drop_oldest` backpressure) feeding `SharedInferenceService` worker threads, temporal confirmation filtering, and `/api/detector/health` monitoring.
- **Incident Lifecycle & Assignment:** Automatic incident creation (`New` → `Reported` → `In Progress` → `Resolved` / `Reopened`), duplicate suppression, team assignment (`PATCH /api/incidents/{id}/assign`), and original + annotated evidence JPG capture.
- **Persistent 24-Hour Verification:** Database-backed scheduler (`24h` production / `120s` demo mode) that survives restarts, captures fresh verification evidence, compares similarity, retries offline cameras, and never marks offline checks as `Resolved`.
- **Authority Alerts & Security Audit:** SMTP notifications (with retry & clearly labeled `simulated` fallback), `PBKDF2-SHA256` RBAC (`admin`, `operator`, `viewer`), HMAC bearer auth, security headers, and audit logging.

## Technology Stack

- **Backend & API:** Python 3.13, FastAPI, Uvicorn, Pydantic v2
- **Computer Vision:** Ultralytics YOLO, OpenCV (`opencv-python`), NumPy, PyTorch (CPU or optional CUDA)
- **Database & Migrations:** SQLAlchemy 2.0, Alembic, PostgreSQL 16 (`psycopg2-binary`), SQLite WAL fallback
- **Queueing, Storage & Relay:** Redis 7 (with local fallback), MinIO / AWS S3 (`boto3`, with local disk fallback), MediaMTX, FFmpeg, GStreamer
- **Frontend:** Responsive HTML5 / CSS3 / Vanilla JavaScript Command Center

## Documentation Index

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Decoupled 100-camera component architecture & data flow.
- [docs/API.md](docs/API.md) — REST endpoints, RBAC, rate limits, digest reports, and verification routes.
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — `configs/{dev,demo,prod}.env.example`, Docker Compose (`postgres`, `redis`, `minio`, `mediamtx`, `nginx`), and cloud VPS cost estimates.
- [docs/AI_MODEL_GUIDE.md](docs/AI_MODEL_GUIDE.md) & [MODEL_TRAINING_GUIDE.md](MODEL_TRAINING_GUIDE.md) — Modular YOLO interface, COCO distinction, datasets, and fine-tuning.
- [docs/CAMERA_SETUP.md](docs/CAMERA_SETUP.md) — RTSP credential protection, webcams, MediaMTX, FFmpeg, GStreamer.
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md) & [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) — Multi-stream load testing results (`1`–`100` streams).
- [docs/SECURITY.md](docs/SECURITY.md) — PBKDF2 auth, RBAC, rate limiting, upload size caps, backups, and security checklist.
- [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md) — Local `.venv` installation and environment variable reference.
- [SCALABILITY.md](SCALABILITY.md) — `4cam`–`100cam` deployment profiles and hardware capacity notes.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Contribution guidelines and security checklist.

---

## Architecture Overview

```text
+-----------------------+      +-------------------------+      +------------------------+
|  RTSP / Webcam /      | ---> |  MonitoringWorker       | ---> |  YOLODetector          |
|  Simulated Video      | 5s   |  (ThreadPoolExecutor)   |      |  (Ultralytics + CPU/   |
|  (CameraStream)       |      |  Non-blocking per-cam   |      |   GPU + Temporal Filter|
+-----------------------+      +-------------------------+      +------------------------+
                                           |                                 |
                                           v                                 v
+-----------------------+      +-------------------------+      +------------------------+
|  NotificationService  | <--- |  IncidentService        | ---> |  SQLite (WAL Mode)     |
|  (SMTP + Retries /    |      |  (Evidence + Cooldown   |      |  cameras, incidents,   |
|   Simulated Mode)     |      |   Duplicate Prevention) |      |  verifications,        |
+-----------------------+      +-------------------------+      |  scheduled_jobs,       |
           ^                               |                    |  notifications         |
           |                               v                    +------------------------+
+-----------------------+      +-------------------------+                   ^
|  FastAPI + Web UI     | <--- |  VerificationScheduler  | -----------------+
|  (Admin Auth, Map,    |      |  & VerificationService  |
|   Gallery, Reports)   |      |  (24h / Demo Interval)  |
+-----------------------+      +-------------------------+
```

### Folder Structure

```text
CityScan AI/
├── app/
│   ├── config.py                  # Typed Pydantic settings (.env)
│   ├── logging_config.py          # Logging with automatic RTSP credential masking
│   ├── main.py                    # FastAPI app, lifespan workers, REST API, static UI
│   ├── runtime.py                 # Lifecycle-managed AppRuntime wiring all services
│   ├── security.py                # RTSP masking, constant-time login, HMAC session tokens
│   ├── detection/
│   │   └── cityscan_detector.py   # Reusable single-load custom YOLO detector (pothole + garbage)
│   ├── cv_engine/
│   │   ├── camera_stream.py       # Multi-backend stream wrapper, auto-reconnect, health & drop metrics
│   │   ├── detector.py            # YOLODetector (single & batched), TemporalConfirmationFilter
│   │   ├── inference_service.py   # BoundedFrameQueue & SharedInferenceService worker pool
│   │   └── ingestion.py           # Modular FFmpeg, GStreamer, MediaMTX & OpenCV ingestion backends
│   ├── database/
│   │   ├── models.py              # ORM tables (cameras, incidents, verifications, users, teams, audit_logs...)
│   │   ├── repositories.py        # Repository abstractions for cameras, incidents, evidence, RBAC, audit
│   │   └── session.py             # SQLAlchemy pooling (PostgreSQL) & SQLite WAL fallback
│   └── services/
│       ├── camera_manager.py      # Multi-camera registry, failure isolation, JSON/${ENV} loader
│       ├── incident_service.py    # Incident creation, assignment, evidence saving, cooldown dedup
│       ├── monitoring_worker.py   # Continuous frame-sampling worker
│       ├── notification_service.py# Authority alerts (SMTP w/ retries or simulated mode)
│       ├── redis_service.py       # Bounded queues, DLQ & TTL cache with local fallback
│       ├── report_service.py      # Analytics summary and CSV/PDF/XLSX report exports
│       ├── storage_service.py     # MinIO/S3 object storage with local disk fallback
│       └── verification_service.py# Persistent 24h job recovery, before/after upload check, admin review
├── .streamlit/
│   └── config.toml                # Streamlit dark theme and server config
├── models/
│   └── cityscan_detector_v2.pt    # Trained custom YOLO model (25.36 MB, classes: garbage, pothole)
├── streamlit_app.py               # Streamlit Community Cloud entry point
├── packages.txt                   # Linux system libraries for OpenCV on Streamlit Cloud
├── configs/                       # Separate environment profiles (dev, demo, prod)
├── data/
│   ├── evidence/                  # Saved original & annotated incident/verification JPGs
│   └── uploads/                   # Uploaded demo street videos
├── frontend/
│   ├── index.html                 # Responsive command-center dashboard
│   ├── styles.css                 # Dark smart-city UI theme
│   └── app.js                     # Auth, live previews, map, gallery, 24h verification UI
├── scripts/
│   ├── backup_db.py             # SQLite online backup & PostgreSQL pg_dump helper
│   ├── benchmark_multistream.py # Progressive 1–100 stream pipeline & CPU YOLO benchmark tool
│   ├── generate_demo_video.py   # Generates a sample simulated street video
│   ├── run_ai_worker.py         # Standalone distributed AI inference worker
│   ├── test_two_virtual_cameras.py # Two-virtual-camera MP4 isolation & latency MVP check
│   ├── train_detector.py        # Ultralytics YOLO urban-cleanliness training CLI
│   ├── validate_detector.py     # Model validation & metrics report generator
│   ├── init_db.py                 # Standalone schema & default config initializer
│   ├── register_task_scheduler.ps1# Windows Task Scheduler registration helper
│   ├── run_monitor.py             # Headless 24/7 monitoring + verification runner
│   ├── run_server.py              # Single-command FastAPI + Dashboard + Background runner
│   └── run_task_worker.py         # Redis event & alert-retry background consumer
├── tests/                         # Automated tests across Phases 1–7
├── .env.example
├── cameras.example.json
└── requirements.txt
```

---

## Installation (Windows PowerShell)

1. **Create and activate the virtual environment (`.venv`):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If script execution is blocked, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once.)*

2. **Install dependencies:**
   On CPU-only systems (e.g. Intel Core i5 / integrated Intel UHD Graphics without NVIDIA CUDA):
   ```powershell
   python -m pip install --upgrade pip
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

3. **Create configuration files:**
   ```powershell
   Copy-Item .env.example .env
   Copy-Item cameras.example.json cameras.json
   ```
   Update `.env` before deployment:
   - Change `ADMIN_PASSWORD` and `AUTH_SECRET_KEY`.
   - Keep `CV_DEVICE=cpu` (or set `CV_DEVICE=auto` to use CUDA automatically when present).
   - Keep `DEMO_MODE=false` for production 24-hour verification intervals.

---

## Database Setup

Initialize the SQLite database (`./data/cityscan.db` by default, configured with `WAL` journal mode and foreign keys):

```powershell
.\.venv\Scripts\python.exe scripts\init_db.py
```

---

## AI Model Setup

CityScan AI integrates **Ultralytics YOLO** (`app/cv_engine/detector.py`) with configurable confidence (`CONFIDENCE_THRESHOLD=0.45`), temporal confirmation (`DETECTION_CONFIRMATION_FRAMES=2` within `20.0s`), and class mapping:

| Model Labels (Case-Insensitive) | Normalized Category | Default Severity |
|---|---|---|
| `street_litter`, `litter`, `trash`, `plastic_bottle`, `plastic_bag`, `waste` | `street_litter` | `medium` |
| `garbage`, `garbage_pile`, `garbage_accumulation`, `waste_dumping`, `dump`, `rubbish` | `garbage_accumulation` | `high` |
| `overflowing_dustbin`, `overflowing_bin`, `dustbin_overflow` | `overflowing_dustbin` | `medium` |
| `pothole`, `road_damage`, `road_crack`, `broken_road`, `asphalt_damage` | `road_damage` | `high` |
| `waterlogging`, `flooded_road` | `waterlogging` | `high` |
| `smoke`, `visible_smoke` | `visible_smoke` | `high` |
| `dust`, `dust_cloud`, `visible_dust`, `visible_dust_cloud` | `visible_dust_cloud` | `medium` |

1. CityScan AI ships with the trained custom YOLO model at `./models/cityscan_detector_v2.pt` (`25.36 MB`, classes: `garbage`, `pothole`).
2. To use different weights, place your `.pt` file under `./models/` and set `YOLO_MODEL_PATH` in `.env`.
3. Optionally customize `YOLO_CLASS_MAPPING_JSON` and `YOLO_CATEGORY_THRESHOLDS_JSON` in `.env`.
4. **Without a weights file**, the system continues streaming and monitoring safely with `detector_ready=false` and produces zero fake detections.

---

## Camera Connection Instructions

Cameras can be registered from the **Camera Management** dashboard tab, via `CAMERA_SOURCE` in `.env`, or in `cameras.json` (git-ignored):

```json
[
  {
    "id": "cam-01",
    "name": "Market Gate North",
    "source_type": "rtsp",
    "rtsp_url": "rtsp://admin:${CAM_01_PASSWORD}@192.168.1.50:554/stream1",
    "location": "Main Market Gate",
    "latitude": 28.6139,
    "longitude": 77.2090,
    "is_active": true
  }
]
```

- Put `CAM_01_PASSWORD=...` inside `.env` (never commit passwords to JSON or Git).
- `app/security.py` and `app/logging_config.py` mask RTSP passwords (`rtsp://admin:***@...`) in API responses, logs, and dashboard tables.
- Supported source types:
  - `rtsp`: IP/CCTV RTSP stream (TCP transport by default, auto-reconnecting on drop).
  - `webcam`: Local camera index (`"0"`, `"1"`, etc.).
  - `simulated`: Prerecorded local video file (loops automatically and clearly tagged `SIMULATED`).
- Supported modular ingestion backends (`ingestion_backend` per camera or `DEFAULT_INGESTION_BACKEND` in `.env`):
  - `opencv`: Built-in OpenCV `VideoCapture` (`CAP_FFMPEG` for RTSP) — default fallback when external tools are not installed.
  - `ffmpeg`: Subprocess pipe (`ffmpeg -rtsp_transport tcp ... -vf fps=...,scale=... -f rawvideo -pix_fmt bgr24 pipe:1`) performing FPS & resolution downscaling before Python memory.
  - `gstreamer`: `gst-launch-1.0` rawvideo pipe or OpenCV `CAP_GSTREAMER` pipeline with `drop=true max-buffers=1`.
  - `mediamtx`: Routes RTSP streams through a MediaMTX relay (`MEDIAMTX_RTSP_BASE=rtsp://127.0.0.1:8554`) and decodes via FFmpeg or OpenCV. Generate a starter paths snippet via `GET /api/ingestion/mediamtx-config`.
  - `auto`: Selects MediaMTX (if configured) → FFmpeg (if installed) → GStreamer (if installed) → OpenCV fallback.

---

## Running CityScan AI

### Option 1: Single-Command Full Application (Recommended)
Starts FastAPI, serves the Web Dashboard, and launches both `MonitoringWorker` and `VerificationScheduler`:

```powershell
.\.venv\Scripts\python.exe scripts\run_server.py
```

Open **http://127.0.0.1:8000** in your browser and sign in with `ADMIN_USERNAME` / `ADMIN_PASSWORD` from `.env`.
Interactive API docs are available at **http://127.0.0.1:8000/docs**.

### Option 2: Headless 24/7 Monitoring Worker (Dashboard Not Required)
```powershell
.\.venv\Scripts\python.exe scripts\run_monitor.py
```

### Option 3: Windows 24/7 Deployment (Task Scheduler)
Run an elevated PowerShell prompt to start CityScan AI automatically on system boot/restart:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\register_task_scheduler.ps1 -Mode server
```
(Use `-Mode monitor` for headless monitoring only, or `-Unregister` to remove the task.)

---

## Hackathon Demo Workflow

1. Generate a sample simulated street video (or upload your own `.mp4`/`.avi` street video in the dashboard):
   ```powershell
   .\.venv\Scripts\python.exe scripts\generate_demo_video.py
   ```
2. Launch the full application in demo verification mode (`DEMO_MODE=true`, 120s verification interval instead of 24h):
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_server.py --demo-mode
   ```
3. Log in at **http://127.0.0.1:8000**.
4. Under **Camera Management**, upload `./data/uploads/demo_street.avi` (or your real street test clip) to register a clearly labeled `SIMULATED` camera.
5. Watch **Live Monitoring** sample frames every 5 seconds. When a trained model at `YOLO_MODEL_PATH` detects a problem across consecutive frames:
   - An incident is created (`New` → `Reported`) with original + annotated evidence JPGs.
   - An authority notification is recorded (in clearly labeled `simulated` mode unless SMTP credentials are configured).
   - A persistent verification job is scheduled in SQLite (`120s` in demo mode; `24h` in production).
6. Under **24h Verification** or **Incidents & Gallery**, wait for the countdown or click **Verify Now** to capture fresh frames, compare evidence, update status (`Resolved` / `Reopened` / `In Progress`), and trigger follow-up alerts.

---

## REST API Summary

All `/api/*` endpoints except `/api/health` and `/api/auth/login` require `Authorization: Bearer <token>`.

- `GET /api/health` — Public runtime & detector status.
- `POST /api/auth/login`, `GET /api/auth/me` — Admin login and token check.
- `GET /api/overview`, `GET /api/system/health` — KPIs, CPU/RAM usage, hardware & worker health.
- `POST /api/monitoring/start`, `POST /api/monitoring/stop` — Start/stop background workers.
- `GET /api/cameras`, `POST /api/cameras`, `DELETE /api/cameras/{id}`, `POST /api/cameras/{id}/reconnect`, `GET /api/cameras/{id}/preview`, `POST /api/uploads/video` — Camera & demo-video management.
- `GET /api/ingestion/capabilities`, `GET /api/ingestion/mediamtx-config` — Host ingestion backend availability and MediaMTX YAML path generator.
- `GET /api/incidents`, `GET /api/incidents/{id}`, `PATCH /api/incidents/{id}/status`, `POST /api/incidents/{id}/confirm-resolution`, `POST /api/incidents/{id}/reject-resolution`, `POST /api/incidents/{id}/verify-now`, `GET /api/incidents/report/export` — Incident lifecycle, verification, and CSV/JSON export.
- `GET /api/evidence/file?path=...` — Path-traversal-safe evidence image retrieval.
- `GET /api/verifications` — Verification history and countdowns.
- `GET /api/notifications`, `POST /api/notifications/retry-failed`, `GET /api/notifications/config`, `PUT /api/notifications/config` — Alert logs and admin notification settings.

---

## Dashboard Views & Screenshots

Once running (`scripts/run_server.py`), sign in at `http://127.0.0.1:8000` to access 8 live operational views:
- **Overview:** Connected/disconnected cameras, active/resolved/reopened incidents, category & status distributions.
- **Live Monitoring:** Real-time camera thumbnails, active/simulated badges, ingestion backend (`opencv`/`ffmpeg`/`mediamtx`), and error diagnostics.
- **Incidents & Gallery:** Searchable/filterable evidence cards with CSV/JSON report export, status workflow, team assignment, and side-by-side 24h verification comparison modal.
- **Incident Map:** Coordinate-plotted map for geo-tagged cameras (`latitude`/`longitude`).
- **24h Verification:** Countdown timers, scheduled jobs, retry attempts, and verification outcome history.
- **Alerts & Config:** Email/simulated notification audit log and admin alert toggles.
- **Camera Management:** Register RTSP/webcam/simulated streams, upload demo videos, trigger reconnects.
- **System Health:** Host CPU/RAM, PostgreSQL/SQLite latency, Redis queue depth & DLQ, MinIO/local storage status, AI model health (`GET /api/detector/health`), scale profiles, and RBAC audit logs.

*(Add deployment screenshots under `docs/screenshots/` after capturing live evidence in your environment.)*

---

## Multi-Stream Benchmark Results

Measured on the local development laptop (**Windows 11, Intel Core i5 8th Gen 4C/8T, 15.86 GB RAM, CPU-only, CUDA unavailable**) using `scripts/benchmark_multistream.py`:
- **Simulated pipeline (`320x240` frames, `batch_size=8`, `inference_workers=2`, `max_workers=16`):** Scaled cleanly from `1` stream (`5.32 FPS`, `0` drops) to `100` simulated streams (`512.72 FPS`, `0` dropped frames, `~6.56 ms` reconnect recovery, `15.2%` host CPU).
- **CPU YOLO forward-pass probe (`yolo11n.yaml` untrained timing baseline on `320x240`):** `36.36 ms` average latency (`27.5 FPS` max per CPU inference worker).

![Multi-Stream Benchmark Chart](docs/images/benchmark_performance.png)

See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [docs/BENCHMARKING.md](docs/BENCHMARKING.md) for full tables and honest production hardware caveats.

---

## Docker Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) and `configs/prod.env.example`:

```bash
cp configs/prod.env.example .env
# Edit .env secrets (models/cityscan_detector_v2.pt is already included; set YOLO_MODEL_PATH to override)
docker compose up -d --build
```

---

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Test modules:
- `tests/test_phase1_camera.py` — RTSP credential masking, source inference, OpenCV streaming, auto-reconnect, failure isolation, simulated looping.
- `tests/test_phase2_monitoring.py` — Background worker sampling, incident persistence, duplicate suppression, multi-camera non-blocking behavior.
- `tests/test_phase3_detector.py` — Missing-weights safety, CPU fallback, YOLO class filtering, temporal confirmation, stamped evidence.
- `tests/test_phase4_verification.py` — Persistent 24h job scheduling, restart recovery of overdue jobs, `apparently_resolved` / `still_present` / `uncertain` / `camera_unavailable` / `unverified` outcomes, admin confirm/reject.
- `tests/test_phase5_notifications.py` — Simulated alerts, SMTP retry & honest failure recording, admin notification toggles, deduplication.
- `tests/test_phase6_api_and_e2e.py` — Auth, credential protection, path traversal defense, end-to-end API workflow.
- `tests/test_phase7_integration.py` — `ultralytics`/`torch` runtime check, road damage mapping, lifespan auto-start/shutdown, API error handling, DB & demo CLI scripts.
- `tests/test_scale_phase1.py` — Legacy SQLite migration, 100-camera registry & groups, `BoundedFrameQueue` overload eviction, `SharedInferenceService` batching & failure isolation.
- `tests/test_scale_phase2_ingestion.py` — FFmpeg, GStreamer, MediaMTX, OpenCV fallback, RTSP drop/reconnect, concurrent multi-stream AI integration, and ingestion API endpoints.
- `tests/test_scale_phase3_infra.py` — Alembic migrations, PostgreSQL pool config, Redis queue/DLQ/fallback, MinIO/S3 storage & local fallback, RBAC/PBKDF2/audit logs, scale profiles, and Docker/MediaMTX YAML validation.
- `tests/test_scale_phase4_final.py` — Detector `get_health()` telemetry, `/api/detector/health`, incident assignment (`assigned_to`), security headers, multi-stream benchmark execution, and environment profile validation.

---

## Known Limitations

1. **Simulated Cameras & Demo Mode:** Live physical CCTV cameras are not bundled or connected on Streamlit Community Cloud. Uploaded images, prerecorded videos, and uploaded before/after 24-hour verification checks are clearly labeled `SIMULATED`, `SIMULATED CCTV`, or `ADMIN UPLOADED — DEMO MODE`.
2. **Ephemeral Cloud Storage (Streamlit Community Cloud):** On free Streamlit Community Cloud hosting, the local SQLite database and saved evidence images reset when the container sleeps or redeploys. Export CSV reports regularly for permanent records.
3. **CPU-only inference speed & 100-camera production unvalidated:** On an Intel Core i5 8th Gen laptop without an NVIDIA GPU, YOLO runs on CPU (`CV_DEVICE=cpu`). Full 100-camera live RTSP decoding + AI inference requires dedicated multi-core/GPU server hardware and MediaMTX/PostgreSQL/Redis/MinIO validation.
4. **Email delivery requires SMTP credentials:** Without `SMTP_HOST` and `SMTP_FROM_EMAIL`, alerts run in clearly labeled `simulated` mode and are logged to SQLite without claiming external email delivery.

## Roadmap

- Expand and benchmark custom YOLO11/YOLOv8 weights beyond the included `models/cityscan_detector_v2.pt` (`garbage`, `pothole`) to cover additional urban cleanliness classes (such as `poor-sanitation`).
- Hardware benchmark with 25–100 live RTSP CCTV feeds through MediaMTX + NVIDIA TensorRT/CUDA GPU worker nodes.
- Geographic ward heatmaps and webhook / Slack / WhatsApp authority alert channels.

---

## Custom Model Integration (`models/cityscan_detector_v2.pt`)

CityScan AI integrates a reusable `CityScanDetector` (`app/detection/cityscan_detector.py`) loaded once per worker/runtime and reused across image uploads, prerecorded video processing, and simulated CCTV feeds:

- **Default Weights Path:** `./models/cityscan_detector_v2.pt` (configurable via `YOLO_MODEL_PATH`, 25.36 MB — included directly in Git, below GitHub's 100 MB limit so Git LFS is not required)
- **Device Selection:** `CV_DEVICE=auto` (uses CUDA GPU when available, automatic CPU fallback)
- **Verified Checkpoint Classes:** `{0: 'garbage', 1: 'pothole'}` (`yolo11n.pt`, 2 classes, 25.36 MB, `imgsz=640`, trained from `/content/CityScan_Training/data.yaml`; `epoch=1`, 2 epochs logged in checkpoint — mAP50 `0.58275`, mAP50-95 `0.2713`, precision `0.64491`, recall `0.54627`; `poor-sanitation` is **not** in this checkpoint)
- **Image Detection:** `POST /api/uploads/image` — JPG/JPEG/PNG/BMP/WEBP upload, returns original & annotated previews, total/pothole/garbage counts, confidence %, bounding boxes, and saved evidence path.
- **Video Processing:** `POST /api/uploads/video/process` — streaming frame-by-frame processing on MP4/AVI/MOV/MKV/WEBM, writes annotated video (`GET /api/uploads/processed/{filename}`), tracks FPS, latency (avg/P95), peak RSS memory, and creates deduplicated incidents from clean original episode frames without double inference.
- **Simulated CCTV Previews:** `MonitoringWorker` overlays bounding boxes, class names, confidence %, UTC timestamp, detection count, and `[SIMULATED CCTV]` stamp on `/api/cameras/{camera_id}/preview`.
- **Issue Lifecycle Statuses:** `New`, `Under review`, `Assigned`, `Reported`, `In Progress`, `Resolved`, `Reopened` (issues are never auto-marked `Resolved` without verification).
- **Dashboard Metrics:** `/api/overview` computes accurate SQL totals across `DetectionResult` rows, recent detections, active model metadata, class names, device, and processing FPS.

### Verified Run & Test Commands

```powershell
# Run full automated test suite
.\.venv\Scripts\python.exe -m pytest -q

# Start FastAPI backend + web command center (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe scripts\run_server.py --demo-mode

# Start Streamlit web app (http://localhost:8501 — also used on Streamlit Community Cloud)
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

### Measured CPU Performance (`models/cityscan_detector_v2.pt`, `imgsz=640`, CPU)

- **PyTorch / Ultralytics:** PyTorch `2.12.0+cpu` (CUDA unavailable), Ultralytics `8.4.239`
- **Model Load Time:** `0.3171–0.3565 s` (RSS: `245.5 MB` → `291.1 MB`)
- **Image Inference (warm, 640×480):** `62.18–73.33 ms` avg (`56.79–102.86 ms`; detected `1` pothole + `2` garbage on `SIM_IMAGE_TEST_1797665340.jpg`, `0` on blank image)
- **Video Processing (`data/test_videos/city_test_1.mp4`, 8 sampled frames, stride=5):** `15.06–15.53 FPS`, avg `57.59–58.20 ms`, P95 `58.39–59.14 ms`, peak RSS `388.2 MB`

---

## Screenshots / Project Demo

### Dashboard Overview
![Dashboard Overview](docs/screenshots/dashboard-overview.jpeg)
*Main CityScan AI Command Center showing live metrics, active camera status, and recent detections.*

### Pothole Detection
![Pothole Detection](docs/screenshots/pothole-detection.jpeg)
*Custom YOLO model detecting road potholes with bounding boxes and confidence scores.*

### Incident Map
![Incident Map](docs/screenshots/incident-map.jpeg)
*Interactive geographic incident map displaying reported urban cleanliness and road damage locations.*

### 24-Hour Verification
![24-Hour Verification](docs/screenshots/24hr-verification.jpeg)
*Persistent 24-hour before-and-after verification workflow confirming whether reported issues are resolved.*

### Alerts & Configuration
![Alerts and Configuration](docs/screenshots/alerts-configuration.jpeg)
*Authority alert settings, SMTP/simulated notification controls, and detection threshold configuration.*

### System Health
![System Health](docs/screenshots/system-health.jpeg)
*Real-time system health telemetry, detector status, and pipeline performance metrics.*

### Users & Admin
![Users and Admin](docs/screenshots/users-admin.jpeg)
*Role-based access control (RBAC) and user administration panel (`admin`, `operator`, `viewer`).*
