# CityScan AI — Environment Setup

## 1. Local Python Virtual Environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 2. Configuration Files

```powershell
Copy-Item .env.example .env
Copy-Item cameras.example.json cameras.json
```

## 3. Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./data/cityscan.db` | PostgreSQL (`postgresql+psycopg2://...`) or SQLite fallback |
| `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` | `10` / `20` | SQLAlchemy pool sizing for PostgreSQL |
| `REDIS_ENABLED` / `REDIS_URL` | `true` / `""` | Redis broker/cache URL (`redis://localhost:6379/0`); falls back locally when empty |
| `REDIS_QUEUE_MAX_LENGTH` | `1000` | Maximum items per Redis/local queue |
| `STORAGE_BACKEND` | `auto` | `auto`, `local`, or `s3` (MinIO/S3-compatible) |
| `S3_ENDPOINT_URL`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_BUCKET` | `""` / `cityscan-evidence` | MinIO/S3 object storage credentials |
| `EVIDENCE_RETENTION_DAYS` | `90` | Retention horizon recorded in `evidence_records` |
| `DEFAULT_INGESTION_BACKEND` | `opencv` | `auto`, `opencv`, `ffmpeg`, `gstreamer`, or `mediamtx` |
| `MEDIAMTX_RTSP_BASE` | `""` | Optional MediaMTX relay URL (`rtsp://127.0.0.1:8554`) |
| `YOLO_MODEL_PATH` | `./models/garbage_detector.pt` | Path to trained YOLO `.pt` weights |
| `CV_DEVICE` | `cpu` | `cpu`, `auto` (uses CUDA if available), or `cuda:0` |
| `SCALE_PROFILE` | `custom` | `custom`, `4cam`, `10cam`, `25cam`, `50cam`, `100cam` |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` / `AUTH_SECRET_KEY` | dev defaults | Change before any production deployment |
| `DEMO_MODE` / `DEMO_VERIFICATION_INTERVAL_SECONDS` | `false` / `120.0` | Fast verification interval for hackathon demos only |
| `NOTIFICATION_MODE` / `SMTP_HOST` / `AUTHORITY_EMAILS` | `auto` / `""` | SMTP email alerting (`simulated` mode when SMTP is unconfigured) |
