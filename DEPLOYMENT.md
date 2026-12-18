# CityScan AI — Deployment Guide

## Configuration Profiles (`configs/`)

Ready-to-use templates are provided for all three environments:
- **Local Development:** `Copy-Item configs\dev.env.example .env` (SQLite, local evidence disk, Redis disabled, `DEMO_MODE=false`)
- **Hackathon Demo:** `Copy-Item configs\demo.env.example .env` (SQLite, `DEMO_MODE=true`, 120s verification interval, `4cam` profile)
- **Production Deployment:** `Copy-Item configs\prod.env.example .env` (PostgreSQL, Redis, MinIO, MediaMTX, `AUTO_START_MONITORING=false`, explicit `CORS_ALLOWED_ORIGINS`)

## Option A: Local CPU Development / Demo (SQLite + Local Storage)

1. Initialize configuration and database:
   ```powershell
   Copy-Item .env.example .env
   .\.venv\Scripts\python.exe scripts\init_db.py
   ```
2. Run database migrations (optional if `init_db.py` was used, required for PostgreSQL upgrades):
   ```powershell
   .\.venv\Scripts\alembic.exe upgrade head
   ```
3. Start the full application (FastAPI + Web UI + Monitoring + 24h Verification):
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_server.py
   ```
4. Or start in hackathon demo mode (`DEMO_MODE=true`, 120s verification interval):
   ```powershell
   .\.venv\Scripts\python.exe scripts\generate_demo_video.py
   .\.venv\Scripts\python.exe scripts\run_server.py --demo-mode
   ```

## Option B: Full Production Stack with Docker Compose

Services defined in `docker-compose.yml`:
1. `postgres` (PostgreSQL 16 with persistent `cityscan_pgdata` volume & `pg_isready` healthcheck)
2. `redis` (Redis 7 with AOF persistence, 256MB cap, `noeviction`)
3. `minio` (S3-compatible object storage on ports `9000` / `9001` with `cityscan_minio` volume)
4. `mediamtx` (RTSP proxy on port `8554` using `mediamtx.yml`)
5. `api` (FastAPI + Dashboard running `alembic upgrade head` on startup)
6. `monitoring_worker` (Continuous multi-camera capture + shared AI inference + 24h verification)
7. `task_worker` (`scripts/run_task_worker.py` consuming Redis notification events & failed-alert retries)

Before starting Docker Compose:
1. Edit `.env` and set strong values for `POSTGRES_PASSWORD`, `MINIO_ROOT_PASSWORD`, `ADMIN_PASSWORD`, and `AUTH_SECRET_KEY`.
2. Place your trained YOLO weights at `./models/garbage_detector.pt`.
3. Launch the stack:
   ```bash
   docker compose up -d --build
   ```

## Option C: Windows 24/7 Boot Startup (Task Scheduler)

Run in an elevated PowerShell prompt:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\register_task_scheduler.ps1 -Mode server
```
For headless worker-only mode without the web server:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\register_task_scheduler.ps1 -Mode monitor
```

## Connecting Real CCTV Cameras

1. Put camera passwords in `.env` (for example `CAM_01_PASSWORD=...`).
2. Add camera entries in `cameras.json` (or via the **Camera Management** dashboard tab):
   ```json
   [
     {
       "id": "cam-01",
       "name": "Market Gate North",
       "source_type": "rtsp",
       "rtsp_url": "rtsp://admin:${CAM_01_PASSWORD}@192.168.1.50:554/stream1",
       "location": "Main Market Gate",
       "camera_group": "market-ward",
       "sampling_interval_seconds": 5.0,
       "ingestion_backend": "auto",
       "is_active": true
     }
   ]
   ```
3. Never commit `.env` or `cameras.json` (both are in `.gitignore`). Passwords are automatically masked (`***`) in logs, API responses, and UI tables.
