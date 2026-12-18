# CityScan AI — System Architecture (`docs/ARCHITECTURE.md`)

CityScan AI separates video ingestion, frame sampling, batched AI inference, incident tracking, 24-hour verification, notifications, storage, and dashboard presentation into decoupled services.

## Component Map

1. **Camera Ingestion Service (`app/cv_engine/ingestion.py`, `app/cv_engine/camera_stream.py`):**
   - Modular `BaseIngestionBackend` supporting `mediamtx`, `ffmpeg`, `gstreamer`, and `opencv` fallback.
   - Credential masking (`app/security.py`), disconnect detection, and automatic reconnect backoff.
2. **Video Decoding & Frame Sampling (`app/services/monitoring_worker.py`, `app/services/camera_manager.py`):**
   - Per-camera sampling intervals (`5.0s` default) and bounded resolution (`640x480` or `640x360`) keep CPU/RAM predictable without loading raw 30 FPS streams into memory.
   - Failure isolation ensures one offline camera never blocks healthy streams.
3. **AI Inference Workers (`app/cv_engine/detector.py`, `app/cv_engine/inference_service.py`, `scripts/run_ai_worker.py`):**
   - `BoundedFrameQueue` applies `drop_oldest` backpressure.
   - `SharedInferenceService` loads one model per worker thread, executes `detect_raw_batch()`, applies `apply_class_nms()` + `TemporalConfirmationFilter`, and isolates worker errors.
4. **Incident & 24h Verification Services (`app/services/incident_service.py`, `app/services/verification_service.py`):**
   - Cooldown-based deduplication, team assignment (`assigned_to`), persistent `ScheduledJob` recovery after restarts, and strict safety rules (never resolving incidents on offline cameras or dark/uncertain frames).
5. **Persistence, Queueing & Object Storage (`app/database/`, `app/services/redis_service.py`, `app/services/storage_service.py`):**
   - PostgreSQL 16 with connection pooling + Alembic migrations (`alembic/`), with zero-config SQLite WAL fallback.
   - Redis bounded queues/cache with local fallback; MinIO/S3 snapshot storage with local disk fallback.
6. **API, Auth & Dashboard (`app/main.py`, `frontend/`):**
   - FastAPI + RBAC (`admin`, `operator`, `viewer`), rate limiting, security headers, Nginx reverse proxy support, and responsive command center.
