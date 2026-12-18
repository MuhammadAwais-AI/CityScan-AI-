# CityScan AI — System Architecture

## High-Level Architecture

```text
+--------------------+    +----------------------+    +-------------------------+
| RTSP / Webcam /    | -> | Ingestion Layer      | -> | MonitoringWorker        |
| Simulated Video    |    | (MediaMTX / FFmpeg / |    | (Per-Camera Capture     |
+--------------------+    |  GStreamer / OpenCV) |    |  ThreadPoolExecutor)    |
                          +----------------------+    +-------------------------+
                                                                    |
                                                                    v
+--------------------+    +----------------------+    +-------------------------+
| Evidence Storage   | <- | IncidentService &    | <- | SharedInferenceService  |
| (MinIO/S3 + Local  |    | VerificationService  |    | (BoundedFrameQueue +    |
|  Disk Fallback)    |    | (24h / Demo Jobs)    |    |  Batched YOLODetector)  |
+--------------------+    +----------------------+    +-------------------------+
        ^                            |                              |
        |                            v                              v
+--------------------+    +----------------------+    +-------------------------+
| FastAPI + Web UI   | <- | PostgreSQL / SQLite  | <- | RedisBroker             |
| (RBAC, Audit Logs, |    | (SQLAlchemy +        |    | (Bounded Queues, DLQ,   |
|  Infra Health)     |    |  Alembic Migrations) |    |  TTL Cache + Fallback)  |
+--------------------+    +----------------------+    +-------------------------+
```

## Core Subsystems

1. **Modular Video Ingestion (`app/cv_engine/ingestion.py`, `app/cv_engine/camera_stream.py`):**
   - Unified `BaseIngestionBackend` supporting `opencv`, `ffmpeg`, `gstreamer`, `mediamtx`, and `auto` selection with OpenCV fallback.
   - Automatic reconnection, RTSP credential redaction (`app/security.py`), non-blocking `stderr` pipe draining, and dropped-frame tracking.
2. **Shared Batched AI Inference (`app/cv_engine/detector.py`, `app/cv_engine/inference_service.py`):**
   - `BoundedFrameQueue` drops oldest frames under backpressure instead of growing memory unboundedly.
   - `SharedInferenceService` loads one `YOLODetector` per inference worker thread, batches frames (`detect_raw_batch()`), applies `TemporalConfirmationFilter`, and isolates batch failures.
3. **Production Data Layer (`app/database/session.py`, `app/database/models.py`, `app/database/repositories.py`, `alembic/`):**
   - Supports PostgreSQL with connection pooling (`pool_pre_ping`, `pool_size`, `max_overflow`) and SQLite WAL mode as a zero-config local fallback.
   - Persists `Role`, `User`, `Camera`, `CameraHealthLog`, `Incident`, `DetectionResult`, `EvidenceRecord`, `Verification`, `ScheduledJob`, `Notification`, `NotificationConfig`, and `AuditLog`.
4. **Distributed Queue & Cache (`app/services/redis_service.py`):**
   - `RedisBroker` enforces bounded queues (`LTRIM`), rejects raw video frame payloads (>64 KB or `frame` keys), tracks retries and `dead_letter` tasks, caches dashboard/camera status with TTL, and falls back locally if Redis is unavailable.
5. **Evidence Object Storage (`app/services/storage_service.py`):**
   - `EvidenceStorageService` stores snapshots and verification frames in MinIO/S3 (`boto3`) with local disk fallback, configurable retention (`EVIDENCE_RETENTION_DAYS`), and path-traversal-safe retrieval.
6. **24-Hour Verification & Notifications (`app/services/verification_service.py`, `app/services/notification_service.py`):**
   - Persistent `ScheduledJob` rows survive restarts and recover overdue checks. Never marks an incident `Resolved` when a camera is offline or visibility/model checks fail.
   - SMTP delivery with retries and clearly labeled `simulated` fallback mode when credentials are absent.
