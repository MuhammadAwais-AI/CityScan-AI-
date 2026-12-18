# CityScan AI — REST API Documentation

Interactive OpenAPI/Swagger documentation is available at `http://127.0.0.1:8000/docs` when the server is running.

## Authentication & RBAC

- `POST /api/auth/login` — Body: `{"username": "...", "password": "..."}` → returns HMAC-SHA256 bearer token (`role`: `admin` | `operator` | `viewer`).
- `GET /api/auth/me` — Returns current user & role (`viewer+`).
- `GET /api/users`, `POST /api/users` — Manage RBAC users (`admin` only).
- `GET /api/audit-logs?limit=100` — Security & administrative audit trail (`admin` only).

All endpoints below require `Authorization: Bearer <token>` except `GET /` and `GET /api/health`.

## Health, Infrastructure & Scaling

- `GET /api/health` — Public runtime status (`monitoring_running`, `scheduler_running`, `detector_ready`, `demo_mode`, `scale_profile`).
- `GET /api/overview` — Camera counts, incident KPIs, category/status breakdowns, verification jobs, and worker stats (`viewer+`).
- `GET /api/system/health` — CPU/RAM utilization, worker/inference latency, detector readiness, database, Redis, storage, ingestion capabilities, and scale profiles (`viewer+`).
- `GET /api/detector/health` — Detailed YOLO model readiness, `load_error`, device, thresholds, supported categories, and `SharedInferenceService` stats (`viewer+`).
- `GET /api/infrastructure/status` — Database, Redis, MinIO/S3 storage, and video ingestion status (`viewer+`).
- `GET /api/scale/profiles` — Lists `4cam`, `10cam`, `25cam`, `50cam`, and `100cam` deployment profiles (`viewer+`).
- `POST /api/monitoring/start`, `POST /api/monitoring/stop` — Control background monitoring & scheduler (`operator+`).

## Cameras, Ingestion & Demo Uploads

- `GET /api/cameras?group=...&active_only=true|false` — List registered cameras with masked RTSP URLs (`viewer+`).
- `POST /api/cameras` — Register/update RTSP, webcam, or simulated camera (`operator+`).
- `DELETE /api/cameras/{camera_id}` — Remove camera (`operator+`).
- `POST /api/cameras/{camera_id}/reconnect` — Trigger stream reconnect (`operator+`).
- `GET /api/cameras/{camera_id}/preview` — Latest JPEG preview frame (`viewer+`).
- `GET /api/cameras/{camera_id}/health-history` — Historical camera connection logs (`viewer+`).
- `GET /api/ingestion/capabilities` — Reports `opencv`, `ffmpeg`, `gstreamer`, `mediamtx_configured` (`viewer+`).
- `GET /api/ingestion/mediamtx-config` — Generates a credential-free MediaMTX YAML path snippet (`admin` only).
- `POST /api/uploads/video` — Multipart video upload + simulated camera registration (`operator+`).

## Incidents, Evidence, 24h Verification & Alerts

- `GET /api/incidents` — Filter by `camera_id`, `status`, `category`, `start_date`, `end_date` (`viewer+`).
- `GET /api/incidents/{incident_id}` — Incident detail including verifications, scheduled jobs, notifications, detections, and evidence records (`viewer+`).
- `PATCH /api/incidents/{incident_id}/status` — Transition incident status (`New`, `Reported`, `In Progress`, `Resolved`, `Reopened`) (`operator+`).
- `PATCH /api/incidents/{incident_id}/assign` — Assign an incident to a team/operator (`assigned_to`) and automatically transition `New`/`Reported` → `In Progress` (`operator+`).
- `POST /api/incidents/{incident_id}/confirm-resolution` — Confirm resolved & cancel pending jobs (`operator+`).
- `POST /api/incidents/{incident_id}/reject-resolution` — Reopen & reschedule verification (`operator+`).
- `POST /api/incidents/{incident_id}/verify-now` — Immediately execute verification check (`operator+`).
- `GET /api/incidents/report/export?format=csv|json` — Export filtered incident report (`viewer+`).
- `GET /api/evidence/file?path=...` — Retrieve stored evidence image from local disk or MinIO/S3 safely (`viewer+`).
- `GET /api/verifications` — Verification history and pending job countdowns (`viewer+`).
- `GET /api/notifications` — Alert history (`viewer+`).
- `POST /api/notifications/retry-failed` — Retry failed SMTP deliveries (`admin` only).
- `GET /api/notifications/config`, `PUT /api/notifications/config` — View (`admin`+) or update (`admin` only) alert settings.
