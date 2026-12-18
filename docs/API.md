# CityScan AI — REST API Reference (`docs/API.md`)

Interactive Swagger/OpenAPI docs: `http://127.0.0.1:8000/docs`

## Auth, Rate Limits & RBAC
- `POST /api/auth/login` — Sliding-window rate-limited (`LOGIN_RATE_LIMIT_PER_MINUTE=20`). Returns HMAC-SHA256 bearer token (`admin`, `operator`, or `viewer`).
- `GET /api/auth/me` — Active session user and role (`viewer+`).
- `GET /api/users`, `POST /api/users` — List or upsert PBKDF2-SHA256 users (`admin` only).
- `GET /api/audit-logs?limit=100` — Security & administrative audit logs (`admin` only).

## Monitoring, AI Health & Configuration
- `GET /api/health` — Public health status.
- `GET /api/overview` — Real-time camera KPIs, incident counts, AI worker count, processing FPS, verification job counts (`viewer+`).
- `GET /api/detector/health` — Model readiness, `model_profile` (`cleanliness_custom` / `coco_general` / `unconfigured`), `is_cleanliness_specialized`, datasets, thresholds, `imgsz`, latency (`viewer+`).
- `GET /api/models/status` — Scans `models/` for `.pt`, `.onnx`, `.engine` files and returns compatibility, detected classes, `loaded` / `unavailable` / `incompatible` / `coco_general` status, and CPU/GPU capability (`viewer+`).
- `GET /api/system/health` — CPU/RAM, database, Redis, storage, ingestion capabilities, and scale profiles (`viewer+`).
- `GET /api/config/runtime` — Sanitized non-secret runtime settings (`viewer+`).
- `POST /api/monitoring/start`, `POST /api/monitoring/stop` — Start/stop monitoring worker and 24h scheduler (`operator+`).

## Cameras & Video Uploads
- `GET /api/cameras`, `POST /api/cameras`, `DELETE /api/cameras/{camera_id}`, `POST /api/cameras/{camera_id}/reconnect`
- `GET /api/cameras/{camera_id}/preview`, `GET /api/cameras/{camera_id}/health-history`
- `GET /api/ingestion/capabilities`, `GET /api/ingestion/mediamtx-config`
- `POST /api/uploads/image` — Camera-free single-image detection & annotated preview endpoint (`file`, `camera_id`, `location`, `create_incident`; returns `SIMULATED` badge, inference ms, bounding boxes, and `annotated_image_data_url`; never fabricates detections) (`operator+`).
- `POST /api/uploads/video` — Extension-validated & size-limited (`MAX_UPLOAD_MB=100`, returns `413` if exceeded) demo upload extracting `video_info` (`frame_count`, `fps`, `width`, `height`) and registering simulated camera (`operator+`).

## Incidents, 24h Verification, Notifications & Digest Reports
- `GET /api/incidents`, `GET /api/incidents/{incident_id}`
- `PATCH /api/incidents/{incident_id}/status` — `New`, `Reported`, `In Progress`, `Resolved`, `Reopened` (`operator+`).
- `PATCH /api/incidents/{incident_id}/assign` — Assign team/officer and dispatch assignment alert (`operator+`).
- `POST /api/incidents/{incident_id}/confirm-resolution`, `POST /api/incidents/{incident_id}/reject-resolution`, `POST /api/incidents/{incident_id}/verify-now` (`operator+`).
- `GET /api/incidents/report/export?format=csv|json` (`viewer+`).
- `GET /api/evidence/file?path=...` (`viewer+`).
- `GET /api/verifications` (`viewer+`).
- `GET /api/notifications`, `GET /api/notifications/in-app`, `POST /api/notifications/retry-failed`, `GET /api/notifications/config`, `PUT /api/notifications/config`
- `GET /api/reports/digest?period=daily|weekly` — Structured 24-hour / 7-day cleanliness & verification summary (`viewer+`).
