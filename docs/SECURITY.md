# CityScan AI — Security & Hardening (`docs/SECURITY.md`)

## Controls Implemented
1. **Authentication & Passwords:** `PBKDF2-HMAC-SHA256` (`200,000` iterations, random 16-byte salt) password hashing + HMAC-SHA256 signed bearer tokens (`AUTH_TOKEN_TTL_MINUTES`).
2. **Role-Based Access Control (RBAC):** `admin`, `operator`, and `viewer` roles enforced via FastAPI dependencies (`require_admin`, `require_operator`, `require_viewer`).
3. **Rate Limiting & Upload Caps:** Thread-safe `RateLimiter` (`RATE_LIMIT_REQUESTS_PER_MINUTE=300`, `LOGIN_RATE_LIMIT_PER_MINUTE=20`, HTTP `429`) and strict upload limit enforcement (`MAX_UPLOAD_MB=100`, HTTP `413`).
4. **RTSP Credential Protection:** `mask_rtsp_url()` and `redact_credentials()` redact passwords (including special characters like `@`) across logs, API payloads, and UI tables.
5. **Security Headers & Scoped CORS:** Configurable `CORS_ALLOWED_ORIGINS` (no wildcard in production) + `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: same-origin`.
6. **Path Traversal & SQLi Protection:** `validate_camera_id()`, normalized evidence path checks, and SQLAlchemy parameterized queries.
7. **Database Backups & Audit Trail:** Every login attempt, camera change, incident action, user edit, and notification update is logged to `audit_logs`. Backups supported via `scripts/backup_db.py`.

## Production Checklist Before Deployment
- Replace default `ADMIN_PASSWORD`, `AUTH_SECRET_KEY`, `POSTGRES_PASSWORD`, and `MINIO_ROOT_PASSWORD` in `.env`.
- Restrict `CORS_ALLOWED_ORIGINS` to your HTTPS dashboard domain.
- Terminate TLS/HTTPS at `nginx/cityscan.conf`.
- Never commit `.env`, `cameras.json`, `*.db*`, or private evidence/model binaries to Git.
