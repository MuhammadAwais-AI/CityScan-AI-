# CityScan AI — Deployment & Cloud Cost Planning (`docs/DEPLOYMENT.md`)

## 1. Environment Profiles (`configs/`)
- **Local Development (Windows / Linux CPU):** `Copy-Item configs\dev.env.example .env`
- **Hackathon Demo Mode (120s verification):** `Copy-Item configs\demo.env.example .env`
- **Production Stack (Docker + PostgreSQL + Redis + MinIO + MediaMTX):** `Copy-Item configs\prod.env.example .env`

## 2. Docker Compose Deployment (Linux VPS / Dedicated Server)
Services in `docker-compose.yml`:
- `postgres` (PostgreSQL 16 + `pg_isready` healthcheck + persistent volume)
- `redis` (Redis 7 + AOF persistence + 256MB cap)
- `minio` (S3-compatible evidence object storage)
- `mediamtx` (RTSP stream proxy using `mediamtx.yml`)
- `api` (FastAPI + Alembic migrations on startup)
- `monitoring_worker` (`scripts/run_monitor.py`)
- `task_worker` (`scripts/run_task_worker.py`)
- `ai_worker` (`scripts/run_ai_worker.py`)
- `reverse_proxy` (optional `nginx/cityscan.conf` via `--profile proxy`)

```bash
cp configs/prod.env.example .env
# Edit secrets in .env and add ./models/garbage_detector.pt
docker compose up -d --build
# Include Nginx reverse proxy:
docker compose --profile proxy up -d --build
```

## 3. Database Backups
```bash
python scripts/backup_db.py --output-dir ./data/backups
```

## 4. Infrastructure & Cost Estimates (Honest Planning Guide)
> **Important:** Free-tier hosting cannot sustain 25–100 continuous CCTV RTSP streams due to ingress bandwidth, CPU decode load, and GPU inference requirements.

| Deployment Tier | Target Streams | Recommended Infrastructure | Estimated Monthly Cost (USD) |
|---|---:|---|---:|
| **Local / Demo** | 1–4 simulated/local | Existing Windows laptop (i5, 16 GB RAM, SQLite) | \$0 |
| **Small Ward Pilot** | 4–10 RTSP cameras | 1x 4 vCPU / 8 GB RAM Linux VPS (e.g. Hetzner CPX31) + PostgreSQL/Redis | ~\$15–\$30/mo |
| **District Rollout** | 25–50 RTSP cameras | 1x 8–16 vCPU + 1x NVIDIA T4/L4 GPU node (or Hetzner/AWS g4dn.xlarge) + MinIO | ~\$120–\$280/mo |
| **City Scale (Validated Target)** | 100 RTSP cameras (@ 5–10s sampling) | MediaMTX relay (8+ vCPU), Managed PostgreSQL + Redis, 2x L4/T4 GPU inference workers, Object Storage | ~\$400–\$700/mo |
