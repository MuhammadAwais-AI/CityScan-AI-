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

## 3. Database Migrations, Backups & Recovery
1. Apply schema upgrades cleanly before running API/workers on PostgreSQL or updated SQLite files:
   ```bash
   alembic upgrade head
   ```
2. Create an online consistent backup:
   ```bash
   python scripts/backup_db.py --output-dir ./data/backups
   ```
   - **SQLite recovery:** Stop services, copy the `.db` backup over `./data/cityscan.db`, restart services.
   - **PostgreSQL recovery:** Restore via `psql "$DATABASE_URL" < ./data/backups/cityscan_pg_<timestamp>.sql` (note `psql` / `pg_dump` are standard PostgreSQL client utilities).

## 4. Scaling to 100 Cameras — Resource Sizing & Cost Estimates (Honest Planning Guide)
> **Important:** Free-tier hosting cannot sustain 25–100 continuous CCTV RTSP streams due to ingress bandwidth, CPU decode load, and GPU inference requirements.

### Hardware & Capacity Dimensions (100 Cameras @ 5–10s Sampling)
- **Network Bandwidth:** 100 RTSP sub-streams (`640x480` H.264 @ ~0.8–1.5 Mbps) require **80–150 Mbps** sustained ingress (2–4 Mbps 1080p main streams require **200–400 Mbps**). Deploy **MediaMTX** locally on the site/VPC to avoid opening multiple RTSP sessions per camera.
- **CPU & RAM (Decode + API + DB):** At least **16–24 vCPU** and **32 GB RAM** across `mediamtx`, `monitoring_worker`, `api`, `postgres`, and `redis`.
- **GPU & VRAM (AI Inference):** **1–2x NVIDIA T4 (16 GB VRAM) or L4 (24 GB VRAM)** GPU inference nodes running batched YOLO (`INFERENCE_BATCH_SIZE=16`) keep frame latency < 30 ms per batch. (Batch size 16 YOLO11s @ `640x640` fits within ~4–6 GB VRAM.)
- **Storage:** Event-only snapshot retention (`~150 KB/incident * 2–4 images`): **50–100 GB NVMe/MinIO** covers months of incidents; never archive continuous raw 100-camera video inside Redis or API memory.

| Deployment Tier | Target Streams | Recommended Infrastructure | Estimated Monthly Cost (USD) |
|---|---:|---|---:|
| **Local / Demo** | 1–4 simulated/local | Existing Windows laptop (i5, 16 GB RAM, SQLite) | \$0 |
| **Small Ward Pilot** | 4–10 RTSP cameras | 1x 4 vCPU / 8 GB RAM Linux VPS (e.g. Hetzner CPX31) + PostgreSQL/Redis | ~\$15–\$30/mo |
| **District Rollout** | 25–50 RTSP cameras | 1x 8–16 vCPU + 1x NVIDIA T4/L4 GPU node (or AWS g4dn.xlarge) + MinIO | ~\$120–\$280/mo |
| **City Scale (Target)** | 100 RTSP cameras (@ 5–10s sampling) | MediaMTX relay (16 vCPU/32 GB RAM), Managed PostgreSQL + Redis, 2x L4/T4 GPU inference workers, Object Storage | ~\$400–\$700/mo |
