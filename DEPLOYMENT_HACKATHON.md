# CityScan AI — Hackathon Deployment Guide

This guide covers deploying **CityScan AI** (`models/cityscan_detector_v2.pt`, verified classes `{0: 'garbage', 1: 'pothole'}`, `25.36 MB`, CPU-only, 88/88 tests passing) on free cloud hosting without committing secrets or retraining weights.

> **Honesty Note:** `models/cityscan_detector_v2.pt` supports **2 trained classes only** (`garbage` and `pothole`). `poor-sanitation` is not trained in these weights and is never fabricated.

---

## Pre-Deployment Audit Summary

| Check | Status | Notes |
|---|---|---|
| Model weights | Verified | `models/cityscan_detector_v2.pt` (`25.36 MB`, SHA-256 `43A4A758B64D082B998EC7962C8262FB520CAA35EE12A4139B2039F3B8B77272`) |
| Model in Docker build | Fixed | Updated `.dockerignore` (`!models/cityscan_detector_v2.pt`) and `COPY` in `Dockerfile` & `Dockerfile.hf` |
| OpenCV headless on Linux | Fixed | Uninstalls `opencv-python` if pulled by `ultralytics`, forces `opencv-python-headless`, includes `libglib2.0-0`, `libgl1`, `ffmpeg` |
| CPU-only & memory caps | Configured | `CV_DEVICE=cpu`, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=2`, `INFERENCE_WORKERS=1`, `INFERENCE_BATCH_SIZE=2`, `FRAME_QUEUE_MAX_SIZE=32` |
| Measured CPU footprint | Verified | Load `0.32–0.36 s` (`245 → 291 MB` RSS), image `62–73 ms`, video `15 FPS` (`388 MB` peak RSS) |
| Secrets safety | Clean | No `.env`, `.db`, `cameras.json`, or keys tracked in Git |
| FastAPI + Streamlit | Preserved | Unified launcher [scripts/start_deployment.py](scripts/start_deployment.py) supports `APP_MODE=streamlit`, `fastapi`, or `both` |
| Optional HTTPS model fetch | Added | [scripts/ensure_model.py](scripts/ensure_model.py) verifies SHA-256 in-place and only downloads if missing & `MODEL_DOWNLOAD_URL` (`https://`) is set |
| Automated tests | 88/88 | All existing features verified |

---

## Option 1 (Recommended): Hugging Face Spaces (Docker SDK — Free 2 vCPU / 16 GB RAM)

Hugging Face Spaces gives **16 GB RAM** for free — plenty of headroom for PyTorch CPU + YOLO11n (`~388 MB` RSS per process), supports **both Streamlit and FastAPI**, and runs cleanly from [Dockerfile.hf](Dockerfile.hf).

### Exact Steps

1. Create a new Space on https://huggingface.co/new-space:
   - **Owner / Name:** e.g. `MuhammadAwais-AI/cityscan-ai`
   - **SDK:** **Docker** → **Blank**
   - **Hardware:** **CPU basic (2 vCPU · 16 GB RAM · Free)**
   - **Visibility:** Public or Private
2. Clone the new Space repository locally (separate folder from your GitHub clone) and copy the project files into it (excluding `.git`, `.venv`, `data/*.db`, `data/evidence/*`, `data/uploads/*`, `.env`, `cameras.json`):
   - Replace the Space's `Dockerfile` with **`Dockerfile.hf`** from this repo.
   - Add YAML frontmatter at the top of the Space's `README.md`:
     ```yaml
     ---
     title: CityScan AI
     emoji: 🏙️
     colorFrom: blue
     colorTo: indigo
     sdk: docker
     app_port: 7860
     pinned: false
     ---
     ```
3. In the Space's **Settings → Variables and secrets**, configure (never commit these to Git!):
   - **Secrets:**
     - `ADMIN_USERNAME` = `admin` (or your chosen username)
     - `ADMIN_PASSWORD` = `<strong password>`
     - `AUTH_SECRET_KEY` = `<random 64-char hex string>`  
       Generate locally with:
       ```powershell
       python -c "import secrets; print(secrets.token_hex(32))"
       ```
     - *(Optional)* `HF_TOKEN` + `MODEL_DOWNLOAD_URL` + `MODEL_SHA256=43A4A758B64D082B998EC7962C8262FB520CAA35EE12A4139B2039F3B8B77272` if you host the weights separately instead of copying `models/cityscan_detector_v2.pt` into the Space.
   - **Variables** (see [configs/hf_space.env.example](configs/hf_space.env.example)):
     - `APP_MODE` = `streamlit` *(recommended — Streamlit UI on port `7860`, lowest RAM)*
       - Or set `APP_MODE` = `fastapi` + `ALLOW_IFRAME_EMBEDDING` = `true` to serve the **FastAPI REST API + HTML Command Center + `/docs`** directly on port `7860`.
       - Or set `APP_MODE` = `both` to run FastAPI internally on `127.0.0.1:8000` alongside Streamlit on port `7860`.
     - `CV_DEVICE` = `cpu`
     - `DEMO_MODE` = `true`
     - `AUTO_START_MONITORING` = `false`
4. Push the Space repo (enable Git LFS for `*.pt` on Hugging Face Spaces if prompted — HF enforces LFS for large binary uploads):
   ```powershell
   git lfs install
   git lfs track "*.pt"
   git add .gitattributes Dockerfile README.md .dockerignore requirements.txt app frontend scripts models streamlit_app.py .streamlit alembic alembic.ini .env.example cameras.example.json
   git commit -m "Deploy CityScan AI v2 to Hugging Face Spaces"
   git push
   ```
5. Wait for the **Building → Running** status on Hugging Face. Check the **Logs** tab for:
   - `[ensure_model] Using existing model: /app/models/cityscan_detector_v2.pt (25.36 MB, sha256=43A4A758B64D...)`
   - No `SECURITY WARNING` lines (confirms your Secrets are loaded).
   - Ready UI at `https://<your-username>-cityscan-ai.hf.space`.

---

## Option 2: Streamlit Community Cloud (Fastest UI-Only Free Deploy)

1. Push this GitHub repo (`MuhammadAwais-AI/CityScan-AI-`, already updated to `models/cityscan_detector_v2.pt`).
2. Visit https://share.streamlit.io → **New app**:
   - **Repository:** `MuhammadAwais-AI/CityScan-AI-`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
3. Under **Advanced settings → Secrets** (TOML format — never commit!):
   ```toml
   ADMIN_USERNAME = "admin"
   ADMIN_PASSWORD = "REPLACE_WITH_STRONG_PASSWORD"
   AUTH_SECRET_KEY = "REPLACE_WITH_64_CHAR_RANDOM_HEX_SECRET"
   CV_DEVICE = "cpu"
   DEMO_MODE = "true"
   ```
4. Click **Deploy**. `requirements.txt` and `packages.txt` (`libglib2.0-0`, `libgl1`, `ffmpeg`) are installed automatically.
   - *Memory caveat:* Streamlit Community Cloud free tier has ~1 GB RAM. Single-process CPU YOLO11n (`~388 MB` peak RSS on 640×480 video) fits comfortably; keep video uploads short and stride ≥ 5 for hackathon demos.

---

## Option 3: Render / Railway / Local Docker (FastAPI API + Web Command Center)

Build and run directly using [Dockerfile](Dockerfile) (keeps `docker-compose.yml` compatibility on port `8000`):

```powershell
# Build image locally (verifies models/cityscan_detector_v2.pt is bundled inside)
docker build -t cityscan-ai:v2 .

# Run FastAPI mode on port 8000 (supply real secrets via env, never bake them into the image)
docker run --rm -p 8000:8000 `
  -e APP_MODE=fastapi `
  -e PORT=8000 `
  -e ADMIN_USERNAME=admin `
  -e ADMIN_PASSWORD="<strong-password>" `
  -e AUTH_SECRET_KEY="<64-char-hex-secret>" `
  cityscan-ai:v2

# Or run Streamlit mode on port 7860 using the HF Dockerfile
docker build -f Dockerfile.hf -t cityscan-ai:hf .
docker run --rm -p 7860:7860 `
  -e APP_MODE=streamlit `
  -e ADMIN_PASSWORD="<strong-password>" `
  -e AUTH_SECRET_KEY="<64-char-hex-secret>" `
  cityscan-ai:hf
```

---

## Known Free-Tier Limitations (Be Honest in Your Pitch)
- **Ephemeral filesystem:** SQLite (`data/cityscan.db`) and saved evidence JPGs reset when free containers sleep or restart. Export CSV/PDF/XLSX reports during demos, or attach managed PostgreSQL + S3/MinIO later.
- **No physical CCTV attached:** Uploaded images, prerecorded clips, and before/after verification checks are labeled `SIMULATED` / `ADMIN UPLOADED — DEMO MODE`.
- **Two verified detection classes:** `garbage` (ID `0`) and `pothole` (ID `1`). `poor-sanitation` is not supported until a 3-class dataset is trained.
