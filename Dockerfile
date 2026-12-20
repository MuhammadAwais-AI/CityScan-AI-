# CPU-friendly production Dockerfile for CityScan AI (optional GPU via host NVIDIA runtime)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CV_DEVICE=cpu \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 \
    ULTRALYTICS_AUTOINSTALL=false \
    YOLO_VERBOSE=false \
    YOLO_MODEL_PATH=/app/models/cityscan_detector_v2.pt \
    YOLO_CONFIG_DIR=/tmp/cityscan/ultralytics \
    MPLCONFIGDIR=/tmp/cityscan/matplotlib \
    APP_MODE=fastapi \
    PORT=8000

WORKDIR /app

# Install FFmpeg and minimal runtime libraries for OpenCV headless decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt && \
    pip uninstall -y opencv-python || true && \
    pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless

COPY app ./app
COPY frontend ./frontend
COPY scripts ./scripts
COPY models/cityscan_detector_v2.pt ./models/cityscan_detector_v2.pt
COPY models/.gitkeep ./models/.gitkeep
COPY streamlit_app.py .
COPY .streamlit ./.streamlit
COPY alembic ./alembic
COPY alembic.ini .
COPY .env.example .
COPY cameras.example.json .

RUN mkdir -p /app/data/evidence /app/data/uploads /app/models /tmp/cityscan/ultralytics /tmp/cityscan/matplotlib

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["python", "scripts/start_deployment.py"]
