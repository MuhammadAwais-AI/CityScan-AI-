# CPU-friendly production Dockerfile for CityScan AI (optional GPU via host NVIDIA runtime)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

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
    pip install -r requirements.txt

COPY app ./app
COPY frontend ./frontend
COPY scripts ./scripts
COPY alembic ./alembic
COPY alembic.ini .
COPY .env.example .
COPY cameras.example.json .

RUN mkdir -p /app/data/evidence /app/data/uploads /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["python", "scripts/run_server.py", "--host", "0.0.0.0", "--port", "8000"]
