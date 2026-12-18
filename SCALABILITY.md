# CityScan AI — Scalability Architecture (1 to 100 Cameras)

## Design Principles

1. **Decoupled Capture & Shared Inference:** Camera capture threads run independently of AI model execution, submitting frames into `BoundedFrameQueue` (`drop_oldest` backpressure) consumed by `SharedInferenceService` worker threads.
2. **One Model Per Inference Worker:** Instead of loading 100 YOLO instances, `inference_workers` (typically 1–4) each load the model once and execute batched `detect_raw_batch()` calls.
3. **Configurable Sampling & Resolution:** Smart-city cleanliness monitoring does not require 30 FPS per camera. Sampling at `5–10s` intervals and resizing to `640x480` or `640x360` reduces decode/inference load dramatically.
4. **Throttled Database Writes & Redis Caching:** `CameraManager` throttles periodic `last_seen` DB writes (`CAMERA_HEALTH_FLUSH_INTERVAL_SECONDS=5.0`) while flushing status transitions immediately and caching hot status in Redis.
5. **Event-Only Object Storage & Queues:** Redis queues carry compact JSON references (<64 KB), never raw frames; MinIO/S3 stores only incident/verification evidence snapshots, never continuous 100-camera video archives.

## Built-In Deployment Profiles (`app/scale_profiles.py`)

Set `SCALE_PROFILE` in `.env`:

| Profile | Target Cameras | Capture Workers | Inference Workers | Batch Size | Queue Max | Sampling Interval | Resolution |
|---|---:|---:|---:|---:|---:|---:|---:|
| `4cam` | 4 | 4 | 1 | 4 | 64 | 5.0s | 640x480 |
| `10cam` | 10 | 8 | 2 | 8 | 128 | 5.0s | 640x480 |
| `25cam` | 25 | 16 | 2 | 8 | 256 | 6.0s | 640x480 |
| `50cam` | 50 | 24 | 4 | 16 | 512 | 8.0s | 640x360 |
| `100cam` | 100 | 32 | 4 | 16 | 1024 | 10.0s | 640x360 |

## Hardware Reality & Benchmarking Results

- On the development laptop (**Intel Core i5 8th Gen, 4 physical / 8 logical cores, 15.86 GB RAM, Intel UHD Graphics 620 / CPU-only PyTorch, CUDA unavailable**):
  - **Simulated pipeline throughput benchmark (`scripts/benchmark_multistream.py`):** Measured at `1, 4, 10, 25, 50, 100` synthetic `320x240` streams (`batch_size=8`, `inference_workers=2`, `max_workers=16`). The async queue/capture layer processed up to `498.22 FPS` with `0` dropped frames and `~6.0–7.1 ms` synthetic reconnect recovery (see exact numbers in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)).
  - **CPU YOLO forward-pass probe (`yolo11n.yaml`, untrained architecture):** Measured `34.08 ms` average latency (`29.34 FPS` max per CPU worker on `320x240` frames).
- **Sustained 50–100 live RTSP camera decoding + real YOLO inference in production has NOT been validated on physical CCTV streams** and requires dedicated multi-core/GPU inference nodes, MediaMTX relaying, PostgreSQL, Redis, and MinIO.
