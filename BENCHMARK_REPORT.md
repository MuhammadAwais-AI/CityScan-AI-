# CityScan AI — Multi-Stream Benchmark Report

Generated at: `2026-12-18T06:53:44.396395+00:00`

## Honest Capacity Distinction

- **Simulated Stream Ingestion & Queue Benchmark:** Measured directly using synthetic `320x240` frames, `CameraStream`, `BoundedFrameQueue`, and `SharedInferenceService` with capped worker pools.
- **AI Inference Latency (CPU Probe):** Measured separately via `YOLO` forward pass on host CPU. Real urban-cleanliness weights (`models/*.pt`) are not yet trained/bundled, so object accuracy is not benchmarked here.
- **Production 100-Camera Capacity:** **Not validated on this laptop hardware.** Full 100-camera production RTSP decoding + AI inference requires dedicated GPU inference workers and horizontal server scaling (see [SCALABILITY.md](SCALABILITY.md)).

## Test Hardware & Environment

- **OS / Platform:** `Windows-11-10.0.26300-SP0`
- **CPU Cores (Logical / Physical):** `8` / `4`
- **System RAM:** `15.86 GB`
- **PyTorch CUDA Available:** `False` (`CPU-only / Intel integrated graphics`)

## Simulated Multi-Stream Pipeline Results

| Streams | Worker Pool | Captured | Processed | Dropped (%) | Throughput (FPS) | Avg Latency (ms) | P95 Latency (ms) | Peak Queue | CPU (%) | Process RSS (MB) | Recovery (ms) | Stable |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 1 | 8 | 8 | 0 (0.0%) | 5.32 | 5.47 | 5.66 | 1/128 | 11.5 | 210.0 | 6.35 | Yes |
| 4 | 4 | 32 | 32 | 0 (0.0%) | 21.28 | 3.76 | 5.31 | 4/128 | 10.9 | 211.5 | 7.14 | Yes |
| 10 | 10 | 80 | 80 | 0 (0.0%) | 53.15 | 3.38 | 5.67 | 8/128 | 12.6 | 213.5 | 6.53 | Yes |
| 25 | 16 | 200 | 200 | 0 (0.0%) | 132.68 | 2.88 | 5.67 | 16/128 | 10.4 | 218.3 | 6.37 | Yes |
| 50 | 16 | 400 | 400 | 0 (0.0%) | 265.22 | 2.95 | 5.84 | 40/128 | 24.6 | 225.4 | 6.93 | Yes |
| 100 | 16 | 800 | 800 | 0 (0.0%) | 512.72 | 2.4 | 2.78 | 84/128 | 15.2 | 237.1 | 6.56 | Yes |

## CPU YOLO Forward-Pass Probe

- **Executed:** `True`
- **Model Source:** `yolo11n.yaml (untrained architecture probe)`
- **Frame Size:** `320x240`
- **Avg Inference Latency:** `36.36 ms`
- **P95 Inference Latency:** `32.6 ms`
- **Single-Worker Max Throughput:** `27.5 FPS`
- **Estimated Safe Streams on Single CPU Worker @ 0.2 FPS sampling (5s interval):** `96`
- **Note:** Untrained yolo11n.yaml forward-pass timing only (no trained urban weights exist).


## Capacity Assessment & 100-Stream Infrastructure Recommendation

- **Max Stable Simulated Stream Tier Tested:** `100` streams
- **Estimated Safe Live CPU Streams (@ 5s / 0.2 FPS sampling, single worker):** `96` (untrained forward pass baseline only; RTSP H.264 decode adds extra CPU load)
- **Recommended Production Infrastructure for 100 Real RTSP Streams:** 100 live RTSP streams @ 5s-10s sampling require MediaMTX RTSP proxy, PostgreSQL 16, Redis 7, MinIO, 16+ CPU cores for FFmpeg decode, and 1-2 NVIDIA T4/L4 GPUs (or multi-node GPU workers) for YOLO inference.

## Reproducing This Benchmark

```bash
.\.venv\Scripts\python.exe scripts\benchmark_multistream.py --counts 1 4 10 25 50 100
```
