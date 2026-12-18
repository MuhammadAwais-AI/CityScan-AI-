# CityScan AI — Multi-Stream Benchmark Report

Generated at: `2026-12-18T05:43:35.181842+00:00`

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
| 1 | 1 | 10 | 10 | 0 (0.0%) | 4.99 | 5.44 | 5.6 | 1/128 | 7.9 | 209.0 | 7.11 | Yes |
| 4 | 4 | 40 | 40 | 0 (0.0%) | 19.97 | 3.84 | 5.47 | 3/128 | 7.6 | 210.8 | 6.04 | Yes |
| 10 | 10 | 100 | 100 | 0 (0.0%) | 49.89 | 2.7 | 3.71 | 7/128 | 9.5 | 212.8 | 6.44 | Yes |
| 25 | 16 | 250 | 250 | 0 (0.0%) | 124.64 | 2.97 | 5.7 | 21/128 | 14.0 | 217.6 | 5.98 | Yes |
| 50 | 16 | 500 | 500 | 0 (0.0%) | 249.48 | 2.5 | 3.69 | 41/128 | 11.4 | 225.1 | 5.87 | Yes |
| 100 | 16 | 1000 | 1000 | 0 (0.0%) | 498.22 | 2.32 | 2.72 | 90/128 | 14.3 | 236.1 | 6.52 | Yes |

## CPU YOLO Forward-Pass Probe

- **Executed:** `True`
- **Model Source:** `yolo11n.yaml (untrained architecture probe)`
- **Frame Size:** `320x240`
- **Avg Inference Latency:** `34.08 ms`
- **P95 Inference Latency:** `31.12 ms`
- **Single-Worker Max Throughput:** `29.34 FPS`
- **Estimated Safe Streams on Single CPU Worker @ 0.2 FPS sampling (5s interval):** `102`
- **Note:** Untrained yolo11n.yaml forward-pass timing only (no trained urban weights exist).

## Reproducing This Benchmark

```bash
.\.venv\Scripts\python.exe scripts\benchmark_multistream.py --counts 1 4 10 25 50 100
```
