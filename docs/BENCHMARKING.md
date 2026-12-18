# CityScan AI — Benchmarking Methodology & Results (`docs/BENCHMARKING.md`)

See full machine-generated tables in [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md) and visual charts in [benchmark_performance.png](images/benchmark_performance.png).

## Running Benchmarks Safely on Laptop CPU
```powershell
.\.venv\Scripts\python.exe scripts\benchmark_multistream.py --counts 1 4 10 25 50 100 --duration 1.5
```
This tests progressive stream counts (`1, 4, 10, 25, 50, 100`) using bounded capture worker pools (`--max-workers 16`), shared `320x240` synthetic frames, `BoundedFrameQueue`, and `SharedInferenceService`, plus an isolated host-CPU `yolo11n.yaml` forward-pass timing probe.

## Simulated vs. Production Reality
- **Simulated pipeline result (`100` streams):** Reached `512.72 FPS` (`2.4 ms` avg / `2.78 ms` p95 latency, `0` dropped frames, `0` worker failures, `~6.56 ms` reconnect recovery) using synthetic `320x240` frames.
- **CPU YOLO forward-pass baseline (`320x240`):** `36.36 ms` avg inference (`27.5 FPS` per CPU worker).
- **Real RTSP caveat:** Real H.264/H.265 RTSP decoding across 100 live 1080p cameras demands multi-core FFmpeg/MediaMTX nodes and dedicated NVIDIA GPU inference workers; simulated benchmarks must not be interpreted as 100-camera production RTSP proof on laptop CPU hardware.
