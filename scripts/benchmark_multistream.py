"""Hardware-safe multi-camera benchmarking suite for CityScan AI.

Benchmarks progressive simulated camera stream counts (1, 4, 10, 25, 50, 100)
using bounded queues, a capped capture worker pool, and SharedInferenceService.
Also runs a small, explicit YOLO CPU latency probe (using configured weights if
present, or an ephemeral un-trained YAML architecture solely for forward-pass
timing) and clearly distinguishes simulated ingestion from real AI inference
capacity and unvalidated 100-camera production capacity.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings, get_settings
from app.cv_engine.camera_stream import (
    CameraSpec,
    CameraStream,
    ConnectionStatus,
    FramePacket,
    SourceType,
)
from app.cv_engine.detector import BaseDetector, Detection, get_hardware_capabilities
from app.cv_engine.inference_service import QueuedFrame, SharedInferenceService


class _TimedPipelineDetector(BaseDetector):
    """Lightweight deterministic detector stub for measuring queue/worker throughput."""

    def __init__(self, simulated_inference_ms: float = 0.0) -> None:
        self._sleep_s = max(0.0, float(simulated_inference_ms) / 1000.0)

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return f"synthetic-pipeline-stub({self._sleep_s * 1000:.1f}ms)"

    def detect(self, frame_packet: FramePacket) -> list[Detection]:
        if self._sleep_s > 0:
            time.sleep(self._sleep_s)
        return []

    def detect_raw_batch(self, frame_packets: list[FramePacket]) -> list[list[Detection]]:
        if self._sleep_s > 0 and frame_packets:
            # Simulate realistic batched speedup (~35% per extra frame)
            batch_sleep = self._sleep_s * (1.0 + 0.35 * max(0, len(frame_packets) - 1))
            time.sleep(batch_sleep)
        return [[] for _ in frame_packets]


class _SyntheticCapture:
    """In-memory synthetic OpenCV-compatible capture using a shared template frame."""

    def __init__(
        self,
        template_frame: np.ndarray,
        *,
        fail_after: int | None = None,
    ) -> None:
        self._frame = template_frame
        self._opened = True
        self._reads = 0
        self._fail_after = fail_after

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        self._reads += 1
        if self._fail_after is not None and self._reads > self._fail_after:
            self._opened = False
            return False, None
        return True, self._frame

    def release(self) -> None:
        self._opened = False


@dataclass
class StreamBenchmarkRow:
    stream_count: int
    successful_connections: int
    worker_pool_size: int
    inference_workers: int
    duration_seconds: float
    frame_width: int
    frame_height: int
    frames_captured: int
    frames_processed: int
    dropped_frames: int
    drop_rate_percent: float
    throughput_fps: float
    avg_latency_ms: float
    p95_latency_ms: float
    peak_queue_depth: int
    queue_max_size: int
    cpu_percent: float
    ram_used_mb: float
    ram_percent: float
    process_rss_mb: float
    gpu_percent: float | None
    camera_recovery_ms: float | None
    worker_failures: int
    errors: int
    stable: bool
    notes: str


def _sample_gpu_utilization() -> float | None:
    """Query NVIDIA GPU utilization via nvidia-smi if available."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first_line = proc.stdout.strip().splitlines()[0].strip()
        return float(first_line)
    except Exception:
        return None


def _run_yolo_cpu_probe(settings: Settings, frame_width: int, frame_height: int) -> dict[str, Any]:
    """Measure real CPU forward-pass latency using YOLO weights or ephemeral YAML architecture."""
    weights_path = Path(settings.yolo_model_path)
    using_real_weights = weights_path.is_file()
    probe_result: dict[str, Any] = {
        "executed": False,
        "using_real_weights": using_real_weights,
        "model_source": str(weights_path) if using_real_weights else "yolo11n.yaml (untrained architecture probe)",
        "device": "cpu",
        "runs": 0,
        "frame_size": f"{frame_width}x{frame_height}",
        "avg_inference_ms": None,
        "p95_inference_ms": None,
        "max_fps_single_worker": None,
        "estimated_max_streams_at_0_2_fps": None,
        "note": None,
    }
    try:
        from ultralytics import YOLO

        model = YOLO(str(weights_path) if using_real_weights else "yolo11n.yaml")
        sample_img = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
        # Warmup call
        model.predict(source=sample_img, device="cpu", imgsz=max(frame_width, frame_height), verbose=False)

        latencies_ms: list[float] = []
        runs = 6
        for _ in range(runs):
            t0 = time.perf_counter()
            model.predict(
                source=sample_img,
                device="cpu",
                imgsz=max(frame_width, frame_height),
                verbose=False,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = sum(latencies_ms) / len(latencies_ms)
        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
        max_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        # Assume 1 sampled frame every 5 seconds (0.2 FPS) per camera with 70% headroom
        est_streams = int((max_fps / 0.2) * 0.7)

        probe_result.update(
            {
                "executed": True,
                "runs": runs,
                "avg_inference_ms": round(avg_ms, 2),
                "p95_inference_ms": round(sorted_lat[p95_idx], 2),
                "max_fps_single_worker": round(max_fps, 2),
                "estimated_max_streams_at_0_2_fps": max(1, est_streams),
                "note": (
                    "Real configured weights benchmarked on CPU."
                    if using_real_weights
                    else "Untrained yolo11n.yaml forward-pass timing only (no trained urban weights exist)."
                ),
            }
        )
        del model
        gc.collect()
    except Exception as exc:
        probe_result["note"] = f"YOLO CPU probe skipped/failed: {exc}"
    return probe_result


def _measure_camera_recovery(template_frame: np.ndarray) -> float | None:
    """Measure disconnect + auto-reconnect roundtrip on a synthetic CameraStream."""
    state: dict[str, Any] = {"fail": False, "last_cap": None}

    def factory(_src: str | int, _src_type: SourceType) -> Any:
        cap = _SyntheticCapture(template_frame, fail_after=0 if state["fail"] else None)
        state["last_cap"] = cap
        return cap

    spec = CameraSpec(
        id="bench-recovery-cam",
        name="Recovery Probe",
        location="Synthetic Rack",
        source_type=SourceType.RTSP,
        source="rtsp://127.0.0.1/synthetic/recovery",
        frame_width=template_frame.shape[1],
        frame_height=template_frame.shape[0],
        sampling_interval_seconds=0.1,
        reconnect_delay_seconds=0.005,
    )
    stream = CameraStream(spec, capture_factory=factory)
    try:
        stream.connect()
        first_pkt = stream.read_frame(auto_reconnect=False)
        assert first_pkt is not None
        # Force active underlying capture to fail its next read()
        state["fail"] = True
        if state["last_cap"] is not None:
            state["last_cap"]._fail_after = 0
        t0 = time.perf_counter()
        pkt1 = stream.read_frame(auto_reconnect=False)
        assert pkt1 is None and stream.connection_status == ConnectionStatus.DISCONNECTED
        state["fail"] = False
        pkt2 = stream.read_frame(auto_reconnect=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if pkt2 is not None and stream.connection_status == ConnectionStatus.CONNECTED:
            return round(elapsed_ms, 2)
        return None
    finally:
        stream.disconnect()


def benchmark_tier(
    stream_count: int,
    *,
    duration_seconds: float,
    max_workers: int,
    inference_workers: int,
    batch_size: int,
    queue_max_size: int,
    frame_width: int,
    frame_height: int,
    target_fps_per_cam: float,
    simulated_inference_ms: float,
) -> StreamBenchmarkRow:
    """Benchmark a single simulated stream tier safely within memory and thread bounds."""
    template = np.full((frame_height, frame_width, 3), 96, dtype=np.uint8)
    settings = Settings(
        inference_workers=max(1, inference_workers),
        inference_batch_size=max(1, batch_size),
        frame_queue_max_size=max(32, queue_max_size),
        inference_batch_timeout_ms=25,
        detection_confirmation_frames=1,
    )

    detector = _TimedPipelineDetector(simulated_inference_ms=simulated_inference_ms)
    svc = SharedInferenceService(
        settings=settings,
        detector_factory=lambda: detector,
    )
    svc.start()

    streams: list[CameraStream] = []
    for idx in range(stream_count):
        spec = CameraSpec(
            id=f"bench-cam-{idx + 1:03d}",
            name=f"Benchmark Stream {idx + 1:03d}",
            location="Synthetic Sector",
            source_type=SourceType.RTSP,
            source=f"rtsp://127.0.0.1/synthetic/cam-{idx + 1:03d}",
            frame_width=frame_width,
            frame_height=frame_height,
            sampling_interval_seconds=0.05,
            reconnect_delay_seconds=0.01,
        )
        stream = CameraStream(
            spec,
            capture_factory=lambda _src, _st, fr=template: _SyntheticCapture(fr),
        )
        if not stream.connect():
            raise RuntimeError(f"Failed to open synthetic benchmark stream {spec.id}")
        streams.append(stream)

    process = psutil.Process()
    psutil.cpu_percent(interval=None)  # prime counter
    cpu_samples: list[float] = []
    rss_samples_mb: list[float] = []
    ram_pct_samples: list[float] = []

    pool_size = min(max(1, max_workers), stream_count)
    captured_lock = threading.Lock()
    captured_count = 0
    error_count = 0

    stop_at = time.monotonic() + max(0.5, duration_seconds)
    interval_per_cam = 1.0 / max(0.1, target_fps_per_cam)

    def _poll_one(cam_stream: CameraStream) -> None:
        nonlocal captured_count, error_count
        try:
            pkt = cam_stream.read_frame(auto_reconnect=True)
            if pkt is None:
                return
            res = svc.submit(pkt, cam_stream.spec.location)
            if res.dropped_camera_id is not None:
                cam_stream.record_dropped_frame()
            with captured_lock:
                captured_count += 1
        except Exception:
            with captured_lock:
                error_count += 1

    try:
        with ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix="bench-cap") as pool:
            while time.monotonic() < stop_at:
                cycle_start = time.monotonic()
                futures = [pool.submit(_poll_one, st) for st in streams]
                for fut in futures:
                    fut.result(timeout=5.0)
                cpu_samples.append(psutil.cpu_percent(interval=None))
                mem = psutil.virtual_memory()
                ram_pct_samples.append(mem.percent)
                rss_samples_mb.append(process.memory_info().rss / (1024 * 1024))

                elapsed_cycle = time.monotonic() - cycle_start
                sleep_left = interval_per_cam - elapsed_cycle
                remaining = stop_at - time.monotonic()
                if sleep_left > 0 and remaining > 0:
                    time.sleep(min(sleep_left, remaining))

        # Briefly allow queued frames to drain cleanly
        drain_deadline = time.monotonic() + 1.5
        while svc.get_stats()["queue_depth"] > 0 and time.monotonic() < drain_deadline:
            time.sleep(0.05)

        stats = svc.get_stats()
    finally:
        svc.stop(timeout=5.0)
        for st in streams:
            st.disconnect()

    recovery_ms = _measure_camera_recovery(template)
    connected_count = len(streams)
    del streams
    del template
    gc.collect()

    dropped = int(stats["dropped_frames"])
    drop_rate = round((dropped / captured_count) * 100.0, 2) if captured_count > 0 else 0.0
    avg_cpu = round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else 0.0
    peak_rss = round(max(rss_samples_mb), 1) if rss_samples_mb else 0.0
    avg_ram_pct = round(sum(ram_pct_samples) / len(ram_pct_samples), 1) if ram_pct_samples else 0.0
    vm = psutil.virtual_memory()
    gpu_pct = _sample_gpu_utilization()

    worker_failures = error_count + int(stats["failed_batches"])
    stable = worker_failures == 0 and avg_ram_pct < 90.0
    notes = "Simulated frame pipeline"
    if drop_rate > 10.0:
        notes += f"; backpressure drop rate {drop_rate}% under load"

    return StreamBenchmarkRow(
        stream_count=stream_count,
        successful_connections=connected_count,
        worker_pool_size=pool_size,
        inference_workers=inference_workers,
        duration_seconds=round(duration_seconds, 2),
        frame_width=frame_width,
        frame_height=frame_height,
        frames_captured=captured_count,
        frames_processed=int(stats["processed_frames"]),
        dropped_frames=dropped,
        drop_rate_percent=drop_rate,
        throughput_fps=float(stats["throughput_fps"]),
        avg_latency_ms=float(stats["avg_latency_ms"]),
        p95_latency_ms=float(stats["p95_latency_ms"]),
        peak_queue_depth=int(stats["peak_queue_depth"]),
        queue_max_size=int(stats["queue_max_size"]),
        cpu_percent=avg_cpu,
        ram_used_mb=round(vm.used / (1024 * 1024), 1),
        ram_percent=avg_ram_pct,
        process_rss_mb=peak_rss,
        gpu_percent=gpu_pct,
        camera_recovery_ms=recovery_ms,
        worker_failures=worker_failures,
        errors=worker_failures,
        stable=stable,
        notes=notes,
    )


def render_performance_charts(rows: list[dict[str, Any]], output_path: Path) -> Path | None:
    """Render a 3-panel performance chart PNG (Throughput, Latency, CPU & Queue) via OpenCV."""
    if not rows:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1260, 420
    canvas = np.full((h, w, 3), (24, 17, 11), dtype=np.uint8)  # dark navy BGR

    panels = [
        ("Throughput (FPS)", "throughput_fps", (248, 189, 56), (40, 20, 400, 380)),
        ("Avg Inference Latency (ms)", "avg_latency_ms", (94, 197, 34), (440, 20, 400, 380)),
        ("Host CPU Utilization (%)", "cpu_percent", (11, 158, 245), (840, 20, 400, 380)),
    ]

    for title, metric, color, (px, py, pw, ph) in panels:
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (46, 35, 23), -1)
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (86, 52, 37), 1)
        cv2.putText(canvas, title, (px + 14, py + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 232, 226), 1, cv2.LINE_AA)

        vals = [float(r.get(metric) or 0.0) for r in rows]
        max_val = max(vals) if max(vals) > 0 else 1.0
        chart_left = px + 36
        chart_right = px + pw - 20
        chart_bottom = py + ph - 48
        chart_top = py + 55
        usable_w = max(1, chart_right - chart_left)
        usable_h = max(1, chart_bottom - chart_top)
        cv2.line(canvas, (chart_left, chart_bottom), (chart_right, chart_bottom), (110, 95, 80), 1)
        cv2.line(canvas, (chart_left, chart_top), (chart_left, chart_bottom), (110, 95, 80), 1)

        n = len(rows)
        slot_w = usable_w / max(1, n)
        bar_w = max(14, int(slot_w * 0.55))
        for idx, (row, val) in enumerate(zip(rows, vals)):
            cx = int(chart_left + idx * slot_w + slot_w / 2)
            bh = int((val / max_val) * usable_h)
            x1 = cx - bar_w // 2
            x2 = cx + bar_w // 2
            y1 = chart_bottom - bh
            cv2.rectangle(canvas, (x1, y1), (x2, chart_bottom), color, -1)
            cv2.putText(
                canvas,
                f"{val:.1f}",
                (max(chart_left, x1 - 4), max(chart_top - 4, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"{row['stream_count']}c",
                (max(chart_left, cx - 12), chart_bottom + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 170, 155),
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(str(output_path), canvas)
    return output_path


def render_markdown_report(
    payload: dict[str, Any],
) -> str:
    host = payload["host"]
    probe = payload["yolo_cpu_probe"]
    rows = payload["results"]

    lines: list[str] = [
        "# CityScan AI — Multi-Stream Benchmark Report",
        "",
        f"Generated at: `{payload['generated_at_utc']}`",
        "",
        "## Honest Capacity Distinction",
        "",
        "- **Simulated Stream Ingestion & Queue Benchmark:** Measured directly using synthetic `320x240` frames, `CameraStream`, `BoundedFrameQueue`, and `SharedInferenceService` with capped worker pools.",
        "- **AI Inference Latency (CPU Probe):** Measured separately via `YOLO` forward pass on host CPU. Real urban-cleanliness weights (`models/*.pt`) are not yet trained/bundled, so object accuracy is not benchmarked here.",
        "- **Production 100-Camera Capacity:** **Not validated on this laptop hardware.** Full 100-camera production RTSP decoding + AI inference requires dedicated GPU inference workers and horizontal server scaling (see [SCALABILITY.md](SCALABILITY.md)).",
        "",
        "## Test Hardware & Environment",
        "",
        f"- **OS / Platform:** `{host['platform']}`",
        f"- **CPU Cores (Logical / Physical):** `{host['cpu_logical']}` / `{host['cpu_physical']}`",
        f"- **System RAM:** `{host['ram_total_gb']} GB`",
        f"- **PyTorch CUDA Available:** `{host['cuda_available']}` (`{host['gpu_device'] or 'CPU-only / Intel integrated graphics'}`)",
        "",
        "## Simulated Multi-Stream Pipeline Results",
        "",
        "| Streams | Worker Pool | Captured | Processed | Dropped (%) | Throughput (FPS) | Avg Latency (ms) | P95 Latency (ms) | Peak Queue | CPU (%) | Process RSS (MB) | Recovery (ms) | Stable |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['stream_count']} | {r['worker_pool_size']} | {r['frames_captured']} | "
            f"{r['frames_processed']} | {r['dropped_frames']} ({r['drop_rate_percent']}%) | "
            f"{r['throughput_fps']} | {r['avg_latency_ms']} | {r['p95_latency_ms']} | "
            f"{r['peak_queue_depth']}/{r['queue_max_size']} | {r['cpu_percent']} | "
            f"{r['process_rss_mb']} | {r['camera_recovery_ms'] or 'N/A'} | "
            f"{'Yes' if r['stable'] else 'No'} |"
        )

    lines.extend(
        [
            "",
            "## CPU YOLO Forward-Pass Probe",
            "",
            f"- **Executed:** `{probe.get('executed')}`",
            f"- **Model Source:** `{probe.get('model_source', 'skipped')}`",
            f"- **Frame Size:** `{probe.get('frame_size', 'N/A')}`",
            f"- **Avg Inference Latency:** `{probe.get('avg_inference_ms')} ms`",
            f"- **P95 Inference Latency:** `{probe.get('p95_inference_ms')} ms`",
            f"- **Single-Worker Max Throughput:** `{probe.get('max_fps_single_worker')} FPS`",
            f"- **Estimated Safe Streams on Single CPU Worker @ 0.2 FPS sampling (5s interval):** `{probe.get('estimated_max_streams_at_0_2_fps')}`",
            f"- **Note:** {probe.get('note')}",
            "",
        ]
    )
    summary = payload.get("summary", {})
    lines.extend(
        [
            "",
            "## Capacity Assessment & 100-Stream Infrastructure Recommendation",
            "",
            f"- **Max Stable Simulated Stream Tier Tested:** `{summary.get('max_stable_simulated_streams', 'N/A')}` streams",
            f"- **Estimated Safe Live CPU Streams (@ 5s / 0.2 FPS sampling, single worker):** `{probe.get('estimated_max_streams_at_0_2_fps', 'N/A')}` (untrained forward pass baseline only; RTSP H.264 decode adds extra CPU load)",
            f"- **Recommended Production Infrastructure for 100 Real RTSP Streams:** {summary.get('recommended_100cam_infra', 'MediaMTX RTSP relay + 2x NVIDIA L4/T4 GPU inference nodes + 16-vCPU/32GB host + PostgreSQL + Redis + MinIO.')}",
            "",
            "## Reproducing This Benchmark",
            "",
            "```bash",
            ".\\.venv\\Scripts\\python.exe scripts\\benchmark_multistream.py --counts 1 4 10 25 50 100",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_benchmark_suite(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    hw = get_hardware_capabilities()
    vm = psutil.virtual_memory()

    rows: list[dict[str, Any]] = []
    for count in args.counts:
        row = benchmark_tier(
            count,
            duration_seconds=args.duration,
            max_workers=args.max_workers,
            inference_workers=args.inference_workers,
            batch_size=args.batch_size,
            queue_max_size=args.queue_size,
            frame_width=args.width,
            frame_height=args.height,
            target_fps_per_cam=args.target_fps,
            simulated_inference_ms=args.sim_infer_ms,
        )
        rows.append(asdict(row))

    probe = (
        {"executed": False, "note": "Skipped via --skip-yolo-probe"}
        if args.skip_yolo_probe
        else _run_yolo_cpu_probe(settings, args.width, args.height)
    )

    stable_tiers = [r["stream_count"] for r in rows if r["stable"]]
    max_stable = max(stable_tiers) if stable_tiers else 0
    summary = {
        "max_stable_simulated_streams": max_stable,
        "recommended_100cam_infra": (
            "100 live RTSP streams @ 5s-10s sampling require MediaMTX RTSP proxy, "
            "PostgreSQL 16, Redis 7, MinIO, 16+ CPU cores for FFmpeg decode, "
            "and 1-2 NVIDIA T4/L4 GPUs (or multi-node GPU workers) for YOLO inference."
        ),
    }

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_logical": psutil.cpu_count(logical=True),
            "cpu_physical": psutil.cpu_count(logical=False),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "cuda_available": hw["cuda_available"],
            "gpu_device": hw["device_name"],
        },
        "parameters": {
            "counts": args.counts,
            "duration_seconds": args.duration,
            "max_workers": args.max_workers,
            "inference_workers": args.inference_workers,
            "batch_size": args.batch_size,
            "queue_size": args.queue_size,
            "frame_size": f"{args.width}x{args.height}",
            "target_fps_per_cam": args.target_fps,
            "simulated_inference_ms": args.sim_infer_ms,
        },
        "summary": summary,
        "yolo_cpu_probe": probe,
        "results": rows,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    csv_path = out_dir / "benchmark_results.csv"

    chart_path = render_performance_charts(rows, out_dir / "benchmark_performance.png")
    if chart_path is not None:
        payload["chart_path"] = str(chart_path)
    if args.chart_out:
        extra_chart = render_performance_charts(rows, Path(args.chart_out))
        if extra_chart is not None:
            payload["docs_chart_path"] = str(extra_chart)

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if args.markdown_out:
        md_path = Path(args.markdown_out)
        md_path.write_text(render_markdown_report(payload), encoding="utf-8")

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CityScan AI multi-stream benchmark tool")
    parser.add_argument(
        "--counts",
        type=int,
        nargs="+",
        default=[1, 4, 10, 25, 50, 100],
        help="Stream counts to benchmark progressively.",
    )
    parser.add_argument("--duration", type=float, default=2.0, help="Seconds per stream tier.")
    parser.add_argument("--max-workers", type=int, default=16, help="Max concurrent capture worker threads.")
    parser.add_argument("--inference-workers", type=int, default=2, help="SharedInferenceService worker count.")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size.")
    parser.add_argument("--queue-size", type=int, default=128, help="Bounded queue capacity.")
    parser.add_argument("--width", type=int, default=320, help="Synthetic frame width.")
    parser.add_argument("--height", type=int, default=240, help="Synthetic frame height.")
    parser.add_argument("--target-fps", type=float, default=5.0, help="Polling target FPS per camera.")
    parser.add_argument("--sim-infer-ms", type=float, default=5.0, help="Simulated per-batch base inference delay.")
    parser.add_argument("--skip-yolo-probe", action="store_true", help="Skip the CPU YOLO forward-pass probe.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "benchmarks"),
        help="Directory for JSON/CSV benchmark reports.",
    )
    parser.add_argument(
        "--markdown-out",
        type=str,
        default=str(PROJECT_ROOT / "BENCHMARK_REPORT.md"),
        help="Output path for Markdown summary report.",
    )
    parser.add_argument(
        "--chart-out",
        type=str,
        default=str(PROJECT_ROOT / "docs" / "images" / "benchmark_performance.png"),
        help="Output path for PNG performance chart.",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    payload = run_benchmark_suite(args)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
