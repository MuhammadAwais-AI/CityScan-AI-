"""Regression and integration tests for Phases 4-9 (model health, assignment, security, benchmarks, env profiles)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import yaml

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import (
    UnconfiguredModelDetector,
    YOLODetector,
    create_detector,
)
from app.main import create_app
from app.runtime import AppRuntime
from scripts.benchmark_multistream import parse_args, run_benchmark_suite


def _build_settings(tmp_path: Path, **overrides) -> Settings:
    params = dict(
        database_url=f"sqlite:///{tmp_path / 'phase4_final.db'}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        cameras_config_path=str(tmp_path / "cameras.json"),
        yolo_model_path=str(tmp_path / "missing_weights.pt"),
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="test-admin-password",
        auth_secret_key="test-secret-key-cityscan-phase4",
        cors_allowed_origins="http://localhost:8000,http://127.0.0.1:8000",
    )
    params.update(overrides)
    return Settings(**params)


def test_detector_health_unconfigured_and_configured(tmp_path: Path) -> None:
    missing = UnconfiguredModelDetector(tmp_path / "missing.pt")
    health_missing = missing.get_health()
    assert health_missing["ready"] is False
    assert health_missing["status"] == "unavailable"
    assert "missing.pt" in health_missing["load_error"]

    dummy_weights = tmp_path / "stub.pt"
    dummy_weights.write_bytes(b"stub")

    class _FakeModel:
        names = {0: "garbage_pile"}

        def predict(self, **_kwargs):
            return [SimpleNamespace(boxes=[], names=self.names)]

    settings = _build_settings(tmp_path, yolo_model_path=str(dummy_weights), confidence_threshold=0.55)
    det = create_detector(settings, model_loader=lambda _p: _FakeModel())
    assert isinstance(det, YOLODetector)
    assert det.is_ready is True

    pkt = FramePacket(
        camera_id="cam-01",
        frame=np.zeros((64, 64, 3), dtype=np.uint8),
        captured_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        source_type=SourceType.SIMULATED,
        is_simulated=True,
        width=64,
        height=64,
        frame_index=1,
    )
    assert det.detect_raw(pkt) == []
    h = det.get_health()
    assert h["ready"] is True
    assert h["status"] == "ready"
    assert h["inference_calls"] == 1
    assert h["failed_calls"] == 0
    assert h["confidence_threshold"] == 0.55


def test_api_detector_health_security_headers_and_assignment(tmp_path: Path) -> None:
    settings = _build_settings(tmp_path)
    runtime = AppRuntime(settings=settings)
    app = create_app(settings=settings, runtime=runtime, auto_start=False)

    try:
        with TestClient(app) as client:
            login = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "test-admin-password"},
            )
            assert login.status_code == 200
            assert login.headers.get("X-Content-Type-Options") == "nosniff"
            assert login.headers.get("X-Frame-Options") == "DENY"
            token = login.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            det_res = client.get("/api/detector/health", headers=headers)
            assert det_res.status_code == 200
            det_payload = det_res.json()
            assert det_payload["detector"]["ready"] is False
            assert det_payload["detector"]["status"] == "unavailable"

            # Create incident via service directly and test assignment API
            pkt = FramePacket(
                camera_id="cam-assign-1",
                frame=np.full((80, 120, 3), 80, dtype=np.uint8),
                captured_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
                source_type=SourceType.SIMULATED,
                is_simulated=True,
                width=120,
                height=80,
                frame_index=1,
            )
            runtime.camera_manager.register_camera(
                camera_id="cam-assign-1",
                name="Ward 4 Junction",
                source="demo.mp4",
                location="Ward 4 Main Rd",
            )
            from app.cv_engine.detector import Detection

            results = runtime.incident_service.record_detections(
                pkt,
                "Ward 4 Main Rd",
                [Detection(category="garbage_accumulation", confidence=0.89, bbox=(10, 10, 50, 50), label="garbage", severity="high")],
            )
            assert len(results) == 1
            assert results[0].created is True
            inc_id = results[0].incident["id"]

            assign_res = client.patch(
                f"/api/incidents/{inc_id}/assign",
                headers=headers,
                json={"assigned_to": "Sanitation Team Alpha", "notes": "Dispatched morning truck"},
            )
            assert assign_res.status_code == 200
            assigned_inc = assign_res.json()
            assert assigned_inc["assigned_to"] == "Sanitation Team Alpha"
            assert assigned_inc["status"] == "In Progress"
            assert assigned_inc["admin_notes"] == "Dispatched morning truck"
    finally:
        runtime.shutdown()


def test_multistream_benchmark_script_execution(tmp_path: Path) -> None:
    out_dir = tmp_path / "benchmarks"
    md_path = tmp_path / "BENCHMARK_REPORT.md"
    args = parse_args(
        [
            "--counts",
            "1",
            "4",
            "10",
            "--duration",
            "0.5",
            "--max-workers",
            "4",
            "--sim-infer-ms",
            "1.0",
            "--skip-yolo-probe",
            "--output-dir",
            str(out_dir),
            "--markdown-out",
            str(md_path),
        ]
    )
    payload = run_benchmark_suite(args)
    assert len(payload["results"]) == 3
    assert [r["stream_count"] for r in payload["results"]] == [1, 4, 10]
    for row in payload["results"]:
        assert row["frames_captured"] > 0
        assert row["errors"] == 0
        assert row["camera_recovery_ms"] is not None

    json_file = out_dir / "benchmark_results.json"
    csv_file = out_dir / "benchmark_results.csv"
    assert json_file.is_file()
    assert csv_file.is_file()
    assert md_path.is_file()

    parsed_json = json.loads(json_file.read_text(encoding="utf-8"))
    assert len(parsed_json["results"]) == 3
    with csv_file.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
        assert len(csv_rows) == 3


def test_deployment_profiles_and_compose_validation() -> None:
    root = Path(__file__).resolve().parent.parent
    for profile in ("configs/dev.env.example", "configs/demo.env.example", "configs/prod.env.example"):
        path = root / profile
        assert path.is_file(), f"Missing profile template {profile}"
        text = path.read_text(encoding="utf-8")
        assert "ADMIN_PASSWORD=" in text
        assert "DATABASE_URL=" in text

    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    services = set(compose["services"].keys())
    assert {"postgres", "redis", "minio", "mediamtx", "api", "monitoring_worker", "task_worker"}.issubset(services)
    for svc in compose["services"].values():
        assert "restart" in svc
