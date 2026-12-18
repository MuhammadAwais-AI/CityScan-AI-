"""QA tests covering Phases 5-13 additions (COCO distinction, NMS, rate limit, upload cap, digest, backups, AI worker, charts)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import yaml

from app.config import Settings
from app.cv_engine.detector import (
    Detection,
    YOLODetector,
    apply_class_nms,
    create_detector,
)
from app.main import create_app
from app.runtime import AppRuntime
from app.security import RateLimiter
from scripts.backup_db import backup_sqlite
from scripts.benchmark_multistream import parse_args, run_benchmark_suite
from scripts.run_ai_worker import run_worker_loop


def _settings(tmp_path: Path, **overrides) -> Settings:
    params = dict(
        database_url=f"sqlite:///{tmp_path / 'master.db'}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        cameras_config_path=str(tmp_path / "cameras.json"),
        yolo_model_path=str(tmp_path / "missing.pt"),
        redis_enabled=False,
        storage_backend="local",
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="test-master-password",
        auth_secret_key="test-master-secret-key",
    )
    params.update(overrides)
    return Settings(**params)


def test_coco_fallback_distinction_and_class_nms(tmp_path: Path) -> None:
    class _FakeCoco:
        names = {0: "bottle"}

        def predict(self, **_kwargs):
            return [SimpleNamespace(boxes=[], names=self.names)]

    settings = _settings(tmp_path, yolo_allow_coco_fallback=True)
    det = create_detector(settings, model_loader=lambda _p: _FakeCoco())
    assert isinstance(det, YOLODetector)
    h = det.get_health()
    assert h["model_profile"] == "coco_general"
    assert h["is_cleanliness_specialized"] is False

    # Same-category overlapping detections should deduplicate via apply_class_nms
    d1 = Detection(category="street_litter", confidence=0.9, bbox=(10, 10, 60, 60), label="litter")
    d2 = Detection(category="street_litter", confidence=0.7, bbox=(12, 12, 58, 58), label="litter")
    d3 = Detection(category="road_damage", confidence=0.8, bbox=(12, 12, 58, 58), label="pothole")
    kept = apply_class_nms([d1, d2, d3], iou_threshold=0.45)
    assert len(kept) == 2
    assert {k.category for k in kept} == {"street_litter", "road_damage"}


def test_rate_limiter_upload_limit_digest_and_assignment_alert(tmp_path: Path) -> None:
    limiter = RateLimiter()
    assert limiter.allow("client-1", limit=2, window_seconds=60.0)[0] is True
    assert limiter.allow("client-1", limit=2, window_seconds=60.0)[0] is True
    allowed, retry_after = limiter.allow("client-1", limit=2, window_seconds=60.0)
    assert allowed is False
    assert retry_after >= 1

    settings = _settings(tmp_path, max_upload_mb=1, login_rate_limit_per_minute=20)
    rt = AppRuntime(settings=settings)
    app = create_app(settings=settings, runtime=rt, auto_start=False)
    try:
        with TestClient(app) as client:
            tok = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "test-master-password"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            # Upload > 1 MB should return 413 Payload Too Large
            big_payload = b"0" * (1024 * 1024 + 64)
            res_big = client.post(
                "/api/uploads/video",
                headers=headers,
                files={"file": ("huge.mp4", io.BytesIO(big_payload), "video/mp4")},
            )
            assert res_big.status_code == 413

            # Sanitized config, in-app notifications, and daily/weekly digest endpoints
            cfg_res = client.get("/api/config/runtime", headers=headers)
            assert cfg_res.status_code == 200
            assert "admin_password" not in cfg_res.json()
            assert cfg_res.json()["max_upload_mb"] == 1

            digest_daily = client.get("/api/reports/digest?period=daily", headers=headers)
            digest_weekly = client.get("/api/reports/digest?period=weekly", headers=headers)
            assert digest_daily.status_code == 200
            assert digest_daily.json()["window_days"] == 1
            assert digest_weekly.json()["window_days"] == 7

            in_app = client.get("/api/notifications/in-app", headers=headers)
            assert in_app.status_code == 200
            assert "items" in in_app.json()
    finally:
        rt.shutdown()


def test_sqlite_backup_ai_worker_and_benchmark_chart(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    rt = AppRuntime(settings=settings)
    try:
        db_file = tmp_path / "master.db"
        assert db_file.is_file()
        backup_file = backup_sqlite(db_file, tmp_path / "backups")
        assert backup_file.is_file()
        assert backup_file.stat().st_size > 0
    finally:
        pass

    # Exercise run_worker_loop single iteration cleanly
    processed = run_worker_loop(rt, poll_interval=0.05, max_iterations=1)
    assert processed == 0

    # Verify PNG chart generation inside benchmark runner
    out_dir = tmp_path / "bench"
    chart_out = tmp_path / "chart.png"
    args = parse_args(
        [
            "--counts",
            "1",
            "4",
            "--duration",
            "0.4",
            "--max-workers",
            "2",
            "--sim-infer-ms",
            "1.0",
            "--skip-yolo-probe",
            "--output-dir",
            str(out_dir),
            "--markdown-out",
            str(tmp_path / "BENCH.md"),
            "--chart-out",
            str(chart_out),
        ]
    )
    payload = run_benchmark_suite(args)
    assert chart_out.is_file()
    assert chart_out.stat().st_size > 1000
    assert (out_dir / "benchmark_performance.png").is_file()
    assert payload["summary"]["max_stable_simulated_streams"] == 4


def test_nginx_and_compose_proxy_config() -> None:
    root = Path(__file__).resolve().parent.parent
    nginx_conf = root / "nginx" / "cityscan.conf"
    assert nginx_conf.is_file()
    assert "proxy_pass http://cityscan_api;" in nginx_conf.read_text(encoding="utf-8")

    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "ai_worker" in compose["services"]
    assert "reverse_proxy" in compose["services"]
