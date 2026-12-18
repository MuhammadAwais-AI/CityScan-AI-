"""Scalable architecture Phase 1 tests: 100-camera registry, DB migration, bounded queue, shared batch inference."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.config import Settings
from app.cv_engine.camera_stream import FramePacket, SourceType
from app.cv_engine.detector import BaseDetector, Detection
from app.cv_engine.inference_service import BoundedFrameQueue, QueuedFrame, SharedInferenceService
from app.database.session import create_db_engine, create_session_factory, init_db
from app.services.camera_manager import CameraManager
from app.services.incident_service import IncidentService
from app.services.monitoring_worker import MonitoringWorker


def _make_packet(camera_id: str, idx: int = 1) -> FramePacket:
    return FramePacket(
        camera_id=camera_id,
        frame=np.full((480, 640, 3), idx % 255, dtype=np.uint8),
        captured_at=datetime.now(timezone.utc),
        source_type=SourceType.SIMULATED,
        is_simulated=True,
        width=640,
        height=480,
        frame_index=idx,
    )


def test_sqlite_schema_migration_preserves_legacy_cameras_table(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE cameras (
            id VARCHAR(64) PRIMARY KEY,
            name VARCHAR(120) NOT NULL,
            rtsp_url VARCHAR(512) NOT NULL,
            source_type VARCHAR(32) NOT NULL,
            is_simulated BOOLEAN NOT NULL,
            location VARCHAR(255) NOT NULL,
            latitude FLOAT,
            longitude FLOAT,
            is_active BOOLEAN NOT NULL,
            last_seen DATETIME,
            connection_status VARCHAR(32) NOT NULL,
            last_error TEXT,
            consecutive_failures INTEGER NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO cameras (
            id, name, rtsp_url, source_type, is_simulated, location,
            is_active, connection_status, consecutive_failures, created_at, updated_at
        ) VALUES (
            'cam-legacy', 'Legacy Cam', 'rtsp://u:p@10.0.0.1/live', 'rtsp', 0,
            'Old Plaza', 1, 'disconnected', 0, '2026-12-01T00:00:00', '2026-12-01T00:00:00'
        )
        """
    )
    conn.commit()
    conn.close()

    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    sf = create_session_factory(engine)
    try:
        mgr = CameraManager(sf, Settings(database_url=f"sqlite:///{db_path.as_posix()}"))
        cam = mgr.get_camera("cam-legacy")
        assert cam is not None
        assert cam["camera_group"] == "default"
        assert cam["frame_width"] == 640
        assert cam["sampling_interval_seconds"] == 5.0
    finally:
        engine.dispose()


def test_bulk_register_100_cameras_with_groups_and_per_camera_config(tmp_path: Path) -> None:
    db_path = tmp_path / "scale100.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
    )
    engine = init_db(create_db_engine(settings.database_url))
    sf = create_session_factory(engine)
    try:
        mgr = CameraManager(sf, settings=settings)
        items = [
            {
                "id": f"cam-{i:03d}",
                "name": f"City Camera {i:03d}",
                "rtsp_url": f"rtsp://op:Secret{i}@10.10.{i // 25}.{(i % 25) + 1}:554/stream1",
                "location": f"Zone {i // 25} Intersection {i}",
                "camera_group": f"zone-{i // 25}",
                "target_fps": 2.0 if i % 2 == 0 else 1.0,
                "sampling_interval_seconds": 3.0 if i % 2 == 0 else 5.0,
                "frame_width": 640,
                "frame_height": 480,
            }
            for i in range(100)
        ]
        created = mgr.bulk_register_cameras(items)
        assert len(created) == 100
        assert all("Secret" not in str(c) for c in created)

        zone2 = mgr.list_cameras(group="zone-2")
        assert len(zone2) == 25
        assert zone2[0]["camera_group"] == "zone-2"

        specs = mgr.get_active_specs()
        assert len(specs) == 100
    finally:
        mgr.disconnect_all()
        engine.dispose()


def test_bounded_frame_queue_overload_protection() -> None:
    q = BoundedFrameQueue(max_size=10)
    dropped_ids: list[str] = []
    for i in range(25):
        res = q.put_drop_oldest(QueuedFrame(packet=_make_packet(f"cam-{i:02d}", i), camera_location="Loc"))
        assert res.accepted is True
        if res.dropped_camera_id:
            dropped_ids.append(res.dropped_camera_id)

    assert q.size() == 10
    assert q.peak_depth == 10
    assert q.dropped_total == 15
    assert dropped_ids[0] == "cam-00"

    batch = q.get_batch(max_batch=10, timeout_seconds=0.05)
    assert [b.packet.camera_id for b in batch] == [f"cam-{i:02d}" for i in range(15, 25)]


def test_shared_inference_service_batches_and_isolates_failures(tmp_path: Path) -> None:
    model_loads = {"count": 0}
    batch_sizes: list[int] = []
    lock = threading.Lock()

    class _BatchStubDetector(BaseDetector):
        def __init__(self) -> None:
            with lock:
                model_loads["count"] += 1

        @property
        def is_ready(self) -> bool:
            return True

        @property
        def model_name(self) -> str:
            return "batch-stub"

        def detect(self, frame_packet: FramePacket) -> list[Detection]:
            return self.detect_raw_batch([frame_packet])[0]

        def detect_raw_batch(self, frame_packets: list[FramePacket]) -> list[list[Detection]]:
            with lock:
                batch_sizes.append(len(frame_packets))
            if any(p.camera_id == "cam-crash" for p in frame_packets):
                raise RuntimeError("Simulated inference batch failure")
            outputs: list[list[Detection]] = []
            for pkt in frame_packets:
                if pkt.camera_id.startswith("cam-hit"):
                    outputs.append(
                        [
                            Detection(
                                category="street_litter",
                                confidence=0.88,
                                bbox=(10, 10, 80, 80),
                                label="litter",
                            )
                        ]
                    )
                else:
                    outputs.append([])
            return outputs

    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'infer.db').as_posix()}",
        inference_workers=2,
        inference_batch_size=4,
        inference_batch_timeout_ms=30,
        frame_queue_max_size=64,
        detection_confirmation_frames=1,
    )
    results_seen: list[tuple[str, int]] = []
    svc = SharedInferenceService(
        settings=settings,
        detector_factory=_BatchStubDetector,
        on_result=lambda pkt, _loc, dets: results_seen.append((pkt.camera_id, len(dets))),
    )
    svc.start()
    try:
        # Model loaded once per inference worker (2 workers -> 2 loads)
        assert model_loads["count"] == 2

        # Enqueue 8 normal frames quickly to encourage batching
        for i in range(4):
            svc.submit(_make_packet(f"cam-hit-{i}", i), "Plaza")
            svc.submit(_make_packet(f"cam-clean-{i}", i), "Plaza")

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(results_seen) < 8:
            time.sleep(0.02)

        assert len(results_seen) == 8
        hit_map = dict(results_seen)
        assert all(hit_map[f"cam-hit-{i}"] == 1 for i in range(4))
        assert all(hit_map[f"cam-clean-{i}"] == 0 for i in range(4))
        assert any(sz > 1 for sz in batch_sizes)

        # Inject a failing batch frame -> worker isolates error and continues serving
        svc.submit(_make_packet("cam-crash", 99), "Crash Zone")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and svc.get_stats()["failed_batches"] < 1:
            time.sleep(0.02)
        assert svc.get_stats()["failed_batches"] >= 1
        assert svc.is_running is True
    finally:
        svc.stop(timeout=5.0)


def test_monitoring_worker_10_cameras_per_camera_sampling_and_shared_inference(tmp_path: Path) -> None:
    class _StubCap:
        def __init__(self, val: int) -> None:
            self.opened = True
            self.frame = np.full((480, 640, 3), val, dtype=np.uint8)

        def isOpened(self) -> bool:
            return self.opened

        def read(self):
            return True, self.frame.copy()

        def set(self, _p, _v) -> bool:
            return False

        def release(self) -> None:
            self.opened = False

    class _MultiCamDetector(BaseDetector):
        @property
        def is_ready(self) -> bool:
            return True

        @property
        def model_name(self) -> str:
            return "multi-cam-test"

        def detect(self, frame_packet: FramePacket) -> list[Detection]:
            return self.detect_raw_batch([frame_packet])[0]

        def detect_raw_batch(self, frame_packets: list[FramePacket]) -> list[list[Detection]]:
            return [
                [
                    Detection(
                        category="garbage_accumulation",
                        confidence=0.90,
                        bbox=(20, 20, 120, 120),
                        label="garbage_pile",
                        severity="high",
                    )
                ]
                if pkt.camera_id == "cam-00"
                else []
                for pkt in frame_packets
            ]

    db_path = tmp_path / "worker10.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        monitoring_max_workers=4,
        monitoring_poll_tick_seconds=0.02,
        inference_workers=2,
        inference_batch_size=5,
        inference_batch_timeout_ms=20,
        detection_confirmation_frames=2,
        camera_sync_interval_seconds=1.0,
        camera_health_flush_interval_seconds=1.0,
    )
    settings.ensure_directories()
    engine = init_db(create_db_engine(settings.database_url))
    sf = create_session_factory(engine)
    try:
        cam_mgr = CameraManager(
            sf,
            settings=settings,
            capture_factory=lambda _s, _t: _StubCap(100),
            sleep_fn=lambda _s: None,
        )
        cam_mgr.bulk_register_cameras(
            [
                {
                    "id": f"cam-{i:02d}",
                    "name": f"Cam {i:02d}",
                    "rtsp_url": f"rtsp://u:p@10.0.0.{i + 1}/live",
                    "location": f"Sector {i}",
                    "camera_group": "north" if i < 5 else "south",
                    "sampling_interval_seconds": 0.04 if i == 0 else 0.08,
                }
                for i in range(10)
            ]
        )
        inc_svc = IncidentService(sf, settings=settings)
        worker = MonitoringWorker(
            camera_manager=cam_mgr,
            incident_service=inc_svc,
            detector=_MultiCamDetector(),
            settings=settings,
        )
        worker.start()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            st = worker.get_stats()
            if st["frames_sampled"] >= 20 and st["incidents_created"] == 1:
                break
            time.sleep(0.05)
        worker.stop(timeout=5.0)

        final_stats = worker.get_stats()
        assert final_stats["frames_sampled"] >= 20
        assert final_stats["incidents_created"] == 1
        assert final_stats["inference"]["processed_frames"] >= 20
        assert final_stats["inference"]["worker_count"] == 2
        assert len(inc_svc.list_incidents()) == 1
    finally:
        engine.dispose()
