"""Phase 3 production infrastructure tests: DB/Alembic, Redis, S3/MinIO, Docker, RBAC, and profiles."""

from __future__ import annotations

import io
from pathlib import Path

import yaml
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient

from app.config import Settings
from app.database.session import check_db_health, create_db_engine, recover_db_connection
from app.main import create_app
from app.runtime import AppRuntime
from app.scale_profiles import SCALE_PROFILES, apply_scale_profile, list_scale_profiles
from app.security import hash_password, verify_password
from app.services.redis_service import RedisBroker
from app.services.storage_service import EvidenceStorageService


class _MockRedisClient:
    """In-memory Redis double verifying RedisBroker commands, bounding, and TTL cache."""

    def __init__(self, fail_on_ping: bool = False) -> None:
        self.fail_on_ping = fail_on_ping
        self.fail_runtime = False
        self.lists: dict[str, list[str]] = {}
        self.kv: dict[str, str] = {}
        self.closed = False

    def ping(self) -> bool:
        if self.fail_on_ping or self.fail_runtime:
            raise ConnectionError("Redis unreachable")
        return True

    def rpush(self, key: str, value: str) -> int:
        if self.fail_runtime:
            raise ConnectionError("Redis dropped")
        lst = self.lists.setdefault(key, [])
        lst.append(value)
        return len(lst)

    def ltrim(self, key: str, start: int, stop: int) -> None:
        lst = self.lists.get(key, [])
        end = None if stop == -1 else stop + 1
        self.lists[key] = lst[start:end]

    def lpop(self, key: str) -> str | None:
        if self.fail_runtime:
            raise ConnectionError("Redis dropped")
        lst = self.lists.get(key, [])
        return lst.pop(0) if lst else None

    def llen(self, key: str) -> int:
        if self.fail_runtime:
            raise ConnectionError("Redis dropped")
        return len(self.lists.get(key, []))

    def setex(self, key: str, _ttl: int, value: str) -> None:
        if self.fail_runtime:
            raise ConnectionError("Redis dropped")
        self.kv[key] = value

    def get(self, key: str) -> str | None:
        if self.fail_runtime:
            raise ConnectionError("Redis dropped")
        return self.kv.get(key)

    def delete(self, key: str) -> None:
        self.kv.pop(key, None)

    def close(self) -> None:
        self.closed = True


class _MockS3Client:
    """In-memory S3/MinIO boto3 double verifying bucket checks, uploads, reads, and failures."""

    def __init__(self, fail_put: bool = False) -> None:
        self.fail_put = fail_put
        self.buckets: set[str] = set()
        self.objects: dict[tuple[str, str], tuple[bytes, str]] = {}

    def head_bucket(self, Bucket: str) -> None:
        if Bucket not in self.buckets:
            raise FileNotFoundError("Missing bucket")

    def create_bucket(self, Bucket: str) -> None:
        self.buckets.add(Bucket)

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
        if self.fail_put:
            raise RuntimeError("MinIO write timeout")
        self.objects[(Bucket, Key)] = (Body, ContentType)

    def get_object(self, Bucket: str, Key: str) -> dict[str, object]:
        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(Key)
        data, ctype = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(data), "ContentType": ctype}


def test_alembic_migrations_and_database_health_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    cfg = AlembicConfig("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    alembic_command.upgrade(cfg, "head")

    engine = create_db_engine(db_url)
    try:
        health = check_db_health(engine)
        assert health["status"] == "healthy"
        assert health["dialect"] == "sqlite"
        assert recover_db_connection(engine) is True
    finally:
        engine.dispose()


def test_postgresql_engine_pooling_configuration() -> None:
    pg_settings = Settings(
        database_url="postgresql+psycopg2://cityscan:pw@localhost:5432/cityscan",
        db_pool_size=15,
        db_max_overflow=25,
        db_pool_timeout=20,
        db_pool_recycle=900,
    )
    engine = create_db_engine(pg_settings.database_url, settings=pg_settings)
    try:
        assert engine.dialect.name == "postgresql"
        assert engine.pool.size() == 15
    finally:
        engine.dispose()


def test_redis_broker_queue_cache_dlq_and_local_fallback() -> None:
    mock_redis = _MockRedisClient()
    settings = Settings(
        redis_enabled=True,
        redis_url="redis://localhost:6379/0",
        redis_queue_max_length=10,
        redis_cache_ttl_seconds=10,
    )
    broker = RedisBroker(settings=settings, redis_factory=lambda _u: mock_redis)
    assert broker.get_health()["mode"] == "redis"

    # Reject raw frame payloads
    try:
        broker.enqueue("detection_tasks", {"frame": [1, 2, 3]})
        raise AssertionError("Expected ValueError for raw frame payload")
    except ValueError:
        pass

    # Bounded queue evicts oldest when > max_length
    for i in range(15):
        broker.enqueue("camera_events", {"camera_id": f"cam-{i}", "max_retries": 2})
    assert broker.queue_length("camera_events") == 10
    assert broker.get_health()["dropped_tasks"] == 5

    # Retry -> dead_letter transition
    task = broker.dequeue("camera_events")
    assert task is not None
    assert broker.fail_task("camera_events", task, "transient") == "requeued"
    retried = {"camera_id": "cam-fail", "attempt": 1, "max_retries": 2}
    assert broker.fail_task("camera_events", retried, "permanent") == "dead_letter"
    assert broker.queue_length("dead_letter") == 1

    # Cache hit & disconnect fallback
    broker.set_cache("overview", {"total": 10})
    assert broker.get_cache("overview") == {"total": 10}

    mock_redis.fail_runtime = True
    broker.set_cache("local_key", {"ok": True})
    assert broker.get_health()["mode"] == "fallback_local"
    assert broker.get_cache("local_key") == {"ok": True}
    broker.close()


def test_evidence_storage_s3_and_local_fallback(tmp_path: Path) -> None:
    s3_mock = _MockS3Client()
    settings = Settings(
        evidence_dir=str(tmp_path / "evidence"),
        storage_backend="auto",
        s3_endpoint_url="http://minio:9000",
        s3_access_key="minio",
        s3_secret_key="secret",
        s3_bucket="cityscan-evidence",
        evidence_retention_days=30,
    )
    storage = EvidenceStorageService(settings=settings, s3_client_factory=lambda _s: s3_mock)
    assert storage.get_health()["mode"] == "s3"

    art = storage.save_bytes(
        camera_id="cam-01",
        filename="snap.jpg",
        data=b"jpeg-bytes",
        evidence_kind="incident_original",
        incident_id="inc-01",
    )
    assert art.storage_backend == "s3"
    assert Path(art.local_path).is_file()
    assert ("cityscan-evidence", "cam-01/snap.jpg") in s3_mock.objects

    # Read via S3 when local file removed
    Path(art.local_path).unlink()
    fetched = storage.read_evidence_bytes("cam-01/snap.jpg")
    assert fetched is not None and fetched[0] == b"jpeg-bytes"
    assert storage.read_evidence_bytes("../../.env") is None

    # Upload failure falls back cleanly to local copy and increments upload_errors
    failing_s3 = _MockS3Client(fail_put=True)
    storage_err = EvidenceStorageService(settings=settings, s3_client_factory=lambda _s: failing_s3)
    art2 = storage_err.save_bytes(
        camera_id="cam-02",
        filename="snap2.jpg",
        data=b"local-fallback-bytes",
    )
    assert art2.storage_backend == "local"
    assert storage_err.get_health()["upload_errors"] == 1
    assert Path(art2.local_path).read_bytes() == b"local-fallback-bytes"


def test_rbac_password_hashing_audit_logs_and_infra_api(tmp_path: Path) -> None:
    hashed = hash_password("MyStrongPass!99", iterations=10_000)
    assert hashed.startswith("pbkdf2_sha256$")
    assert verify_password("MyStrongPass!99", hashed) is True
    assert verify_password("wrong", hashed) is False

    db_path = tmp_path / "rbac.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        evidence_dir=str(tmp_path / "evidence"),
        uploads_dir=str(tmp_path / "uploads"),
        scale_profile="10cam",
        auto_start_monitoring=False,
        admin_username="admin",
        admin_password="admin-password-123",
        auth_secret_key="rbac-secret-key",
    )
    runtime = AppRuntime(settings=settings)
    app = create_app(settings=settings, runtime=runtime, auto_start=False)
    try:
        with TestClient(app) as client:
            admin_token = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "admin-password-123"},
            ).json()["access_token"]
            admin_headers = {"Authorization": f"Bearer {admin_token}"}

            # Admin creates a viewer user
            u_resp = client.post(
                "/api/users",
                headers=admin_headers,
                json={"username": "viewer1", "password": "viewer-pass-123", "role": "viewer"},
            )
            assert u_resp.status_code == 201
            assert u_resp.json()["role"] == "viewer"

            viewer_token = client.post(
                "/api/auth/login",
                json={"username": "viewer1", "password": "viewer-pass-123"},
            ).json()["access_token"]
            viewer_headers = {"Authorization": f"Bearer {viewer_token}"}

            # Viewer can read overview & infrastructure status, but cannot mutate cameras or users
            assert client.get("/api/overview", headers=viewer_headers).status_code == 200
            infra = client.get("/api/infrastructure/status", headers=viewer_headers)
            assert infra.status_code == 200
            assert infra.json()["database"]["status"] == "healthy"
            assert infra.json()["scale_profile"] == "10cam"

            assert client.get("/api/scale/profiles", headers=viewer_headers).status_code == 200
            assert (
                client.post(
                    "/api/cameras",
                    headers=viewer_headers,
                    json={"id": "cam-v", "name": "V", "source": "0", "location": "Loc"},
                ).status_code
                == 403
            )
            assert client.get("/api/users", headers=viewer_headers).status_code == 403

            # Admin can inspect audit trail
            audits = client.get("/api/audit-logs", headers=admin_headers)
            assert audits.status_code == 200
            actions = {a["action"] for a in audits.json()}
            assert "login_success" in actions
            assert "upsert_user" in actions
    finally:
        runtime.shutdown()


def test_scale_profiles_and_docker_configs_valid() -> None:
    assert set(SCALE_PROFILES.keys()) == {"4cam", "10cam", "25cam", "50cam", "100cam"}
    assert len(list_scale_profiles()) == 5
    applied = apply_scale_profile(Settings(), "100cam")
    assert applied.monitoring_max_workers == 32
    assert applied.inference_workers == 4
    assert applied.frame_queue_max_size == 1024

    compose_path = Path("docker-compose.yml")
    assert compose_path.is_file()
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = compose["services"]
    for required_svc in ("postgres", "redis", "minio", "mediamtx", "api", "monitoring_worker", "task_worker"):
        assert required_svc in services

    mtx = yaml.safe_load(Path("mediamtx.yml").read_text(encoding="utf-8"))
    assert mtx["rtspAddress"] == ":8554"
    assert Path("Dockerfile").is_file()
    assert Path(".dockerignore").is_file()
