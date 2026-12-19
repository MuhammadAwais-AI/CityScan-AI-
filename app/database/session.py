"""SQLAlchemy database engine, pooling, health checks, and session management."""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import Settings, get_settings

logger = logging.getLogger("cityscan.database.session")


class Base(DeclarativeBase):
    """Base declarative class for all SQLAlchemy ORM models."""


def create_db_engine(
    database_url: str | None = None,
    settings: Settings | None = None,
) -> Engine:
    """Create a configured SQLAlchemy engine for PostgreSQL or SQLite fallback."""
    cfg = settings or get_settings()
    url = database_url or cfg.database_url
    connect_args: dict[str, object] = {}
    engine_kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": True}

    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        if url.startswith("sqlite:///") and not url.endswith(":memory:"):
            db_file = Path(url.removeprefix("sqlite:///"))
            db_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        # Production connection pooling for PostgreSQL / RDBMS
        engine_kwargs.update(
            {
                "pool_size": cfg.db_pool_size,
                "max_overflow": cfg.db_max_overflow,
                "pool_timeout": cfg.db_pool_timeout,
                "pool_recycle": cfg.db_pool_recycle,
            }
        )

    engine = create_engine(url, connect_args=connect_args, **engine_kwargs)

    if url.startswith("sqlite"):
        is_memory = url.endswith(":memory:")

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy sessionmaker bound to the provided engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _ensure_sqlite_schema_upgrades(engine: Engine) -> None:
    """Safely add new columns to existing SQLite tables without breaking user data."""
    if not str(engine.url).startswith("sqlite"):
        return

    camera_migrations = (
        ("camera_group", "VARCHAR(64) NOT NULL DEFAULT 'default'"),
        ("target_fps", "FLOAT NOT NULL DEFAULT 1.0"),
        ("sampling_interval_seconds", "FLOAT NOT NULL DEFAULT 5.0"),
        ("frame_width", "INTEGER NOT NULL DEFAULT 640"),
        ("frame_height", "INTEGER NOT NULL DEFAULT 480"),
        ("ingestion_backend", "VARCHAR(32) NOT NULL DEFAULT 'opencv'"),
    )
    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(cameras)")).fetchall()
        existing_cols = {row[1] for row in rows}
        for col_name, col_ddl in camera_migrations:
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE cameras ADD COLUMN {col_name} {col_ddl}"))

        inc_rows = conn.execute(text("PRAGMA table_info(incidents)")).fetchall()
        inc_cols = {row[1] for row in inc_rows}
        incident_migrations = (
            ("assigned_to", "VARCHAR(120)"),
            ("department_id", "VARCHAR(64)"),
            ("team_id", "VARCHAR(64)"),
            ("detection_class", "VARCHAR(64)"),
            ("affected_area_pct", "FLOAT"),
            ("rejection_reason", "TEXT"),
        )
        for col_name, col_ddl in incident_migrations:
            if col_name not in inc_cols:
                conn.execute(text(f"ALTER TABLE incidents ADD COLUMN {col_name} {col_ddl}"))

        ver_rows = conn.execute(text("PRAGMA table_info(verifications)")).fetchall()
        ver_cols = {row[1] for row in ver_rows}
        ver_migrations = (
            ("evidence_source", "VARCHAR(64) NOT NULL DEFAULT 'camera'"),
            ("original_detection_count", "INTEGER"),
            ("new_detection_count", "INTEGER"),
            ("comparison_result", "VARCHAR(64)"),
        )
        for col_name, col_ddl in ver_migrations:
            if col_name not in ver_cols:
                conn.execute(text(f"ALTER TABLE verifications ADD COLUMN {col_name} {col_ddl}"))

        notif_rows = conn.execute(text("PRAGMA table_info(notifications)")).fetchall()
        notif_cols = {row[1] for row in notif_rows}
        if "is_read" not in notif_cols:
            conn.execute(text("ALTER TABLE notifications ADD COLUMN is_read BOOLEAN NOT NULL DEFAULT 0"))
        if "read_at" not in notif_cols:
            conn.execute(text("ALTER TABLE notifications ADD COLUMN read_at DATETIME"))

        user_rows = conn.execute(text("PRAGMA table_info(users)")).fetchall()
        user_cols = {row[1] for row in user_rows}
        if "department_id" not in user_cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN department_id VARCHAR(64)"))


def init_db(engine: Engine | None = None) -> Engine:
    """Create all database tables if they do not exist and apply safe column upgrades."""
    import app.database.models  # noqa: F401

    target_engine = engine or create_db_engine()
    Base.metadata.create_all(bind=target_engine)
    _ensure_sqlite_schema_upgrades(target_engine)
    return target_engine


def check_db_health(engine: Engine) -> dict[str, Any]:
    """Execute a lightweight connectivity probe and report dialect/pool status."""
    t0 = time.perf_counter()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pool_info: dict[str, Any] = {}
        pool = getattr(engine, "pool", None)
        if pool is not None and hasattr(pool, "size"):
            try:
                pool_info = {
                    "size": pool.size(),
                    "checked_in": pool.checkedin(),
                    "checked_out": pool.checkedout(),
                    "overflow": pool.overflow(),
                }
            except Exception:
                pool_info = {}
        return {
            "status": "healthy",
            "dialect": engine.dialect.name,
            "latency_ms": latency_ms,
            "pool": pool_info,
        }
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        return {
            "status": "unhealthy",
            "dialect": engine.dialect.name,
            "error": str(exc),
        }


def recover_db_connection(engine: Engine, retries: int = 3, delay_seconds: float = 0.5) -> bool:
    """Recycle stale pooled connections and verify database reachability."""
    for attempt in range(1, max(1, retries) + 1):
        try:
            engine.dispose()
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Database connection recovered on attempt %d.", attempt)
            return True
        except Exception as exc:
            logger.warning("Database recovery attempt %d/%d failed: %s", attempt, retries, exc)
            if attempt < retries and delay_seconds > 0:
                time.sleep(delay_seconds)
    return False


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Provide a transactional scope around a series of database operations."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
