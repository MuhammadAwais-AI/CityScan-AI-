"""Initialize the CityScan AI SQLite database schema and default configuration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings, get_settings
from app.database.session import create_db_engine, create_session_factory, init_db
from app.logging_config import setup_logging
from app.services.notification_service import NotificationService


def initialize_database(database_url: str | None = None) -> str:
    """Create tables and seed default notification config row; return resolved database URL."""
    settings: Settings = get_settings()
    if database_url:
        settings = settings.model_copy(update={"database_url": database_url})
    settings.ensure_directories()
    setup_logging(settings.log_level)

    engine = init_db(create_db_engine(settings.database_url))
    session_factory = create_session_factory(engine)
    try:
        NotificationService(session_factory=session_factory, settings=settings)
    finally:
        engine.dispose()
    return settings.database_url


def main() -> int:
    parser = argparse.ArgumentParser(description="Initialize CityScan AI SQLite database.")
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Optional SQLAlchemy database URL override.",
    )
    args = parser.parse_args()
    resolved = initialize_database(args.database_url)
    print(f"Database initialized successfully: {resolved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
