"""Database backup utility supporting SQLite online backups and PostgreSQL pg_dump."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings


def backup_sqlite(db_path: Path, output_dir: Path) -> Path:
    """Create a transactionally consistent SQLite backup using sqlite3.backup()."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found at {db_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = output_dir / f"cityscan_sqlite_{stamp}.db"
    src_conn = sqlite3.connect(str(db_path))
    dst_conn = sqlite3.connect(str(dest))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dest


def backup_postgres(database_url: str, output_dir: Path) -> Path:
    """Invoke pg_dump for PostgreSQL backups when pg_dump is installed on PATH."""
    pg_dump = shutil.which("pg_dump")
    if not pg_dump:
        raise RuntimeError("pg_dump is not installed on PATH; install PostgreSQL client tools.")
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = output_dir / f"cityscan_pg_{stamp}.sql"
    clean_url = database_url.replace("+psycopg2", "")
    proc = subprocess.run(
        [pg_dump, "--dbname", clean_url, "--file", str(dest)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pg_dump failed: {proc.stderr.strip()}")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Back up CityScan AI database safely.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "backups"),
        help="Destination folder for database backup files.",
    )
    args = parser.parse_args()

    settings = get_settings()
    out_dir = Path(args.output_dir)
    if settings.database_url.startswith("sqlite:///"):
        raw = settings.database_url.removeprefix("sqlite:///")
        dest = backup_sqlite(Path(raw), out_dir)
    else:
        dest = backup_postgres(settings.database_url, out_dir)
    print(f"Backup created: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
