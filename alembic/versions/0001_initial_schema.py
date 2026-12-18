"""Initial CityScan AI schema covering all production tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-18 05:30:00
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import inspect

from app.database import models  # noqa: F401
from app.database.session import Base

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    existing = set(inspector.get_table_names())
    # Create any missing tables idempotently so existing SQLite DBs never lose records
    for table in Base.metadata.sorted_tables:
        if table.name not in existing:
            table.create(bind=bind, checkfirst=True)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind, checkfirst=True)
