"""Add assigned_to column on incidents for operational assignment tracking.

Revision ID: 0002_incident_assignment
Revises: 0001_initial_schema
Create Date: 2026-12-18 05:45:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0002_incident_assignment"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    if "incidents" not in set(inspector.get_table_names()):
        return
    cols = {col["name"] for col in inspector.get_columns("incidents")}
    if "assigned_to" not in cols:
        op.add_column("incidents", sa.Column("assigned_to", sa.String(length=120), nullable=True))
        op.create_index("ix_incidents_assigned_to", "incidents", ["assigned_to"], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    if "incidents" not in set(inspector.get_table_names()):
        return
    cols = {col["name"] for col in inspector.get_columns("incidents")}
    if "assigned_to" in cols:
        op.drop_index("ix_incidents_assigned_to", table_name="incidents")
        op.drop_column("incidents", "assigned_to")
