"""Messages that wait until they can go out: ops.unsent (P4-13).

Revision ID: 0021
Revises: 0020
"""

from __future__ import annotations

from alembic import op

revision: str = "0021"
down_revision: str | None = "0020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Only those that a job says once, because its next start finds nothing to do
    # (bt/live/messages.py). at: when it was to go out first.
    op.execute(
        """
        CREATE TABLE ops.unsent (
          key      TEXT PRIMARY KEY CHECK (key <> ''),
          source   TEXT NOT NULL,
          severity TEXT NOT NULL,
          title    TEXT NOT NULL,
          body     TEXT NOT NULL,
          at       TIMESTAMPTZ NOT NULL
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE ops.unsent")
