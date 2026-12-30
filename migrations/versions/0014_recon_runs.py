"""Comparisons of the book with the broker: live.recon_runs (P4-08).

Revision ID: 0014
Revises: 0013
"""

from __future__ import annotations

from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # held: what the broker says is in the account, by trading symbol. NULL: the trader
    # compared by hand and says so in the note.
    op.execute(
        """
        CREATE TABLE live.recon_runs (
          seq         BIGINT PRIMARY KEY,
          book        TEXT NOT NULL CHECK (book <> ''),
          held        JSONB,
          differences JSONB NOT NULL,
          note        TEXT NOT NULL,
          created_at  TIMESTAMPTZ NOT NULL,
          prev_hash   BYTEA NOT NULL,
          row_hash    BYTEA NOT NULL UNIQUE,
          CHECK ((held IS NULL) = (note <> '')),
          CHECK (held IS NOT NULL OR differences = '[]')
        )
        """
    )
    op.execute("SELECT live.protect('live.recon_runs')")


def downgrade() -> None:
    op.execute(
        """
        DO $$ BEGIN
          IF EXISTS (SELECT FROM live.recon_runs) THEN
            RAISE EXCEPTION 'live.recon_runs holds rows; a downgrade would destroy the record';
          END IF;
        END $$
        """
    )
    op.execute("DROP TABLE live.recon_runs")
