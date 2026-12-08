"""Data releases: ops.release and ops.release_file (P1-19).

Revision ID: 0008
Revises: 0007
"""

from __future__ import annotations

from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # DDL as spec 02 s5.1. Addition: manifest_sha256, the hash of the release manifest
    # stored in the lake, which is what a reader verifies. created_at is the release's
    # system-time cutoff for reference data (spec 02 s10).
    op.execute(
        """
        CREATE TABLE ops.release (
          release_id      BIGSERIAL PRIMARY KEY,
          created_at      TIMESTAMPTZ NOT NULL,
          kind            TEXT NOT NULL CHECK (kind IN ('daily','weekly','adhoc')),
          code_sha        TEXT NOT NULL CHECK (code_sha <> ''),
          parent_id       BIGINT REFERENCES ops.release,
          notes           TEXT,
          manifest_sha256 CHAR(64) NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE TABLE ops.release_file (
          release_id BIGINT NOT NULL REFERENCES ops.release,
          dataset    TEXT NOT NULL,
          path       TEXT NOT NULL,
          sha256     CHAR(64) NOT NULL,
          row_count  BIGINT NOT NULL CHECK (row_count >= 0),
          min_date   DATE,
          max_date   DATE,
          PRIMARY KEY (release_id, dataset, path)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE ops.release_file")
    op.execute("DROP TABLE ops.release")
