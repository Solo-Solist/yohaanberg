"""The nightly copies of the database: ops.backup, ops.row_counts (P4-15).

Revision ID: 0020
Revises: 0019
"""

from __future__ import annotations

from alembic import op

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # One row for each try, written by docker/backup/backup.sh. ended_at: when the copy was
    # complete, before it was read back. rows: of each table at that time. same_disk: the copy
    # is on the disk of the database, and both are gone when that one breaks.
    op.execute(
        """
        CREATE TABLE ops.backup (
          id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
          started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          ended_at   TIMESTAMPTZ,
          same_disk  BOOLEAN NOT NULL,
          bytes      BIGINT,
          rows       JSONB,
          problem    TEXT CHECK (problem <> ''),
          CHECK ((ended_at IS NULL) = (rows IS NULL) AND (ended_at IS NULL) = (bytes IS NULL))
        )
        """
    )
    op.execute(
        """
        CREATE FUNCTION ops.row_counts() RETURNS JSONB LANGUAGE sql STABLE AS $$
          SELECT jsonb_object_agg(
            schemaname || '.' || tablename,
            (xpath('/row/n/text()', query_to_xml(
              format('SELECT count(*) AS n FROM %I.%I', schemaname, tablename), false, true, ''
            )))[1]::text::bigint)
          FROM pg_tables WHERE schemaname NOT IN ('pg_catalog', 'information_schema')
        $$
        """
    )


def downgrade() -> None:
    op.execute("DROP FUNCTION ops.row_counts()")
    op.execute("DROP TABLE ops.backup")
