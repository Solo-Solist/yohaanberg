"""Data-quality results and the revision log: ops.dq_result, ops.revision_log (P1-18).

Revision ID: 0009
Revises: 0008
"""

from __future__ import annotations

from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Columns as spec 02 s8. Additions: n_checked (a rule that judged nothing is not a
    # pass), note, and run_at. release_id is null for a run that blocked the release.
    op.execute(
        """
        CREATE TABLE ops.dq_result (
          result_id     BIGSERIAL PRIMARY KEY,
          run_at        TIMESTAMPTZ NOT NULL,
          check_id      TEXT NOT NULL CHECK (check_id <> ''),
          dataset       TEXT NOT NULL CHECK (dataset <> ''),
          business_date DATE,
          severity      TEXT NOT NULL CHECK (severity IN ('BLOCK','WARN','INFO')),
          n_fail        BIGINT NOT NULL CHECK (n_fail >= 0),
          n_checked     BIGINT NOT NULL CHECK (n_checked >= 0),
          sample_json   JSONB NOT NULL DEFAULT '[]',
          note          TEXT,
          release_id    BIGINT REFERENCES ops.release
        )
        """
    )
    op.execute("CREATE INDEX dq_result_by_date ON ops.dq_result (business_date, check_id)")
    op.execute("CREATE INDEX dq_result_failed ON ops.dq_result (run_at) WHERE n_fail > 0")
    # A row the source changed after it was published (spec 02 s6.1). The old value stays
    # readable through the earlier release; this table says that it changed and where.
    op.execute(
        """
        CREATE TABLE ops.revision_log (
          revision_id BIGSERIAL PRIMARY KEY,
          logged_at   TIMESTAMPTZ NOT NULL,
          dataset     TEXT NOT NULL CHECK (dataset <> ''),
          row_key     JSONB NOT NULL,
          columns     TEXT[] NOT NULL CHECK (cardinality(columns) > 0),
          release_id  BIGINT NOT NULL REFERENCES ops.release,
          note        TEXT
        )
        """
    )
    op.execute("CREATE INDEX revision_log_by_release ON ops.revision_log (release_id)")


def downgrade() -> None:
    op.execute("DROP TABLE ops.revision_log")
    op.execute("DROP TABLE ops.dq_result")
