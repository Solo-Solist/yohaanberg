"""What the schedule has started, and when it was last alive: ops.job_run, ops.heartbeat
(P4-13).

Revision ID: 0019
Revises: 0018
"""

from __future__ import annotations

from alembic import op

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # One row for each job of a day, with its last try. code: 0 done, 1 the job has said what
    # is wrong, 3 it waits, anything else it broke off; null while it runs. told_at: when
    # somebody was last told that it is not done.
    op.execute(
        """
        CREATE TABLE ops.job_run (
          day        DATE NOT NULL,
          job        TEXT NOT NULL CHECK (job <> ''),
          tries      INT NOT NULL CHECK (tries >= 0),
          started_at TIMESTAMPTZ,
          ended_at   TIMESTAMPTZ,
          code       INT,
          said       TEXT NOT NULL,
          told_at    TIMESTAMPTZ,
          PRIMARY KEY (day, job),
          CHECK ((tries = 0) = (started_at IS NULL)),
          CHECK ((ended_at IS NULL) = (code IS NULL))
        )
        """
    )
    op.execute(
        """
        CREATE TABLE ops.heartbeat (
          name TEXT PRIMARY KEY CHECK (name <> ''),
          at   TIMESTAMPTZ NOT NULL
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE ops.heartbeat")
    op.execute("DROP TABLE ops.job_run")
