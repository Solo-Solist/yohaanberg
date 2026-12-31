"""What each evening decided for each book: live.plans (P4-03).

Revision ID: 0018
Revises: 0017
"""

from __future__ import annotations

from alembic import op

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # session: the one the plan is for. problem: why there is none. volatility and var: of the
    # value of the book in that session, as shares of nav; 0 for a book without shares.
    op.execute(
        """
        CREATE TABLE live.plans (
          seq              BIGINT PRIMARY KEY,
          run_id           UUID NOT NULL,
          book             TEXT NOT NULL CHECK (book <> ''),
          paper            BOOLEAN NOT NULL,
          session          DATE NOT NULL,
          as_of            TIMESTAMPTZ NOT NULL,
          strategy_id      TEXT NOT NULL CHECK (strategy_id <> ''),
          strategy_version TEXT NOT NULL CHECK (strategy_version <> ''),
          code_git_sha     TEXT NOT NULL CHECK (code_git_sha <> ''),
          data_snapshot_id TEXT NOT NULL CHECK (data_snapshot_id <> ''),
          problem          TEXT CHECK (problem <> ''),
          kind             TEXT CHECK (kind IN ('build', 'rebalance', 'risk')),
          nav              DOUBLE PRECISION CHECK (nav > 0 AND nav < 'Infinity'),
          volatility       DOUBLE PRECISION CHECK (volatility >= 0 AND volatility < 'Infinity'),
          var              DOUBLE PRECISION CHECK (var >= 0 AND var < 'Infinity'),
          report           JSONB,
          created_at       TIMESTAMPTZ NOT NULL,
          prev_hash        BYTEA NOT NULL,
          row_hash         BYTEA NOT NULL UNIQUE,
          UNIQUE (book, session, run_id),
          CHECK (as_of <= created_at),
          CONSTRAINT plan_or_problem CHECK (
            num_nonnulls(kind, nav, volatility, var, report)
              = CASE WHEN problem IS NULL THEN 5 ELSE 0 END),
          CONSTRAINT before_the_close CHECK (
            created_at < (session + TIME '15:30') AT TIME ZONE 'Asia/Kolkata')
        )
        """
    )
    op.execute("SELECT live.protect('live.plans')")


def downgrade() -> None:
    op.execute(
        """
        DO $$ BEGIN
          IF EXISTS (SELECT FROM live.plans) THEN
            RAISE EXCEPTION 'live.plans holds rows; a downgrade would destroy the record';
          END IF;
        END $$
        """
    )
    op.execute("DROP TABLE live.plans")
