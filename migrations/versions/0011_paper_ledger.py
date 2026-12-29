"""The paper ledger: live.paper_nav_daily and live.paper_decisions (P4-04).

Revision ID: 0011
Revises: 0010
"""

from __future__ import annotations

from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # One evening step of one book is one row, so a step is written whole or not at all.
    op.execute(
        """
        CREATE TABLE live.paper_nav_daily (
          seq              BIGINT PRIMARY KEY,
          book             TEXT NOT NULL CHECK (book <> ''),
          session          DATE NOT NULL,
          code_git_sha     TEXT NOT NULL CHECK (code_git_sha <> ''),
          data_snapshot_id TEXT NOT NULL CHECK (data_snapshot_id <> ''),
          settings         JSONB NOT NULL,
          nav              DOUBLE PRECISION NOT NULL CHECK (nav > 0 AND nav < 'Infinity'),
          free             NUMERIC NOT NULL,
          blocked          NUMERIC NOT NULL,
          unsettled        NUMERIC NOT NULL,
          costs            NUMERIC NOT NULL,
          slip             NUMERIC NOT NULL,
          stale            JSONB NOT NULL,
          fills            JSONB NOT NULL,
          actions          JSONB NOT NULL,
          payouts          JSONB NOT NULL,
          state            JSONB NOT NULL,
          created_at       TIMESTAMPTZ NOT NULL,
          prev_hash        BYTEA NOT NULL,
          row_hash         BYTEA NOT NULL UNIQUE,
          UNIQUE (book, session)
        )
        """
    )
    # A decision counts only when it was on record before the pre-open session (09:00 IST)
    # of the first day on which its orders can fill.
    op.execute(
        """
        CREATE TABLE live.paper_decisions (
          seq              BIGINT PRIMARY KEY,
          book             TEXT NOT NULL CHECK (book <> ''),
          session          DATE NOT NULL,
          eligible_from    DATE NOT NULL CHECK (eligible_from > session),
          run_id           UUID NOT NULL,
          code_git_sha     TEXT NOT NULL CHECK (code_git_sha <> ''),
          data_snapshot_id TEXT NOT NULL CHECK (data_snapshot_id <> ''),
          target           JSONB NOT NULL,
          orders           JSONB NOT NULL,
          created_at       TIMESTAMPTZ NOT NULL,
          prev_hash        BYTEA NOT NULL,
          row_hash         BYTEA NOT NULL UNIQUE,
          UNIQUE (book, session),
          CONSTRAINT before_the_open CHECK (
            created_at < (eligible_from + TIME '09:00') AT TIME ZONE 'Asia/Kolkata')
        )
        """
    )
    op.execute("SELECT live.protect('live.paper_nav_daily')")
    op.execute("SELECT live.protect('live.paper_decisions')")
    # The other tables of spec 11 s4.3.
    op.execute(
        """
        CREATE VIEW live.paper_orders AS
        SELECT d.book, d.run_id, d.session AS decided_on, d.eligible_from, o.*
          FROM live.paper_decisions AS d, jsonb_to_recordset(d.orders) AS o (
            order_id text, security_id bigint, side text, quantity bigint, style text,
            max_participation float8, carry_remainder boolean)
        """
    )
    op.execute(
        """
        CREATE VIEW live.paper_fills AS
        SELECT n.book, n.session, f.*
          FROM live.paper_nav_daily AS n, jsonb_to_recordset(n.fills) AS f (
            order_id text, decided_on date, security_id bigint, side text, quantity bigint,
            price numeric, reference_price numeric, impact_bps float8, style text, costs jsonb)
        """
    )
    op.execute(
        """
        CREATE VIEW live.paper_positions AS
        SELECT n.book, n.session, p.key::bigint AS security_id, p.value::bigint AS quantity,
               (n.state -> 'marks' ->> p.key)::numeric AS close
          FROM live.paper_nav_daily AS n,
               jsonb_each_text(n.state -> 'ledger' -> 'positions') AS p
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DO $$ BEGIN
          IF EXISTS (SELECT FROM live.paper_nav_daily) THEN
            RAISE EXCEPTION 'live.paper_nav_daily holds rows; a downgrade would destroy the record';
          END IF;
        END $$
        """
    )
    op.execute("DROP VIEW live.paper_orders, live.paper_fills, live.paper_positions")
    op.execute("DROP TABLE live.paper_decisions, live.paper_nav_daily")
