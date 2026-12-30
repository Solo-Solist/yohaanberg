"""Alarms and what a live book is worth: live.money, live.nav_daily, live.alarms (P4-09).

Revision ID: 0015
Revises: 0014
"""

from __future__ import annotations

from alembic import op

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels = None
depends_on = None

LOGS = ("live.money", "live.nav_daily", "live.alarms")


def upgrade() -> None:
    # capital: paid in or taken out. income: dividends, interest, and what corrects the
    # estimate of the charges.
    op.execute(
        """
        CREATE TABLE live.money (
          seq        BIGINT PRIMARY KEY,
          book       TEXT NOT NULL CHECK (book <> ''),
          kind       TEXT NOT NULL CHECK (kind IN ('capital', 'income')),
          amount     NUMERIC NOT NULL CHECK (amount <> 0 AND abs(amount) < 'Infinity'),
          note       TEXT NOT NULL CHECK (note <> ''),
          created_at TIMESTAMPTZ NOT NULL,
          prev_hash  BYTEA NOT NULL,
          row_hash   BYTEA NOT NULL UNIQUE
        )
        """
    )
    # After the close. pnl: made since the row before, after charges. marks: value of one
    # share held, by symbol. volatility and var: of one day, for the next session, as shares
    # of NAV; NULL when there was no risk report.
    op.execute(
        """
        CREATE TABLE live.nav_daily (
          seq        BIGINT PRIMARY KEY,
          book       TEXT NOT NULL CHECK (book <> ''),
          session    DATE NOT NULL,
          nav        DOUBLE PRECISION NOT NULL CHECK (abs(nav) < 'Infinity'),
          pnl        DOUBLE PRECISION NOT NULL CHECK (nav - pnl > 0 AND nav - pnl < 'Infinity'),
          marks      JSONB NOT NULL,
          volatility DOUBLE PRECISION CHECK (volatility > 0 AND volatility < 'Infinity'),
          var        DOUBLE PRECISION CHECK (var > 0 AND var < 'Infinity'),
          created_at TIMESTAMPTZ NOT NULL,
          prev_hash  BYTEA NOT NULL,
          row_hash   BYTEA NOT NULL UNIQUE,
          UNIQUE (book, session),
          CONSTRAINT after_the_close CHECK (
            created_at >= (session + TIME '15:30') AT TIME ZONE 'Asia/Kolkata')
        )
        """
    )
    # told: the message went out. goal: the positions to come down to, by symbol.
    op.execute(
        """
        CREATE TABLE live.alarms (
          seq        BIGINT PRIMARY KEY,
          book       TEXT NOT NULL CHECK (book <> ''),
          level      TEXT NOT NULL
            CHECK (level IN ('K0', 'K1', 'K2', 'K3', 'K4', 'K5', 'resume')),
          measure    TEXT NOT NULL CHECK (measure <> ''),
          detail     TEXT NOT NULL CHECK (detail <> ''),
          stops      BOOLEAN NOT NULL,
          told       BOOLEAN NOT NULL,
          goal       JSONB,
          created_at TIMESTAMPTZ NOT NULL,
          prev_hash  BYTEA NOT NULL,
          row_hash   BYTEA NOT NULL UNIQUE,
          CHECK (NOT stops OR level <> 'resume')
        )
        """
    )
    for log in LOGS:
        op.execute(f"SELECT live.protect('{log}')")
    # A stop holds until the trader writes why the book goes on.
    op.execute(
        """
        CREATE VIEW live.stops AS
        SELECT seq, book, level, measure, detail, goal, created_at
          FROM live.alarms AS a
         WHERE stops AND NOT EXISTS (
           SELECT FROM live.alarms AS r
            WHERE r.book = a.book AND r.level = 'resume' AND r.seq > a.seq)
        """
    )


def downgrade() -> None:
    for log in LOGS:
        op.execute(
            f"""
            DO $$ BEGIN
              IF EXISTS (SELECT FROM {log}) THEN
                RAISE EXCEPTION '{log} holds rows; a downgrade would destroy the record';
              END IF;
            END $$
            """
        )
    op.execute("DROP VIEW live.stops")
    op.execute("DROP TABLE live.money, live.nav_daily, live.alarms")
