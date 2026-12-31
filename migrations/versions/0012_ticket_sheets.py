"""The tickets that were given to the trader: live.ticket_sheets (P4-06).

Revision ID: 0012
Revises: 0011
"""

from __future__ import annotations

from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A sheet is one row. The next number for the same session takes its place.
    op.execute(
        """
        CREATE TABLE live.ticket_sheets (
          seq              BIGINT PRIMARY KEY,
          book             TEXT NOT NULL CHECK (book <> ''),
          session          DATE NOT NULL,
          number           INTEGER NOT NULL CHECK (number > 0),
          run_id           UUID NOT NULL,
          code_git_sha     TEXT NOT NULL CHECK (code_git_sha <> ''),
          data_snapshot_id TEXT NOT NULL CHECK (data_snapshot_id <> ''),
          made_at          TIMESTAMPTZ NOT NULL,
          tickets          JSONB NOT NULL,
          left_out         JSONB NOT NULL,
          done             DOUBLE PRECISION NOT NULL,
          created_at       TIMESTAMPTZ NOT NULL,
          prev_hash        BYTEA NOT NULL,
          row_hash         BYTEA NOT NULL UNIQUE,
          UNIQUE (book, session, number),
          CONSTRAINT before_the_close CHECK (
            created_at < (session + TIME '15:30') AT TIME ZONE 'Asia/Kolkata')
        )
        """
    )
    op.execute("SELECT live.protect('live.ticket_sheets')")
    op.execute(
        """
        CREATE VIEW live.tickets AS
        SELECT format('%s-%s-%s-%s', s.book, to_char(s.session, 'YYYYMMDD'), s.number,
                      lpad(t.rank::text, 2, '0')) AS ticket_id,
               s.book, s.session, s.number, s.run_id, s.created_at AS given_at,
               NOT EXISTS (SELECT FROM live.ticket_sheets AS later
                            WHERE (later.book, later.session) = (s.book, s.session)
                              AND later.number > s.number) AS current,
               t.instrument ->> 'symbol' AS symbol, t.*
          FROM live.ticket_sheets AS s, jsonb_to_recordset(s.tickets) AS t (
            rank int, instrument jsonb, side text, quantity bigint, orders jsonb,
            "limit" numeric, low numeric, high numeric, urgency text, opens boolean,
            before float8, after float8, cost_inr float8, reason text)
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DO $$ BEGIN
          IF EXISTS (SELECT FROM live.ticket_sheets) THEN
            RAISE EXCEPTION 'live.ticket_sheets holds rows; a downgrade would destroy the record';
          END IF;
        END $$
        """
    )
    op.execute("DROP VIEW live.tickets")
    op.execute("DROP TABLE live.ticket_sheets")
