"""What the watch saw each minute: live.minutes (P4-10).

Revision ID: 0016
Revises: 0015
"""

from __future__ import annotations

from alembic import op

revision: str = "0016"
down_revision: str | None = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # For the screens and to judge a fill by the price of that minute. It is not part of the
    # record: it is not chained, and rows are deleted after a month.
    # today: rupees made since yesterday's close. positions: by symbol the number held, the
    # value of one and the rupees made today. prices: by name, also of tickets and indices.
    # readings: each measure and its levels. alarms: those reached at that moment.
    op.execute(
        """
        CREATE TABLE live.minutes (
          book      TEXT NOT NULL CHECK (book <> ''),
          at        TIMESTAMPTZ NOT NULL,
          nav       DOUBLE PRECISION NOT NULL,
          today     DOUBLE PRECISION NOT NULL,
          drawdown  DOUBLE PRECISION NOT NULL,
          positions JSONB NOT NULL,
          prices    JSONB NOT NULL,
          readings  JSONB NOT NULL,
          alarms    JSONB NOT NULL,
          PRIMARY KEY (book, at)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE live.minutes")
