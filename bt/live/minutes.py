"""What the watch saw each minute, for the screens (ticket P4-10).

It is not part of the record: the rows are not chained and go after a month.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from psycopg.types.json import Jsonb

from bt.live.alarms import Alarm, Reading
from bt.live.broker import Quote
from bt.live.chain import Connection
from bt.live.nav import Worth

KEPT = dt.timedelta(days=31)


@dataclass(frozen=True)
class View:
    """The book as one run has seen it."""

    worth: Worth
    prices: Mapping[str, Quote]
    readings: Sequence[Reading]
    alarms: Sequence[Alarm]  # what is reached at that moment, whether it was told before or not


def remember(conn: Connection, book: str, now: dt.datetime, view: View) -> None:
    worth = view.worth
    positions = {
        symbol: {
            "quantity": worth.held.get(symbol, 0),
            "mark": worth.marks.get(symbol),
            "today": made,
        }
        for symbol, made in worth.change.items()
    }
    prices = {
        name: {"price": str(q.price), "close": str(q.close), "at": q.at.isoformat()}
        for name, q in view.prices.items()
    }
    cells = (positions, prices, [*map(asdict, view.readings)], [*map(asdict, view.alarms)])
    conn.execute(
        "INSERT INTO live.minutes "
        "(book, at, nav, today, drawdown, positions, prices, readings, alarms) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
        [book, now, worth.nav, worth.today, worth.drawdown, *map(Jsonb, cells)],
    )
    conn.execute("DELETE FROM live.minutes WHERE book = %s AND at < %s", [book, now - KEPT])
