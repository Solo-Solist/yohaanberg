"""The book compared with the broker (README R21, spec 11 s4.6; ticket P4-08).

``compare`` puts today's trades of the account on record, as ``import_trades`` does, and then
names what does not fit. Quantities must agree exactly. Every comparison goes on record, and
``obstacles`` (``bt/live/tickets.py``) holds back new tickets until the last one is clean.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Literal

from psycopg.types.json import Jsonb

from bt.common.numbers import grouped
from bt.live.broker import Ask, held, trades_of_today
from bt.live.chain import Connection
from bt.live.executions import import_trades

Kind = Literal["external", "typed", "position"]
ACTIONS: dict[Kind, str] = {
    "external": "take it into the book (trades adopt), or find out where it comes from",
    "typed": "correct what was typed (trades take-back, fill), or compare again later",
    "position": "enter the corporate action (trades adjust), or read in the tradebook of the "
    "day that is missing (trades import --file)",
}


@dataclass(frozen=True)
class Difference:
    """``external``: a trade of today that has no ticket and is not in the book. ``typed``: a
    ticket for which more was typed than the account traded. ``position``: what does not come
    from today. Quantities are negative for sales and short positions."""

    kind: Kind
    symbol: str
    book: int
    broker: int
    ref: str = ""  # the trade or the ticket

    def __str__(self) -> str:
        where = f" ({self.ref})" if self.ref else ""
        here, there = grouped(self.book), grouped(self.broker)
        return f"{self.kind} {self.symbol}: {here} here, {there} there{where}"


def _record(
    conn: Connection,
    book: str,
    held: dict[str, int] | None,
    differences: list[Difference],
    note: str = "",
) -> None:
    cells = Jsonb([asdict(difference) for difference in differences])
    conn.execute(
        "INSERT INTO live.recon_runs (book, held, differences, note) VALUES (%s, %s, %s, %s)",
        [book, None if held is None else Jsonb(held), cells, note],
    )


def compare(conn: Connection, book: str, today: dt.date, ask: Ask) -> list[Difference]:
    """Compare the book with the account of its broker, and put the result on record."""
    trades = trades_of_today(ask("trades"))
    account = held(ask("holdings"), ask("positions"))
    done = import_trades(conn, book, trades)
    found = [
        Difference("external", trade.symbol, 0, trade.signed, trade.ref or "")
        for trade in (*done.no_ticket, *done.taken_back)
    ]
    # Trades of today are judged one by one, so that each mistake is named once. The
    # positions then have to agree on what was there before and the trades of the account.
    query = """
        SELECT ticket_id, symbol,
               sum(CASE side WHEN 'BUY' THEN quantity ELSE -quantity END)::bigint,
               source = 'typed' AND (traded_at AT TIME ZONE 'Asia/Kolkata')::date = %s AS typed
          FROM live.trades WHERE book = %s AND (trade_ref IS NULL OR trade_ref <> ALL (%s))
         GROUP BY ticket_id, symbol, typed ORDER BY ticket_id
    """
    expected = Counter[str]()
    for ticket_id, symbol, quantity, typed in conn.execute(
        query, [today, book, [trade.ref for trade in trades]]
    ).fetchall():
        if typed:
            _, traded = done.fewer.get(ticket_id, (0, 0))
            traded = traded if quantity > 0 else -traded
            found.append(Difference("typed", symbol, quantity, traded, ticket_id))
        else:
            expected[symbol] += quantity
    for trade in trades:
        expected[trade.symbol] += trade.signed
    for symbol in sorted(expected.keys() | account.keys()):
        if expected[symbol] != account.get(symbol, 0):
            found.append(Difference("position", symbol, expected[symbol], account.get(symbol, 0)))
    _record(conn, book, account, found)
    return found


def by_hand(conn: Connection, book: str, note: str) -> None:
    """The trader has compared the two and says that they agree, or why they need not."""
    _record(conn, book, None, [], note)
