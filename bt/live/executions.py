"""What was done with the tickets (README R21; ticket P4-07).

The trader types what was filled, or Zerodha's tradebook is read in, and gives a reason for
every ticket that is not traded in full. From that the view ``live.ticket_results`` works
out what became of each ticket, and ``live.positions`` what is held. Nothing is changed
afterwards: a wrong row is taken back by another.
"""

from __future__ import annotations

import csv
import datetime as dt
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from io import StringIO
from typing import Literal

from bt.common.errors import BTError
from bt.common.rules.models import Side
from bt.common.timeutil import IST, ist_date, ist_datetime
from bt.live.chain import Connection

Source = Literal["typed", "tradebook", "adopted"]
REPLACED = "replaced by the broker's trades"


class ExecutionError(BTError):
    """What the trader or the broker's file says does not fit the record."""


@dataclass(frozen=True)
class Trade:
    symbol: str
    side: Side
    quantity: int
    price: Decimal
    traded_at: dt.datetime
    ref: str | None = None  # exchange, date and number of the trade there

    @property
    def signed(self) -> int:
        return self.quantity if self.side is Side.BUY else -self.quantity


@dataclass(frozen=True)
class Imported:
    recorded: int
    known: int  # on record before
    no_ticket: tuple[Trade, ...]  # not recorded: see ``adopt``
    taken_back: tuple[Trade, ...]  # not recorded again
    fewer: Mapping[str, tuple[int, int]]  # not recorded: shares typed and traded, by ticket


# ----------------------------------------------------------------------- typed by the trader


def _write(
    conn: Connection,
    book: str,
    ticket_id: str | None,
    trades: Iterable[Trade],
    source: Source,
    note: str = "",
) -> None:
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO live.fills (book, ticket_id, symbol, side, quantity, price, traded_at,
                                    source, trade_ref, note)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (book, ticket_id, t.symbol, t.side, t.quantity, t.price, t.traded_at, source,
                 t.ref, note)
                for t in trades
            ],
        )  # fmt: skip


def log_fill(
    conn: Connection, ticket_id: str, quantity: int, price: Decimal, time: dt.time
) -> None:
    """A ticket was traded, all of it or a part. ``price``: the average of this part."""
    row = conn.execute(
        "SELECT book, symbol, side, session, given_at FROM live.tickets WHERE ticket_id = %s",
        [ticket_id],
    ).fetchone()
    if row is None:
        raise ExecutionError(f"there is no ticket {ticket_id}")
    book, symbol, side, session, given_at = row
    traded_at = ist_datetime(session, time)
    if traded_at < given_at:
        raise ExecutionError(f"{ticket_id} was given out after {time:%H:%M}")
    _write(conn, book, ticket_id, [Trade(symbol, Side(side), quantity, price, traded_at)], "typed")


def override(conn: Connection, ticket_id: str, reason: str) -> None:
    """The trader does not trade the ticket, or not the rest of it."""
    done = conn.execute(
        "INSERT INTO live.overrides (ticket_id, reason) "
        "SELECT ticket_id, %s FROM live.tickets WHERE ticket_id = %s",
        [reason, ticket_id],
    )
    if not done.rowcount:
        raise ExecutionError(f"there is no ticket {ticket_id}")


def take_back(conn: Connection, seq: int, note: str) -> None:
    """Row ``seq`` of ``live.fills`` was wrong. The broker's file does not bring it back."""
    done = conn.execute(
        """
        INSERT INTO live.fills (book, ticket_id, symbol, side, quantity, price, traded_at,
                                source, cancels, note)
        SELECT book, ticket_id, symbol, side, quantity, price, traded_at, source, seq, %s
          FROM live.trades WHERE seq = %s
        """,
        [note, seq],
    )
    if not done.rowcount:
        raise ExecutionError(f"row {seq} is not one that can be taken back")


def adopt(conn: Connection, book: str, trades: Sequence[Trade], note: str) -> None:
    """Take trades without a ticket into the book: made outside the system, a first balance,
    or what a corporate action changed."""
    _write(conn, book, None, trades, "adopted", note)


# ------------------------------------------------------------------------- the tradebook

_COLUMNS = (
    *("symbol", "trade_date", "exchange", "segment", "trade_type", "quantity", "price"),
    *("trade_id", "order_execution_time"),
)


# The file has the exchange and its segment, the broker's program one name for both.
_FUTURES = {"NSE": "NFO", "BSE": "BFO"}


def _trade(row: dict[str, str]) -> Trade:
    traded_at = dt.datetime.fromisoformat(row["order_execution_time"])
    quantity = Decimal(row["quantity"])
    if traded_at.date() != dt.date.fromisoformat(row["trade_date"]) or traded_at.tzinfo:
        raise ValueError("order_execution_time is not on trade_date")
    if quantity != int(quantity) or quantity <= 0:
        raise ValueError(f"quantity {quantity}")
    exchange = row["exchange"]
    if row["segment"] == "FO":
        exchange = _FUTURES.get(exchange, exchange)
    return Trade(
        row["symbol"],
        Side(row["trade_type"].upper()),
        int(quantity),
        Decimal(row["price"]),
        traded_at.replace(tzinfo=IST),
        f"{exchange}-{row['trade_date']}-{row['trade_id']}",
    )


def read_tradebook(text: str) -> list[Trade]:
    """The trades of a file from Zerodha's Console (Reports, Tradebook, CSV).

    UNVERIFIED: the columns are those a third party lists, dates are taken to be ISO. Every
    row must be read, otherwise there is an error."""
    reader = csv.DictReader(StringIO(text))
    try:
        missing, rows = set(_COLUMNS) - set(reader.fieldnames or ()), [*reader]
    except csv.Error as error:  # the Console also has an Excel file
        raise ExecutionError(f"the tradebook is not a CSV file: {error}") from error
    if missing:
        raise ExecutionError(f"the tradebook has no column {', '.join(sorted(missing))}")
    trades = []
    for number, row in enumerate(rows, start=2):
        try:
            trades.append(_trade(row))
        except (ValueError, TypeError, AttributeError, InvalidOperation) as error:
            raise ExecutionError(f"line {number} of the tradebook: {error}") from error
    if twice := [ref for ref, count in Counter(t.ref for t in trades).items() if count > 1]:
        raise ExecutionError(f"the tradebook has trade {twice[0]} twice")
    return trades


def import_trades(conn: Connection, book: str, trades: Sequence[Trade]) -> Imported:
    """Record what the broker says about the tickets of ``book``. A trade belongs to the last
    ticket for its name and side that was given out before it, that day. What was typed for a
    ticket is replaced by its trades, unless they are fewer: then nothing is recorded for it,
    because more may be coming."""
    query = """
        SELECT trade_ref, EXISTS (SELECT FROM live.trades AS t WHERE t.seq = f.seq)
          FROM live.fills AS f WHERE book = %s AND trade_ref IS NOT NULL
    """
    in_book: dict[str | None, bool] = dict(conn.execute(query, [book]).fetchall())
    given = conn.execute(
        "SELECT ticket_id, symbol, side, session, given_at FROM live.tickets "
        "WHERE book = %s AND session = ANY(%s) ORDER BY given_at",
        [book, list({ist_date(trade.traded_at) for trade in trades})],
    ).fetchall()
    of_ticket = defaultdict[str, list[Trade]](list)
    known, no_ticket, taken_back = 0, [], []
    for trade in trades:
        if trade.ref in in_book:
            known += in_book[trade.ref]
            if not in_book[trade.ref]:
                taken_back.append(trade)
            continue
        what = (trade.symbol, trade.side, ist_date(trade.traded_at))
        mine = [
            i for i, *rest, given_at in given if (*rest,) == what and given_at <= trade.traded_at
        ]
        if mine:
            of_ticket[mine[-1]].append(trade)
        else:
            no_ticket.append(trade)
    typed = conn.execute(
        "SELECT ticket_id, seq, quantity FROM live.trades "
        "WHERE ticket_id = ANY(%s) AND source = 'typed'",
        [list(of_ticket)],
    ).fetchall()
    recorded, fewer = 0, {}
    for ticket_id, found in of_ticket.items():
        rows = [(seq, quantity) for of, seq, quantity in typed if of == ticket_id]
        told = sum(quantity for _, quantity in rows)
        if told > (traded := sum(trade.quantity for trade in found)):
            fewer[ticket_id] = (told, traded)
            continue
        for seq, _ in rows:
            take_back(conn, seq, REPLACED)
        _write(conn, book, ticket_id, found, "tradebook")
        recorded += len(found)
    return Imported(recorded, known, tuple(no_ticket), tuple(taken_back), fewer)
