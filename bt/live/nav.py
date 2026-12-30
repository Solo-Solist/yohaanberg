"""What a live book is worth and what it has made today (spec 07 s8; ticket P4-09).

The value is worked out anew each time from the logs: the money paid in, less what all trades
and their charges have cost, plus what is held at its price. A correction of an old trade
needs nothing else. ``close`` puts it on record after each session; the returns between those
rows are free of deposits and give the drawdown. What was made today is measured from
yesterday's closes, so it is right even when a row is missing.
"""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from psycopg.types.json import Jsonb

from bt.common.calendars import TradingCalendar
from bt.common.errors import BTError
from bt.common.numbers import grouped, percent
from bt.common.rules.models import Segment, Side
from bt.live.broker import Quote
from bt.live.chain import Connection
from bt.live.executions import Trade
from bt.risk.scenario_config import VarConfig
from bt.risk.var import backtest_var

# A price that far from the close before it: the exchange has changed that close for a bonus,
# a split or the like. A smaller change is too small to matter.
ADJUSTED = 0.05
BEGINNING = dt.datetime.min.replace(tzinfo=dt.UTC)

Charges = Callable[[dt.date, Segment, Side, float], float]  # rupees for a value traded


class NavError(BTError):
    """The value of the book cannot be worked out."""


def underlying(symbol: str) -> str:
    """INFY for INFY26JUNFUT, as Zerodha calls a future."""
    return re.sub(r"\d\d[A-Z]{3}FUT$", "", symbol)


def segment(symbol: str) -> Segment:
    return Segment.EQ_DELIVERY if underlying(symbol) == symbol else Segment.FUT


def listing(symbol: str) -> str:
    """The name of its quote."""
    return f"{'NFO' if segment(symbol) is Segment.FUT else 'NSE'}:{symbol}"


def stale(symbols: Iterable[str], prices: Mapping[str, Quote], oldest: dt.datetime) -> list[str]:
    """Those without a price, or with one from before ``oldest``."""
    found = ((symbol, prices.get(listing(symbol))) for symbol in symbols)
    return sorted(symbol for symbol, quote in found if quote is None or quote.at < oldest)


@dataclass(frozen=True)
class Worth:
    held: Mapping[str, int]
    marks: Mapping[str, float]  # value of one share held
    change: Mapping[str, float]  # rupees made today, by symbol, the worst first
    nav: float
    base: float  # NAV of the last row on record, with what was paid in since
    today: float  # made since yesterday's close, after charges
    drawdown: float  # below the highest close on record, free of deposits
    peak_at: dt.datetime  # when that close went on record
    volatility: float | None  # expected for today by the plan, a share of NAV
    var: float | None  # the same, one day, 99%
    var_red: bool

    @property
    def lost(self) -> float:
        """Today, as a share of NAV at yesterday's close."""
        return -self.today / (self.nav - self.today)

    def __str__(self) -> str:
        return (
            f"Rs {grouped(self.nav)}, today {grouped(self.today, plus=True)} "
            f"({percent(-self.lost, plus=True)}), "
            f"{self.drawdown:.2%} below the highest close"
        )


@dataclass(frozen=True)
class Day:
    """A close on record."""

    session: dt.date
    nav: float
    pnl: float
    marks: Mapping[str, float]
    volatility: float | None
    var: float | None
    created_at: dt.datetime

    @property
    def growth(self) -> float:
        return self.nav / (self.nav - self.pnl)


def days(conn: Connection, book: str) -> list[Day]:
    query = """
        SELECT session, nav, pnl, marks, volatility, var, created_at
          FROM live.nav_daily WHERE book = %s ORDER BY session
    """
    return [Day(*row) for row in conn.execute(query, [book]).fetchall()]


def _var_red(rows: list[Day], config: VarConfig) -> bool:
    pairs = [(row.growth - 1.0, row.var) for row in rows if row.var is not None]
    if len(pairs) < 2:
        return False
    returns, var = np.array(pairs).T
    return backtest_var(returns, var, config).light == "red"


def look(
    conn: Connection,
    book: str,
    today: dt.date,
    trades: Iterable[Trade],
    prices: Mapping[str, Quote],
    calendar: TradingCalendar,
    charges: Charges,
    var: VarConfig,
) -> Worth:
    """The book at ``prices``. A position without one keeps its value of the last row.
    ``trades``: of today, from the broker. They take the place of those on record, which the
    trader may complete only in the evening."""
    rows = days(conn, book)
    last = rows[-1] if rows else None
    since = last.created_at if last else BEGINNING
    money, paid_in = conn.execute(
        "SELECT coalesce(sum(amount), 0), "
        "coalesce(sum(amount) FILTER (WHERE kind = 'capital' AND created_at > %s), 0) "
        "FROM live.money WHERE book = %s",
        [since, book],
    ).fetchall()[0]
    base = (last.nav if last else 0.0) + float(paid_in)
    if base <= 0:
        raise NavError(f"{book} has no money on record")

    nav, change = float(money), defaultdict[str, float](float)
    overnight, traded = Counter[str](), Counter[str]()
    query = """
        SELECT symbol, side, (traded_at AT TIME ZONE 'Asia/Kolkata')::date AS day, price = 0,
               ticket_id IS NULL AND trade_ref IS NULL AS by_hand,
               sum(quantity)::bigint, sum(quantity * price)
          FROM live.trades WHERE book = %s GROUP BY symbol, side, day, price = 0, by_hand
    """
    done = [row for row in conn.execute(query, [book]).fetchall() if row[4] or row[2] != today]
    done += [
        (t.symbol, t.side, today, False, False, t.quantity, t.quantity * t.price) for t in trades
    ]
    for symbol, side, day, free, by_hand, quantity, value in done:
        sign = 1 if side == Side.BUY else -1
        paid = sign * float(value)
        if not by_hand:
            paid += charges(day, segment(symbol), Side(side), float(value))
        nav -= paid
        # New shares of a corporate action count as held overnight: the exchange has changed
        # yesterday's close for them.
        if day == today and not free:
            traded[symbol] += sign * quantity
            change[symbol] -= paid
        else:
            overnight[symbol] += sign * quantity

    rows_since = conn.execute(
        "SELECT symbol FROM live.fills WHERE book = %s AND price = 0 AND created_at > %s",
        [book, since],
    ).fetchall()
    entered = {symbol for (symbol,) in rows_since}
    recent = last is not None and last.session == calendar.previous_session(today)
    marks = {}
    for symbol in sorted(overnight.keys() | traded.keys()):
        held = overnight[symbol] + traded[symbol]
        if not held and not overnight[symbol]:
            continue
        quote, before = prices.get(listing(symbol)), last.marks.get(symbol) if last else None
        if quote is not None:
            price, close = float(quote.price), float(quote.close or quote.price)
            known = before is not None and recent and symbol not in entered
            if before is None or not known or abs(before / close - 1.0) <= ADJUSTED:
                before = close
        elif before is not None:
            price = close = before
        else:
            raise NavError(f"no price for {symbol}")
        # Until new shares are entered, before / close is their number for each share held.
        worth = (overnight[symbol] * before / close + traded[symbol]) * price
        change[symbol] += worth - overnight[symbol] * before
        nav += worth
        if held:
            marks[symbol] = worth / held

    planned = conn.execute(
        "SELECT volatility, var FROM live.plans WHERE book = %s AND session = %s AND NOT paper "
        "AND problem IS NULL ORDER BY seq DESC LIMIT 1",
        [book, today],
    ).fetchone()
    volatility, var_today = planned or (None, None)
    today_made = sum(change.values())
    if nav <= today_made:
        raise NavError(f"{book} had no value at yesterday's close")
    index = [1.0, *np.cumprod([row.growth for row in rows])]
    top = int(np.argmax(index))
    return Worth(
        {symbol: overnight[symbol] + traded[symbol] for symbol in marks},
        marks,
        dict(sorted(change.items(), key=lambda pair: pair[1])),
        nav,
        base,
        today_made,
        max(1.0 - index[-1] * nav / base / index[top], 0.0),
        rows[top - 1].created_at if top else BEGINNING,
        volatility,
        var_today,
        _var_red(rows, var),
    )


def close(conn: Connection, book: str, session: dt.date, worth: Worth) -> None:
    """``worth`` at the prices after the close goes on record, with what the plan of the
    session had expected."""
    conn.execute(
        "INSERT INTO live.nav_daily (book, session, nav, pnl, marks, volatility, var) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
        [
            book,
            session,
            worth.nav,
            worth.nav - worth.base,
            Jsonb(dict(worth.marks)),
            worth.volatility or None,
            worth.var or None,
        ],
    )


def closed(conn: Connection, book: str, session: dt.date) -> tuple[float, dict[dt.date, float]]:
    """The value of the book after ``session``, and what one rupee in it had become at each
    close on record, free of deposits. A day without shares and trades has no row: the book
    is worth what it was before, and what was paid in since."""
    rows = days(conn, book)
    growth = np.cumprod([row.growth for row in rows]).tolist()
    index = dict(zip([row.session for row in rows], growth, strict=True))
    if rows and rows[-1].session == session:
        return rows[-1].nav, index
    query = """
        SELECT (SELECT count(*) FROM live.positions WHERE book = %(book)s)
               + (SELECT count(*) FROM live.fills WHERE book = %(book)s AND created_at > %(at)s),
               (SELECT coalesce(sum(amount), 0) FROM live.money
                 WHERE book = %(book)s AND created_at > %(at)s)
    """
    since = {"book": book, "at": rows[-1].created_at if rows else BEGINNING}
    [(busy, paid_in)] = conn.execute(query, since).fetchall()
    if busy:
        raise NavError(f"the value of {book} on {session} is not on record")
    value = (rows[-1].nav if rows else 0.0) + float(paid_in)
    if value <= 0:
        raise NavError(f"{book} has no money on record")
    return value, index


def pay_in(conn: Connection, book: str, amount: Decimal, note: str, *, income: bool) -> None:
    """Money that came into the account or, below zero, left it."""
    conn.execute(
        "INSERT INTO live.money (book, kind, amount, note) VALUES (%s, %s, %s, %s)",
        [book, "income" if income else "capital", amount, note],
    )
