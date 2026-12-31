"""The kill levels K0 to K5 as alarms with a list of what to do by hand (README R6 and R21,
spec 07 s8; ticket P4-09).

``read`` holds the book against the levels in ``config/risk.yaml`` and ``judge`` names those
that are reached; ``judge_tickets`` looks at the tickets of the day and ``judge_prices`` at the
prices themselves. Some alarms stop the book:
``obstacles`` (``bt/live/tickets.py``) then holds back new tickets until the trader writes why it
goes on. Nothing here trades.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import TypeAdapter

from bt.common.config import RiskConfig
from bt.common.errors import BTError
from bt.common.numbers import grouped
from bt.common.rules.models import Segment, TickKind
from bt.common.rules.registry import MarketRules
from bt.common.timeutil import ist_datetime, to_ist
from bt.live.broker import Quote
from bt.live.chain import Connection
from bt.live.executions import Trade
from bt.live.nav import Worth, listing, segment, stale
from bt.live.notifier import Alert, Severity
from bt.live.tickets import MARKET_OPEN, Instrument, Sheet, Ticket, check
from bt.risk.model import SESSIONS_PER_YEAR

Level = Literal["K0", "K1", "K2", "K3", "K4", "K5"]
Do = Literal["loss", "ticket", "urgent", "prices", "level", "reduce", "cut", "close", "everything"]
STOPS: tuple[Do, ...] = ("reduce", "cut", "close", "everything")

VIX, INDICES = "NSE:INDIA VIX", ("NSE:NIFTY 50", "BSE:SENSEX")
AGAIN = dt.timedelta(minutes=30)  # while there are no prices, the alarm is repeated
SHOWN = 60  # trades in one message

# Each step names the page of the terminal and the job that does the same.
_GO_ON = (
    "To go on: the page RISK, or alarms resume {book} REASON. Until then only trades that make a "
    "position smaller."
)
_LIST = (
    "Cancel all open orders and GTT orders in Kite.",
    "Make the trades below in this order. The page RISK, or alarms list {book} --out FOLDER, has "
    "what is left of them at the prices of the moment, also as baskets for Kite.",
    "In the evening: the page RECON, or trades adopt {book} REASON, takes them into the book.",
)
STEPS: dict[Do, tuple[str, tuple[str, ...]]] = {
    "loss": (
        "a bad day, nothing stops yet",
        ("Nothing has to be done. The page RISK shows how far the next level is.",),
    ),
    "ticket": (
        "do not place these tickets",
        (
            "Cancel the order if it is in the market.",
            "Wait until the price is back, or write why not: the page TKT, or trades override "
            "TICKET REASON.",
        ),
    ),
    "urgent": (
        "urgent tickets are not done",
        (
            "Trade them until 15:28 at a price that fills at once, or write why not: the page "
            "TKT, or trades override TICKET REASON.",
            "If they are done, write them down: the page EXEC, or trades import {book}.",
        ),
    ),
    "prices": (
        "nothing watches the book",
        (
            "Look at the profit and loss of the day in Kite yourself.",
            "If the login has ended: kite auth login.",
            "Place nothing that makes a position larger until this message stops coming.",
        ),
    ),
    "level": ("a level is not watched", ("Look at it in Kite yourself.",)),
    "reduce": (
        "stop, no position may get larger",
        ("Cancel the orders of these tickets that are in the market.", _GO_ON),
    ),
    "cut": (
        "cut every position to {share:.0%}",
        (*_LIST, "Review the book within 24 hours.", _GO_ON),
    ),
    "close": (
        "close every position",
        (
            *_LIST,
            "Go on only after a full review of the strategy: after a drawdown as a new book, "
            "otherwise with the page RISK, or alarms resume {book} REASON. Until then only "
            "trades that make a position smaller.",
        ),
    ),
    "everything": (
        "everything stops",
        (
            "Cancel all open orders and GTT orders in Kite.",
            "If Kite does not work: Kite Backup on WhatsApp, +91 99644 52020, cancels orders and "
            "closes positions. The dealers are at 080 4718 1888.",
            "To lock yourself out for 12 hours, once nothing is open: account.zerodha.com, "
            "Kill switch.",
            "The page RISK, or alarms list {book} --close-all, lists the trades that close every "
            "position.",
            "To go on: the page RISK, or alarms resume {book} REASON. Until then there are no "
            "tickets at all.",
        ),
    ),
}


class AlarmError(BTError):
    """What the trader asks for does not fit the state of the book."""


@dataclass(frozen=True)
class Alarm:
    level: Level
    measure: str  # what is over its level; the same one is not told twice, see ``untold``
    text: str
    do: Do

    @property
    def stops(self) -> bool:
        return self.do in STOPS


# ------------------------------------------------------------------------------- the levels


@dataclass(frozen=True)
class Reading:
    """A measure of the book against one of its levels."""

    level: Level
    measure: str
    value: float | None  # none without a price
    limit: float
    text: str  # with a place for the value
    do: Do


def read(
    now: Worth, prices: Mapping[str, Quote], breaker: Decimal, risk: RiskConfig
) -> list[Reading]:
    """The levels of the book as a whole, of each measure the highest first. ``breaker``: the
    move of an index that halts the market."""
    ladder, lost = risk.kill_ladder, now.lost
    book, k4 = ladder.k2_book_intraday, ladder.k4_drawdown
    most = book.loss_nav
    if now.volatility:  # none is expected of a book without shares
        most = min(most, book.loss_daily_vol_multiple * now.volatility)
    below, today = "{:.2%} below the highest close", "{:.2%} of NAV lost today"
    rows = [
        Reading("K4", "drawdown", now.drawdown, k4.drawdown_from_hwm, below, "close"),
        Reading("K3", "drawdown", now.drawdown, ladder.k3_drawdown.drawdown_from_hwm, below, "cut"),
        Reading("K2", "loss", lost, most, today, "reduce"),
    ]
    warning = Reading("K0", "loss", lost, ladder.warning_loss_nav, today, "loss")
    if now.var_red:
        text = f"{today} while the VaR model is red"
        rows.insert(0, Reading("K4", "loss", lost, k4.var_red_day_loss_nav, text, "close"))
    moves = dict[str, float]()
    for name in (VIX, *INDICES):
        quote, called = prices.get(name), name.partition(":")[2]
        size = None
        if quote is not None and quote.close:
            moves[name] = move = float(quote.price / quote.close - 1)
            size = move if name == VIX else abs(move)
        text = f"{{:.1%}} move of {called} since yesterday"
        limit = book.india_vix_intraday_jump if name == VIX else float(breaker)
        rows.append(Reading("K2", called, size, limit, text, "reduce"))
    volatility = risk.limits.ex_ante_vol_annual.soft
    if risk.book_mode == "long_only":  # against the market
        volatility = risk.long_only.tracking_error_annual.soft
        lost, today = lost + moves.get(INDICES[0], 0.0), f"{today}, less what the NIFTY 50 lost"
    budget = ladder.k1_sleeve_intraday.pnl_sigma_multiple * volatility
    limit = budget / math.sqrt(SESSIONS_PER_YEAR)
    return [*rows, Reading("K1", "loss", lost, limit, today, "reduce"), warning]


def judge(readings: Iterable[Reading]) -> list[Alarm]:
    """Of each measure the highest level that is reached, and what has no price. Next to a stop
    the warning of a bad day says nothing new."""
    alarms, found = [], dict[str, Alarm]()
    for row in readings:
        name = row.measure
        if row.value is None:
            alarms.append(Alarm(row.level, f"no {name}", f"there is no price of {name}", "level"))
        elif row.value >= row.limit:
            text = f"{row.text.format(row.value)}, level {row.limit:.2%}"
            found.setdefault(name, Alarm(row.level, name, text, row.do))
    return [*alarms, *([a for a in found.values() if a.stops] or found.values())]


def judge_prices(
    symbols: Collection[str], prices: Mapping[str, Quote], now: dt.datetime, risk: RiskConfig
) -> list[Alarm]:
    """K1 when too many of ``symbols`` have no price that is new enough, or when nobody can say
    so because the clock of this machine is slow."""
    rule = risk.kill_ladder.k1_sleeve_intraday
    oldest = dt.timedelta(seconds=rule.stale_quote_seconds)
    ahead = max((quote.at for quote in prices.values()), default=now) - now
    if ahead > oldest:
        text = f"the clock of this machine is {ahead.total_seconds():,.0f} seconds slow"
        return [Alarm("K1", "prices", f"{text}, so an old price looks new", "prices")]
    old = stale(symbols, prices, now - oldest)
    if len(old) <= rule.stale_quote_held_fraction * len(symbols):
        return []
    some = ", ".join(old[:10]) + (" ..." if len(old) > 10 else "")
    text = f"no new price for {len(old)} of {len(symbols)} names: {some}"
    return [Alarm("K1", "prices", text, "prices")]


_TICKET = TypeAdapter(Ticket)


def judge_tickets(
    conn: Connection,
    book: str,
    session: dt.date,
    trades: Sequence[Trade],
    prices: Mapping[str, Quote],
    now: dt.datetime,
    risk: RiskConfig,
) -> list[Alarm]:
    """K0 for each ticket that must not be placed any more, and late in the day K1 when little
    of the urgent ones is filled. A ticket with a reason is out of both. ``trades``: of today,
    from the broker; they count before they are on record."""
    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(
            "SELECT t.*, r.filled FROM live.tickets AS t "
            "JOIN live.ticket_results AS r USING (ticket_id) "
            "WHERE t.book = %s AND t.session = %s AND t.current "
            "AND r.status IN ('open', 'done') ORDER BY ticket_id",
            [book, session],
        ).fetchall()
    found = []
    early = now < ist_datetime(session, MARKET_OPEN) + dt.timedelta(
        minutes=risk.kill_ladder.k0_ticket.max_signal_age_minutes
    )
    for row in rows:
        mine = (row["symbol"], row["side"])
        traded = sum(
            t.quantity
            for t in trades
            if (t.symbol, t.side) == mine and t.traded_at >= row["given_at"]
        )
        row["left"] = max(row["quantity"] - max(row["filled"], traded), 0)
        quote = prices.get(listing(row["symbol"]))
        if not row["left"] or quote is None:
            continue
        ticket = _TICKET.validate_python({name: row[name] for name in Ticket.__dataclass_fields__})
        instrument = replace(
            ticket.instrument, price=quote.price, traded_at=quote.traded_at, band=quote.band
        )
        problems = set(check(ticket, session, instrument, now, risk))
        if early:  # the last trade can still be the one of the evening before
            problems.discard("old_price")
        if problems:
            text = (
                f"{row['ticket_id']} {ticket.side} {row['symbol']}: "
                f"{', '.join(sorted(problems)).replace('_', ' ')}; the price is "
                f"{grouped(quote.price, 2)} and was {grouped(ticket.instrument.price, 2)}"
            )
            found.append(Alarm("K0", row["ticket_id"], text, "ticket"))
    rule = risk.kill_ladder.k1_sleeve_intraday
    urgent = [row for row in rows if row["urgency"] == "risk"]
    planned = sum(row["limit"] * row["quantity"] for row in urgent)
    filled = sum(row["limit"] * (row["quantity"] - row["left"]) for row in urgent)
    late = to_ist(now).time() >= rule.urgent_fill_from
    if late and planned and filled / planned < Decimal(repr(rule.urgent_fill_fraction)):
        waiting = [f"{r['side']} {grouped(r['left'])} {r['symbol']}" for r in urgent if r["left"]]
        text = (
            f"{filled / planned:.0%} of the urgent tickets are filled, level "
            f"{rule.urgent_fill_fraction:.0%}: {', '.join(waiting)}"
        )
        found.append(Alarm("K1", "urgent tickets", text, "urgent"))
    return found


def untold(
    conn: Connection, book: str, alarms: Iterable[Alarm], now: dt.datetime, peak_at: dt.datetime
) -> list[Alarm]:
    """Without those the trader has been told: a drawdown once until there is a new highest
    close, missing prices every half hour, anything else once a day."""
    midnight = ist_datetime(to_ist(now).date(), dt.time())
    since = {"drawdown": peak_at, "prices": now - AGAIN}
    query = """
        SELECT count(*) FROM live.alarms
         WHERE book = %s AND measure = %s AND level >= %s AND level <> 'resume' AND told
           AND created_at > %s
    """
    return [
        alarm
        for alarm in alarms
        if conn.execute(
            query, [book, alarm.measure, alarm.level, since.get(alarm.measure, midnight)]
        ).fetchall()
        == [(0,)]
    ]


# ------------------------------------------------------------------------ what is left to do


def instruments(
    conn: Connection,
    held: Mapping[str, int],
    prices: Mapping[str, Quote],
    rules: MarketRules,
    today: dt.date,
) -> dict[str, Instrument]:
    """What is held, for ``way_out``. The lot is that of the last ticket for the future;
    without one the position counts as one lot."""
    known = {
        symbol: (lot, largest)
        for symbol, lot, largest in conn.execute(
            "SELECT DISTINCT ON (symbol) symbol, (instrument ->> 'lot')::int, "
            "(instrument ->> 'largest_order')::int FROM live.tickets "
            "WHERE symbol = ANY(%s) ORDER BY symbol, given_at DESC",
            [list(held)],
        ).fetchall()
    }
    found = {}
    for symbol, quantity in held.items():
        quote = prices.get(listing(symbol))
        if quote is None:
            continue
        lot, largest = known.get(symbol, (1, None))
        if segment(symbol) is Segment.FUT and (symbol not in known or quantity % lot):
            lot, largest = abs(quantity), None
        # The tick follows from the last close of the month before. That of a price a
        # quarter higher is as large or larger, and every larger tick is a valid price.
        tick = rules.tick_size(TickKind.CASH, today, quote.price * Decimal("1.25")).value
        found[symbol] = Instrument(
            symbol, segment(symbol), quote.price, quote.traded_at, tick, lot, largest, quote.band,
            token=quote.token,
        )  # fmt: skip
    return found


def smaller(
    held: Mapping[str, int], share: float, listed: Mapping[str, Instrument]
) -> dict[str, int]:
    """``share`` of every position in the nearest number of whole lots; a half goes down."""
    goal = {}
    for symbol, quantity in held.items():
        lot = listed[symbol].lot if symbol in listed else 1
        goal[symbol] = (
            int(math.copysign(math.ceil(abs(quantity) / lot * share - 0.5), quantity)) * lot
        )
    return goal


# -------------------------------------------------------------------------- message and record


def message(
    book: str,
    do: Do,
    alarms: Sequence[Alarm],
    orders: Iterable[str],
    now: Worth | None,
    way: Sheet | None,
    share: float,
) -> Alert:
    """``alarms`` and how to ``do`` what they ask for. ``orders``: tickets that end with a
    stop. ``share``: of each position that is left after a cut."""
    headline, steps = STEPS[do]
    body = [alarm.text for alarm in alarms]
    if now is not None and do in ("loss", *STOPS):
        body.append(str(now))
        worst = [f"{symbol} {grouped(inr)}" for symbol, inr in now.change.items() if inr < 0][:5]
        body.append(f"lost most today: {', '.join(worst) or 'nothing'}")
    body += [f"{i}. {step.format(book=book)}" for i, step in enumerate(steps, start=1)]
    if do == "reduce":
        body += orders
    if way is not None:
        body += lines(way)[:SHOWN]
        if (more := len(way.tickets) + len(way.left_out) - SHOWN) > 0:
            body.append(f"and {more} more")
    title = f"{book}: {max(alarm.level for alarm in alarms)}, {headline.format(share=share)}"
    severity = Severity.P2 if do == "loss" else Severity.P1
    return Alert(f"alarm:{book}:{do}", severity, title, "\n".join(body), "alarms")


def lines(way: Sheet) -> list[str]:
    out = [
        f"{t.side} {grouped(t.quantity)} {t.instrument.symbol} at {grouped(t.limit, 2)}"
        for t in way.tickets
    ]
    return out + [f"{o.side} {grouped(o.quantity)} {o.symbol}: {o.why}" for o in way.left_out]


def ending(conn: Connection, book: str, session: dt.date, do: Do) -> dict[str, str]:
    """The tickets a stop ends, from ``session`` on: with "reduce" only those that make a
    position larger."""
    rows = conn.execute(
        "SELECT ticket_id, t.side, t.quantity - r.filled, t.symbol "
        "FROM live.ticket_results AS r JOIN live.tickets AS t USING (ticket_id) "
        "WHERE r.book = %s AND r.session >= %s AND r.status = 'open' AND (t.opens OR %s) "
        "ORDER BY ticket_id",
        [book, session, do != "reduce"],
    ).fetchall()
    return {
        ticket: f"{ticket} {side} {grouped(left)} {symbol}" for ticket, side, left, symbol in rows
    }


def record(
    conn: Connection,
    book: str,
    alarms: Sequence[Alarm],
    tickets: Iterable[str],
    *,
    told: bool,
    goal: Mapping[str, int] | None,
) -> None:
    """The alarms, and a reason for each of ``tickets`` that ends with them."""
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO live.alarms (book, level, measure, detail, stops, told, goal) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    book,
                    a.level,
                    a.measure,
                    a.text,
                    a.stops,
                    told,
                    None if goal is None else Jsonb(goal),
                )
                for a in alarms
            ],
        )
        reason = f"{alarms[0].level}: {alarms[0].text}"
        cursor.executemany(
            "INSERT INTO live.overrides (ticket_id, reason) VALUES (%s, %s)",
            [(ticket_id, reason) for ticket_id in tickets],
        )


def resume(conn: Connection, book: str, reason: str) -> list[str]:
    """The trader goes on in spite of the stops, which are returned. After the drawdown of
    K4 there is no way back: until a new highest close the sizing would keep the book at its
    smallest, and no further drawdown would be an alarm."""
    stops = conn.execute(
        "SELECT level, measure, detail FROM live.stops WHERE book = %s ORDER BY seq", [book]
    ).fetchall()
    if not stops:
        raise AlarmError(f"{book} is not stopped")
    if any((level, measure) == ("K4", "drawdown") for level, measure, _ in stops):
        raise AlarmError(f"{book} ends here; go on as a new book")
    conn.execute(
        "INSERT INTO live.alarms (book, level, measure, detail, stops, told) "
        "VALUES (%s, 'resume', 'by hand', %s, false, true)",
        [book, reason],
    )
    return [f"{level}: {text}" for level, _, text in stops]


def last_goal(conn: Connection, book: str) -> dict[str, int]:
    """The positions the book has to come down to."""
    row = conn.execute(
        "SELECT goal FROM live.stops WHERE book = %s AND goal IS NOT NULL "
        "ORDER BY level DESC, seq DESC LIMIT 1",
        [book],
    ).fetchone()
    if row is None:
        raise AlarmError(f"nothing has to be cut or closed in {book}")
    return dict(row[0])
