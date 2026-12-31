"""Trade tickets: what the trader places by hand (README R21; spec 07 s7.2, spec 11 s4.4;
tickets P4-06, P4-09).

``make_sheet`` turns the plan of a day into ranked tickets with quantity, price limits,
expected cost and reason. ``check`` says why a ticket must not be traded: when it is made,
and again with the facts and prices of a later moment. ``issue`` puts the sheet on record;
only then may the trader see it. ``way_out`` lists the trades that make a book smaller
after an alarm. Nothing here talks to a broker.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from uuid import UUID

import numpy as np
from psycopg.types.json import Jsonb
from pydantic import TypeAdapter

from bt.common.config import RiskConfig
from bt.common.errors import BTError
from bt.common.rules.models import Segment, Side
from bt.common.rules.registry import round_to_tick
from bt.common.timeutil import ist_datetime
from bt.live.chain import LOGS, Connection, verify_chain
from bt.portfolio.limits import Plan, RiskDay, in_words
from bt.portfolio.optimiser import LotSizes
from bt.portfolio.problem import Costs
from bt.portfolio.route import Kind, Move, Step, Urgency, moves, route

MARKET_OPEN, MARKET_CLOSE = dt.time(9, 15), dt.time(15, 30)


class TicketError(BTError):
    """No tickets can be made or given out."""


# ------------------------------------------------------------------------- what is traded


@dataclass(frozen=True)
class Instrument:
    """One share or future, as the files of the exchange and its last trade have it."""

    symbol: str
    segment: Segment  # EQ_DELIVERY or FUT
    price: Decimal  # of the last trade
    traded_at: dt.datetime
    tick: Decimal
    lot: int = 1
    largest_order: int | None = None  # freeze quantity
    band: tuple[Decimal, Decimal] | None = None  # price band of the day
    reduce_only: str = ""  # why a position must not grow: F&O ban, surveillance
    token: int | None = None  # number of the instrument at the exchange


@dataclass(frozen=True)
class Listed:
    """What a plan can be traded in: shares and futures by security id, and one future per
    index column of ``Inputs``."""

    shares: Mapping[int, Instrument]
    futures: Mapping[int, Instrument]
    index: Sequence[Instrument]
    nav_inr: float

    def sizes(self, ids: Sequence[int]) -> LotSizes:
        """For ``plan_few``. A name that is not here has a size of zero."""

        def value(instrument: Instrument | None) -> float:
            if instrument is None:
                return 0.0
            return float(instrument.price) * instrument.lot / self.nav_inr

        return LotSizes(
            np.array([value(self.shares.get(i)) for i in ids]),
            np.array([value(self.futures.get(i)) for i in ids]),
            np.array([value(future) for future in self.index]),
            self.nav_inr,
        )


# ------------------------------------------------------------------------------ the sheet


@dataclass(frozen=True)
class Ticket:
    rank: int
    instrument: Instrument  # as it was when the ticket was made
    side: Side
    quantity: int
    orders: tuple[int, ...]  # the quantity in orders of an allowed size
    limit: Decimal  # price to start with
    low: Decimal  # no order at a price outside these two
    high: Decimal
    urgency: Urgency
    opens: bool  # the position gets larger or changes sides
    before: float  # position in this instrument, as a share of NAV
    after: float
    cost_inr: float  # expected: charges, half the spread and impact
    reason: str

    @property
    def value_inr(self) -> float:
        return float(self.instrument.price) * self.quantity


@dataclass(frozen=True)
class LeftOut:
    symbol: str
    side: Side
    quantity: int
    why: str


@dataclass(frozen=True)
class Sheet:
    """Tickets for one session, to be traded in their order."""

    session: dt.date
    made_at: dt.datetime
    tickets: tuple[Ticket, ...]
    left_out: tuple[LeftOut, ...]
    done: float  # share of the way to the plan, measured in volatility, once all is traded


def _deviation(instrument: Instrument, risk: RiskConfig) -> Decimal:
    if instrument.segment is Segment.FUT:
        return Decimal(repr(risk.tickets.max_price_deviation_futures))
    return Decimal(repr(risk.kill_ladder.k0_ticket.max_price_deviation))


def _limits(instrument: Instrument, risk: RiskConfig) -> tuple[Decimal, Decimal]:
    """Lowest and highest price allowed, on the tick grid."""
    most, tick = _deviation(instrument, risk), instrument.tick
    low, high = instrument.price * (1 - most), instrument.price * (1 + most)
    if instrument.band is not None:
        low, high = max(low, instrument.band[0]), min(high, instrument.band[1])
    return round_to_tick(low, tick, "UP"), round_to_tick(high, tick, "DOWN")


def start_price(ticket: Ticket, now: Instrument, risk: RiskConfig) -> Decimal:
    """Without hurry the last price, rounded to the patient side; for a risk ticket a price
    past it that fills at once. Never outside the limits of the ticket."""
    urgent, buy = ticket.urgency == "risk", ticket.side is Side.BUY
    past = Decimal(repr(risk.tickets.crossing)) * (1 if buy else -1) if urgent else 0
    price = round_to_tick(now.price * (1 + past), now.tick, "UP" if buy == urgent else "DOWN")
    return min(max(price, ticket.low), ticket.high)


def _parts(quantity: int, most: int, lot: int) -> tuple[int, ...]:
    """Equal parts of whole lots, none larger than ``most``; nothing when one lot is."""
    lots, most = quantity // lot, most // lot
    if most < 1:
        return ()
    count = -(-lots // most)
    return tuple(lot * (lots // count + (i < lots % count)) for i in range(count))


def _orders(
    instrument: Instrument, quantity: int, high: Decimal, nav_inr: float, risk: RiskConfig
) -> tuple[int, ...]:
    rules = risk.tickets
    largest = int(Decimal(min(rules.max_order_inr, rules.max_order_nav * nav_inr)) / high)
    if instrument.segment is Segment.EQ_DELIVERY:
        largest = min(largest, rules.max_order_shares)
    if instrument.largest_order is not None:
        largest = min(largest, instrument.largest_order)
    return _parts(quantity, largest, instrument.lot)


def rest(ticket: Ticket, filled: int) -> Ticket:
    """What is left once ``filled`` is done, in orders no larger than those of the ticket."""
    left = ticket.quantity - filled
    orders = _parts(left, max(ticket.orders), ticket.instrument.lot)
    return replace(ticket, quantity=left, orders=orders)


def check(
    ticket: Ticket, session: dt.date, now: Instrument, at: dt.datetime, risk: RiskConfig
) -> tuple[str, ...]:
    """Why the ticket must not be traded at ``at``, with the instrument as it is ``now``.
    Nothing: it may."""
    age, rule = at - now.traded_at, risk.kill_ladder.k0_ticket
    moved = abs(now.price / ticket.instrument.price - 1)
    low, high = now.band or (ticket.limit, ticket.limit)
    problems = {
        "too_late": at >= ist_datetime(session, MARKET_CLOSE),
        # Before the open of the session, the last close is the price there is.
        "old_price": at >= ist_datetime(session, MARKET_OPEN)
        and age > dt.timedelta(minutes=rule.max_signal_age_minutes),
        "price_moved": moved > _deviation(now, risk),
        "outside_price_band": not low <= ticket.limit <= high,
        "off_tick": ticket.limit % now.tick != 0,
        "no_order_size": not ticket.orders,
        "not_whole_lots": any(quantity % now.lot for quantity in ticket.orders),
        "over_freeze_quantity": now.largest_order is not None
        and max(ticket.orders, default=0) > now.largest_order,
        "reduce_only": ticket.opens and now.reduce_only != "",
    }
    return tuple(name for name, holds in problems.items() if holds)


# -------------------------------------------------------------------------- from the plan


def _instrument(move: Move, ids: Sequence[int], listed: Listed) -> Instrument:
    if move.leg == "index":
        return listed.index[move.row]
    found = (listed.shares if move.leg == "cash" else listed.futures).get(ids[move.row])
    if found is None:
        raise TicketError(f"security {ids[move.row]} is not listed for its {move.leg} trade")
    return found


def _cost(costs: Costs, move: Move) -> float:
    leg, size = getattr(costs, move.leg), abs(move.to - move.now)
    rate = leg.buy[move.row] if move.to > move.now else leg.sell[move.row]
    return float(rate * size + leg.impact[move.row] * size**costs.exponent)


def _draft(day: RiskDay, move: Move, listed: Listed) -> Ticket:
    instrument = _instrument(move, day.inputs.risk.ids, listed)
    lots = (move.to - move.now) * listed.nav_inr / (float(instrument.price) * instrument.lot)
    if abs(lots - round(lots)) > 1e-3:
        raise TicketError(f"{instrument.symbol}: {lots:.3f} lots; plan and prices do not match")
    side = Side.BUY if lots > 0 else Side.SELL
    quantity = abs(round(lots)) * instrument.lot
    low, high = _limits(instrument, day.risk)
    draft = Ticket(
        rank=0,
        instrument=instrument,
        side=side,
        quantity=quantity,
        orders=_orders(instrument, quantity, high, listed.nav_inr, day.risk),
        limit=instrument.price,
        low=low,
        high=high,
        urgency="normal",
        opens=abs(move.to) > abs(move.now) or move.to * move.now < 0,
        before=move.now,
        after=move.to,
        cost_inr=_cost(day.inputs.costs, move) * listed.nav_inr,
        reason="",
    )
    # A close is an average of prices, not always on the grid.
    return replace(draft, limit=start_price(draft, instrument, day.risk))


def _reason(day: RiskDay, step: Step, why: Sequence[str]) -> str:
    """For a risk ticket what it brings back, the worst first; otherwise the signal."""
    row = step.move.row
    if step.urgency == "risk":
        levels = [(limit, limit.soft or limit.hard or 1.0) for limit in step.eases]
        levels.sort(key=lambda pair: -pair[0].value / pair[1])
        return "; ".join(
            in_words(limit.name, limit.where, limit.value, level) for limit, level in levels
        )
    if step.move.leg == "index":
        return "hedge"
    return why[row] if why else f"signal {1e4 * day.inputs.alpha[row]:+.1f} bp a day"


def make_sheet(
    day: RiskDay,
    plan: Plan,
    listed: Listed,
    session: dt.date,
    at: dt.datetime,
    kind: Kind = "rebalance",
    why: Sequence[str] = (),
) -> Sheet:
    """The trades from the book of ``day`` to that of ``plan`` (from ``plan_few``, or of a
    book that is being built from ``plan_day``), made at ``at`` for ``session``. Each keeps
    the hard limits by itself, so a plan that may not be traded as a whole still gives those
    of its trades that may. ``why``: for each name of the risk model what speaks for a trade
    that no measure asks for."""
    trades = moves(day.inputs, plan.rounded.book)
    drafts = {move.key: _draft(day, move, listed) for move in trades}
    left_out = {}
    for key, draft in drafts.items():
        if problems := check(draft, session, draft.instrument, at, day.risk):
            full = f"reduce_only ({draft.instrument.reduce_only})"
            left_out[key] = ", ".join(problems).replace("reduce_only", full)
    good = [move for move in trades if move.key not in left_out]
    way = route(day, plan.rounded.book, good, kind)
    left_out |= {move.key: why for move, why in way.left}
    tickets = []
    for rank, step in enumerate(way.steps, start=1):
        ticket = replace(
            drafts[step.move.key], rank=rank, urgency=step.urgency, reason=_reason(day, step, why)
        )
        tickets.append(replace(ticket, limit=start_price(ticket, ticket.instrument, day.risk)))
    missing = way.steps[-1].missing if way.steps else way.missing
    done = 1.0 - missing / way.missing if way.missing > 0 else 1.0
    others = ((drafts[key], why) for key, why in left_out.items())
    return Sheet(
        session,
        at,
        tuple(tickets),
        tuple(LeftOut(t.instrument.symbol, t.side, t.quantity, why) for t, why in others),
        done,
    )


# ------------------------------------------------------------------------- after an alarm


def way_out(
    held: Mapping[str, int],
    goal: Mapping[str, int],
    listed: Mapping[str, Instrument],
    session: dt.date,
    at: dt.datetime,
    risk: RiskConfig,
) -> Sheet:
    """The trades that bring every position down to its ``goal``, or to nothing when it has
    none. The next one is always the largest on the side with more left to trade, so that a
    book of longs and shorts stays balanced. ``check`` and the cap on an order as a share of
    NAV do not apply: nothing may be held back but what has no price. Shares of NAV and cost
    are not worked out."""
    todo = {}
    for symbol, quantity in held.items():
        keep = goal.get(symbol, 0) if goal.get(symbol, 0) * quantity > 0 else 0
        if abs(keep) < abs(quantity):
            todo[symbol] = keep - quantity
    left_out = tuple(
        LeftOut(symbol, Side.BUY if change > 0 else Side.SELL, abs(change), "no price")
        for symbol, change in todo.items()
        if symbol not in listed
    )
    value = {s: abs(change) * listed[s].price for s, change in todo.items() if s in listed}
    largest = sorted(value, key=lambda symbol: -value[symbol])
    buys, sells = ([s for s in largest if (todo[s] > 0) == buy] for buy in (True, False))
    tickets: list[Ticket] = []
    while buys or sells:
        symbol = max(buys, sells, key=lambda side: sum(value[s] for s in side)).pop(0)
        instrument, quantity = listed[symbol], abs(todo[symbol])
        low, high = _limits(instrument, risk)
        ticket = Ticket(
            rank=len(tickets) + 1,
            instrument=instrument,
            side=Side.BUY if todo[symbol] > 0 else Side.SELL,
            quantity=quantity,
            orders=_orders(instrument, quantity, high, math.inf, risk) or (quantity,),
            limit=instrument.price,
            low=low,
            high=high,
            urgency="risk",
            opens=False,
            before=math.nan,
            after=math.nan,
            cost_inr=math.nan,
            reason="",
        )
        tickets.append(replace(ticket, limit=start_price(ticket, instrument, risk)))
    return Sheet(session, at, tuple(tickets), left_out, 1.0)


# -------------------------------------------------------------------------------- record

_SHEET, _TICKETS = TypeAdapter(Sheet), TypeAdapter(tuple[Ticket, ...])


def obstacles(
    conn: Connection,
    book: str,
    session: dt.date,
    *,
    smaller: bool = False,
    logs: Iterable[str] = LOGS,
) -> list[str]:
    """Why ``book`` gets no tickets for ``session``: a log is broken (spec 11 s4.2), nobody
    knows what became of the tickets of an earlier session, the book is not known to agree
    with the broker (spec 11 s4.6), or an alarm has stopped it (``bt/live/alarms.py``). Only
    the trader's own stop, K5, also holds back tickets that all make positions
    ``smaller``. Checking ``logs`` takes long; the screens leave it out."""
    broken = [log for log in logs if verify_chain(conn, log).breaks]
    found = [f"{log} is not what was written to it" for log in broken]
    waiting = conn.execute(
        "SELECT session, count(*) FROM live.ticket_results WHERE book = %s AND session < %s "
        "AND status = 'open' GROUP BY session ORDER BY session",
        [book, session],
    ).fetchall()
    found += [f"tickets of {day:%a %d %b} without a result: {count}" for day, count in waiting]
    compared, differences, traded = conn.execute(
        """
        SELECT r.created_at, coalesce(jsonb_array_length(r.differences), 0), f.created_at
          FROM (SELECT max(created_at) AS created_at FROM live.fills
                 WHERE book = %(book)s
                   AND (traded_at AT TIME ZONE 'Asia/Kolkata')::date < %(session)s) AS f
          LEFT JOIN (SELECT created_at, differences FROM live.recon_runs
                      WHERE book = %(book)s ORDER BY seq DESC LIMIT 1) AS r ON true
        """,
        {"book": book, "session": session},
    ).fetchall()[0]
    if differences:
        found.append(f"differences with the broker: {differences}")
    elif traded is not None and (compared is None or compared < traded):
        found.append("not compared with the broker since the last trade")
    stops = conn.execute(
        "SELECT level, detail FROM live.stops WHERE book = %s ORDER BY seq", [book]
    ).fetchall()
    found += [f"{level}: {why}" for level, why in stops if level == "K5" or not smaller]
    return found


def issue(
    conn: Connection,
    book: str,
    sheet: Sheet,
    *,
    run_id: UUID,
    code_git_sha: str,
    data_snapshot_id: str,
) -> int:
    """Put the sheet on record and return its number within the session. It takes the place
    of the one before it. No tickets go out while there are ``obstacles``."""
    smaller = not any(ticket.opens for ticket in sheet.tickets)
    if found := obstacles(conn, book, sheet.session, smaller=smaller):
        raise TicketError(f"no tickets: {'; '.join(found)}")
    cells = _SHEET.dump_python(sheet, mode="json")
    row = conn.execute(
        """
        INSERT INTO live.ticket_sheets (book, session, number, run_id, code_git_sha,
                                        data_snapshot_id, made_at, tickets, left_out, done)
        SELECT %(book)s, %(session)s, count(*) + 1, %(run_id)s, %(sha)s, %(data)s, %(made_at)s,
               %(tickets)s, %(left_out)s, %(done)s
          FROM live.ticket_sheets WHERE book = %(book)s AND session = %(session)s
        RETURNING number
        """,
        {
            "book": book,
            "session": sheet.session,
            "run_id": run_id,
            "sha": code_git_sha,
            "data": data_snapshot_id,
            "made_at": sheet.made_at,
            "tickets": Jsonb(cells["tickets"]),
            "left_out": Jsonb(cells["left_out"]),
            "done": sheet.done,
        },
    ).fetchone()
    assert row is not None
    return int(row[0])


def given(conn: Connection, book: str, session: dt.date) -> tuple[Ticket, ...] | None:
    """The tickets of the sheet that is in force for ``session``, if there is one."""
    row = conn.execute(
        "SELECT tickets FROM live.ticket_sheets WHERE book = %s AND session = %s "
        "ORDER BY number DESC LIMIT 1",
        [book, session],
    ).fetchone()
    return None if row is None else _TICKETS.validate_python(row[0])
