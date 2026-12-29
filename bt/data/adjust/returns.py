"""Daily total returns from raw prices and corporate actions (spec 02 s6.5).

For a security on session ``t`` with its previous traded session ``p``::

    R[t] = (P[t] * M + D + C) / (P[p] * Q) - 1
      M = product of share factors of every action with p < ex_date <= t
      D = cash dividends per pre-event share in that interval
      C = value carved out per pre-event share (demerger and the like): P[p] * (1 - r * m)
      Q = product of rights factors (CRSP style: the subscription cash is ignored)
    TRI[t] = TRI[p] * (1 + R[t]),  TRI[first] = 1

A return is a realised quantity: it uses every usable action, whenever this system learned
of it. When the security missed sessions, the return spans the gap and ``stale_days`` says
how many sessions it missed.

A delisting return (``bt.data.adjust.delisting``) is stored next to the last daily return,
never inside it. Panels combine the two with ``combined_return``.
"""

from __future__ import annotations

import bisect
import datetime as dt
import itertools
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal

import pyarrow as pa

from bt.data.adjust.delisting import TerminalEvent
from bt.data.adjust.engine import DIVIDEND_TYPES, ONE, Event
from bt.data.adjust.prices import PriceBook
from bt.data.corpactions.subject import CaType

ZERO = Decimal(0)
_SHARE_TYPES = frozenset({CaType.SPLIT, CaType.CONSOLIDATION, CaType.BONUS})


@dataclass(frozen=True, slots=True)
class ReturnRow:
    trade_date: dt.date
    exchange: str
    security_id: int
    close: Decimal
    ret: float | None  # None on the first session of the series
    ret_ex_dividend: float | None  # the same without D
    tri: float
    stale_days: int | None  # sessions missed since the previous bar; None without a calendar
    share_multiplier: Decimal  # M
    cash: Decimal  # D
    carved_value: Decimal  # C
    rights_factor: Decimal  # Q
    # Set on the last session of a security that stopped trading for good.
    delist_return: float | None = None
    delist_floor_return: float | None = None  # the -100% sensitivity where it applies
    delist_method: str | None = None


@dataclass(slots=True)
class ReturnsResult:
    rows: list[ReturnRow] = field(default_factory=list)
    # Usable actions that could not enter a return: no cash amount and no factor.
    skipped: list[Event] = field(default_factory=list)


@dataclass(slots=True)
class _Interval:
    share: Decimal = ONE
    cash: Decimal = ZERO
    carved: Decimal = ZERO
    rights: Decimal = ONE


def _apply(interval: _Interval, event: Event, prev_close: Decimal) -> bool:
    """Add one action to the interval. False when the action has nothing to add."""
    r, m = event.price_factor, event.share_factor
    if event.ca_type in DIVIDEND_TYPES:
        if event.cash_per_share is not None:
            interval.cash += event.cash_per_share
        elif r is not None:
            interval.cash += prev_close * (ONE - r)
        else:
            return False
        return True
    if r is None:
        return False
    share = m if m is not None else ONE
    if event.ca_type in _SHARE_TYPES:
        interval.share *= share
    elif event.ca_type is CaType.RIGHTS:
        interval.rights *= r
    else:  # demerger, and anything an analyst gave a factor
        interval.share *= share
        interval.carved += prev_close * (ONE - r * share)
    return True


def total_returns(
    book: PriceBook,
    events: Iterable[Event],
    *,
    sessions: Mapping[str, Sequence[dt.date]] | None = None,
    terminal: Mapping[int, TerminalEvent] | None = None,
) -> ReturnsResult:
    """Returns for every ``(exchange, security)`` series of ``book``.

    ``sessions`` maps an exchange to its sorted trading sessions, for ``stale_days``.
    ``terminal`` puts each delisting return on the row of the security's last trade, on
    every exchange that traded it that day.
    """
    by_security: dict[int, list[Event]] = defaultdict(list)
    for event in events:
        if event.usable:
            by_security[event.security_id].append(event)
    for group in by_security.values():
        group.sort(key=lambda e: (e.ex_date, e.ca_type.value, e.ca_id or 0))

    result = ReturnsResult()
    skipped: dict[tuple[int, CaType, dt.date], Event] = {}
    for exchange, security_id in book.series():
        bars = book.bars(exchange, security_id)
        actions = by_security.get(security_id, [])
        calendar = sessions.get(exchange) if sessions else None
        # Actions on or before the first bar have no earlier price to act on.
        cursor = bisect.bisect_right([e.ex_date for e in actions], bars[0].trade_date)
        tri = 1.0
        result.rows.append(
            ReturnRow(
                bars[0].trade_date,
                exchange,
                security_id,
                bars[0].close,
                None,
                None,
                tri,
                None if calendar is None else 0,
                ONE,
                ZERO,
                ZERO,
                ONE,
            )
        )
        for prev, bar in itertools.pairwise(bars):
            interval = _Interval()
            while cursor < len(actions) and actions[cursor].ex_date <= bar.trade_date:
                event = actions[cursor]
                if not _apply(interval, event, prev.close):
                    skipped[(event.security_id, event.ca_type, event.ex_date)] = event
                cursor += 1
            base = prev.close * interval.rights
            with_dividend = (bar.close * interval.share + interval.cash + interval.carved) / base
            without = (bar.close * interval.share + interval.carved) / base
            ret = float(with_dividend - ONE)
            tri *= 1.0 + ret
            stale: int | None = None
            if calendar is not None:
                stale = bisect.bisect_left(calendar, bar.trade_date) - bisect.bisect_right(
                    calendar, prev.trade_date
                )
            result.rows.append(
                ReturnRow(
                    bar.trade_date,
                    exchange,
                    security_id,
                    bar.close,
                    ret,
                    float(without - ONE),
                    tri,
                    stale,
                    interval.share,
                    interval.cash,
                    interval.carved,
                    interval.rights,
                )
            )
        ending = (terminal or {}).get(security_id)
        if ending is not None and bars[-1].trade_date == ending.last_trade_date:
            result.rows[-1] = replace(
                result.rows[-1],
                delist_return=float(ending.delist_return),
                delist_floor_return=float(ending.floor_return),
                delist_method=ending.method.value,
            )
    result.skipped = sorted(skipped.values(), key=lambda e: (e.security_id, e.ex_date))
    return result


def combined_return(ret: float | None, delist_return: float | None) -> float | None:
    """The last return with the delisting value: ``(1 + R) * (1 + delist) - 1`` (spec 02 s6.5)."""
    if delist_return is None:
        return ret
    return (1.0 + (ret or 0.0)) * (1.0 + delist_return) - 1.0


TOTAL_RETURN_SCHEMA = pa.schema(
    [
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("exchange", pa.string(), nullable=False),
        pa.field("security_id", pa.int64(), nullable=False),
        pa.field("close", pa.decimal128(18, 4), nullable=False),
        pa.field("ret", pa.float64()),
        pa.field("ret_ex_dividend", pa.float64()),
        pa.field("tri", pa.float64(), nullable=False),
        pa.field("stale_days", pa.int32()),
        pa.field("share_multiplier", pa.float64(), nullable=False),
        pa.field("cash", pa.float64(), nullable=False),
        pa.field("carved_value", pa.float64(), nullable=False),
        pa.field("rights_factor", pa.float64(), nullable=False),
        pa.field("delist_return", pa.float64()),
        pa.field("delist_floor_return", pa.float64()),
        pa.field("delist_method", pa.string()),
    ]
)


def total_return_table(rows: Sequence[ReturnRow]) -> pa.Table:
    """Rows sorted by ``(exchange, security_id, trade_date)`` in the derived schema."""
    ordered = sorted(rows, key=lambda r: (r.exchange, r.security_id, r.trade_date))
    columns = {
        "trade_date": [r.trade_date for r in ordered],
        "exchange": [r.exchange for r in ordered],
        "security_id": [r.security_id for r in ordered],
        "close": [r.close for r in ordered],
        "ret": [r.ret for r in ordered],
        "ret_ex_dividend": [r.ret_ex_dividend for r in ordered],
        "tri": [r.tri for r in ordered],
        "stale_days": [r.stale_days for r in ordered],
        "share_multiplier": [float(r.share_multiplier) for r in ordered],
        "cash": [float(r.cash) for r in ordered],
        "carved_value": [float(r.carved_value) for r in ordered],
        "rights_factor": [float(r.rights_factor) for r in ordered],
        "delist_return": [r.delist_return for r in ordered],
        "delist_floor_return": [r.delist_floor_return for r in ordered],
        "delist_method": [r.delist_method for r in ordered],
    }
    return pa.Table.from_pydict(columns, schema=TOTAL_RETURN_SCHEMA)
