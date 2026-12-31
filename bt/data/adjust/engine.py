"""Back-adjusted prices (spec 02 s6.4).

For an as-of date ``A`` and a knowledge time ``K``::

    events used = ex_date <= A, published_at <= K, status usable, factor present,
                  and not a dividend unless the mode is SPLIT_DIV
    CPF[t] = product of r_e over events used with ex_date > t       (price factor)
    CSF[t] = product of m_e over events used with ex_date > t       (share factor)
    adjusted price[t]  = price[t] * CPF[t]
    adjusted volume[t] = volume[t] * CSF[t]            for t <= A

The previous close is the close of the day before, so it takes the factor of that day: NSE
does not adjust it on an ex-date (ADR 0094). UNVERIFIED for BSE.

Adjusted prices are not rounded to the tick. The series depends on ``A`` and ``K``: a
backtest deciding on day T must use ``A = T`` and a ``K`` no later than its decision time,
or better, raw prices with the returns of ``bt.data.adjust.returns``.
"""

from __future__ import annotations

import bisect
import datetime as dt
import enum
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from bt.common.timeutil import to_utc
from bt.data.corpactions.store import USABLE_STATUSES, StoredCa
from bt.data.corpactions.subject import CaType

ONE = Decimal(1)
DIVIDEND_TYPES = frozenset({CaType.DIVIDEND, CaType.SPECIAL_DIVIDEND})
_PRICE_COLUMNS = ("open", "high", "low", "close", "last", "vwap")
_SAME = ("turnover_inr", "deliv_pct")  # no corporate action changes these
_DIGITS = 18  # what fits into 64 bits
_SIDES: tuple[Literal["left", "right"], ...] = ("left", "right")


class Mode(enum.StrEnum):
    SPLIT_ONLY = "SPLIT_ONLY"  # every factor except cash dividends
    SPLIT_DIV = "SPLIT_DIV"  # dividends too ("fully adjusted")


@dataclass(frozen=True, slots=True)
class Event:
    """What the adjustment needs of one corporate action."""

    security_id: int
    ca_type: CaType
    ex_date: dt.date
    published_at: dt.datetime
    status: str
    price_factor: Decimal | None = None
    share_factor: Decimal | None = None
    cash_per_share: Decimal | None = None
    ca_id: int | None = None

    @classmethod
    def from_stored(cls, stored: StoredCa) -> Event:
        record = stored.record
        return cls(
            security_id=record.security_id,
            ca_type=record.ca_type,
            ex_date=record.ex_date,
            published_at=record.published_at,
            status=record.factor_status,
            price_factor=record.price_factor,
            share_factor=record.share_factor,
            cash_per_share=record.cash_per_share,
            ca_id=stored.ca_id,
        )

    @property
    def usable(self) -> bool:
        return self.status in USABLE_STATUSES


def events_used(
    events: Iterable[Event], *, as_of: dt.date, knowledge_ts: dt.datetime, mode: Mode
) -> list[Event]:
    """The events that adjust a series as of ``as_of``, known at ``knowledge_ts``."""
    known = to_utc(knowledge_ts)
    return [
        e
        for e in events
        if e.usable
        and e.price_factor is not None
        and e.ex_date <= as_of
        and to_utc(e.published_at) <= known
        and (mode is Mode.SPLIT_DIV or e.ca_type not in DIVIDEND_TYPES)
    ]


class FactorCurve:
    """Cumulative factors of one security: ``at(t)`` covers every event after ``t``."""

    def __init__(self, events: Iterable[Event]) -> None:
        by_date: dict[dt.date, tuple[Decimal, Decimal]] = {}
        for event in events:
            if event.price_factor is None:
                raise ValueError(f"event {event.ca_id} on {event.ex_date} has no price factor")
            price, share = by_date.get(event.ex_date, (ONE, ONE))
            by_date[event.ex_date] = (
                price * event.price_factor,
                share * (event.share_factor if event.share_factor is not None else ONE),
            )
        self._dates = sorted(by_date)
        # _suffix[i] = product over ex-dates from index i on; one past the end is (1, 1).
        self._suffix: list[tuple[Decimal, Decimal]] = [(ONE, ONE)] * (len(self._dates) + 1)
        for i in range(len(self._dates) - 1, -1, -1):
            price, share = by_date[self._dates[i]]
            later_price, later_share = self._suffix[i + 1]
            self._suffix[i] = (price * later_price, share * later_share)

    def at(self, day: dt.date) -> tuple[Decimal, Decimal]:
        """``(CPF, CSF)`` for a price observed on ``day``."""
        return self._suffix[bisect.bisect_right(self._dates, day)]

    def over(self, days: NDArray[np.datetime64]) -> NDArray[np.float64]:
        """``at`` for many days, one row each."""
        dates = np.array(self._dates, dtype="datetime64[D]")
        factors = np.array(self._suffix, dtype=np.float64)
        return np.asarray(factors[np.searchsorted(dates, days, side="right")])


def curves(
    events: Iterable[Event], *, as_of: dt.date, knowledge_ts: dt.datetime, mode: Mode
) -> dict[int, FactorCurve]:
    grouped: dict[int, list[Event]] = defaultdict(list)
    for event in events_used(events, as_of=as_of, knowledge_ts=knowledge_ts, mode=mode):
        grouped[event.security_id].append(event)
    return {security_id: FactorCurve(group) for security_id, group in grouped.items()}


EQ_ADJUSTED_SCHEMA = pa.schema(
    [
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("exchange", pa.string(), nullable=False),
        pa.field("security_id", pa.int64(), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("series", pa.string(), nullable=False),
        pa.field("open", pa.float64(), nullable=False),
        pa.field("high", pa.float64(), nullable=False),
        pa.field("low", pa.float64(), nullable=False),
        pa.field("close", pa.float64(), nullable=False),
        pa.field("last", pa.float64()),
        pa.field("prev_close", pa.float64(), nullable=False),
        pa.field("vwap", pa.float64()),
        pa.field("volume", pa.float64(), nullable=False),
        pa.field("cpf", pa.float64(), nullable=False),  # adjusted price / raw price
        pa.field("csf", pa.float64(), nullable=False),  # adjusted volume / raw volume
        pa.field("turnover_inr", pa.float64(), nullable=False),
        pa.field("deliv_pct", pa.float64()),
    ]
)


def floats(column: pa.ChunkedArray) -> NDArray[np.float64]:
    """The values of a numeric column, NaN for a missing one. Decimals of up to 18 digits
    become the nearest float each, which a cast by Arrow does not give."""
    values = column.combine_chunks()
    if not pa.types.is_decimal128(values.type):
        return np.asarray(values.cast(pa.float64()).to_numpy(zero_copy_only=False))
    if values.type.precision > _DIGITS:
        values = values.cast(pa.decimal128(_DIGITS, values.type.scale))
    data = np.frombuffer(values.buffers()[1], dtype="<i8", offset=16 * values.offset)
    out = data[: 2 * len(values) : 2] / 10.0**values.type.scale
    out[values.is_null().to_numpy(zero_copy_only=False)] = np.nan
    return np.asarray(out)


def adjust_table(
    eq_eod: pa.Table,
    events: Iterable[Event],
    *,
    as_of: dt.date,
    knowledge_ts: dt.datetime,
    mode: Mode,
) -> pa.Table:
    """Canonical ``eq_eod`` rows up to ``as_of``, adjusted. Row order is kept.

    The parameters are recorded in the schema metadata (``as_of``, ``knowledge_ts``,
    ``mode``), because the numbers mean nothing without them.
    """
    by_security = curves(events, as_of=as_of, knowledge_ts=knowledge_ts, mode=mode)
    rows = eq_eod.filter(pc.less_equal(eq_eod.column("trade_date"), as_of))
    days = rows.column("trade_date").to_numpy()
    ids = rows.column("security_id").to_numpy()
    order = np.argsort(ids, kind="stable")
    ends = (np.searchsorted(ids, list(by_security), side, sorter=order) for side in _SIDES)
    factors, before = np.ones((rows.num_rows, 2)), np.ones(rows.num_rows)
    for curve, first, last in zip(by_security.values(), *ends, strict=True):
        mine = order[first:last]
        factors[mine] = curve.over(days[mine])
        before[mine] = curve.over(days[mine] - np.timedelta64(1, "D"))[:, 0]
    out: dict[str, object] = {
        name: rows.column(name) for name in ("trade_date", "exchange", "security_id")
    }
    out["symbol"] = rows.column("symbol").cast(pa.string())
    out["series"] = rows.column("series").cast(pa.string())
    for name in _PRICE_COLUMNS:
        out[name] = pa.array(floats(rows.column(name)) * factors[:, 0], from_pandas=True)
    out["prev_close"] = floats(rows.column("prev_close")) * before
    out["volume"] = rows.column("volume").to_numpy() * factors[:, 1]
    out["cpf"], out["csf"] = factors.T
    for name in _SAME:
        out[name] = pa.array(floats(rows.column(name)), from_pandas=True)
    metadata = {
        "as_of": as_of.isoformat(),
        "knowledge_ts": to_utc(knowledge_ts).isoformat(),
        "mode": mode.value,
    }
    return pa.Table.from_pydict(out, schema=EQ_ADJUSTED_SCHEMA.with_metadata(metadata))
