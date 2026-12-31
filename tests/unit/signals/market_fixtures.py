"""A made-up market the way the evening run stores it: prices, index levels, share counts
and dated facts (P4-03). Each share has a drift that changes slowly, so past winners go on
winning a little and there is something for the signals to find."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from bt.common.calendars import TradingCalendar
from bt.common.timeutil import IST, to_utc
from bt.data.adjust.config import load_adjustment
from bt.data.adjust.engine import Event
from bt.data.corpactions.subject import CaType
from bt.data.master.identifiers import Attr
from bt.data.master.index_membership import Interval
from bt.data.master.timeline import AttrRow, Period
from bt.data.portal import DataPortal, PortalView, load_portal
from bt.data.store.canonical import EQ_EOD_SCHEMA, EQ_SIZE_SCHEMA, INDEX_EOD_SCHEMA
from bt.signals.core import SignalsConfig
from bt.signals.panels import PanelsConfig
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import INGESTED, event

FloatArray = NDArray[np.float64]
CONFIG = PanelsConfig.load(CONFIG_DIR)
PORTAL, ADJUSTMENT = load_portal(CONFIG_DIR), load_adjustment(CONFIG_DIR)
SPEC = SignalsConfig.load(CONFIG_DIR)
# Half of the spec's months, or the market of these tests would need six years.
SHORT = replace(
    SPEC,
    factors=SPEC.factors.model_copy(
        update={"linear": SPEC.factors.linear.model_copy(update={"min_months": 12})}
    ),
    calibration=SPEC.calibration.model_copy(
        update={
            "expected_return": SPEC.calibration.expected_return.model_copy(
                update={"min_ic_months": 3}
            ),
            "probabilities": SPEC.calibration.probabilities.model_copy(update={"min_points": 100}),
        }
    ),
)
LAST = dt.date(2026, 12, 29)
SECTORS = ("Financial Services", "Information Technology", "Healthcare", "Capital Goods")
EVENING = dt.time(20, 30)


def evening(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, EVENING, tzinfo=IST)


def long_table(schema: pa.Schema, keep: NDArray[np.bool_], **columns: Any) -> pa.Table:
    """One row for each marked cell of a (sessions, securities) grid. A column is a grid, or
    one value for all rows; what is not given is missing."""
    cells = np.nonzero(keep)
    out = []
    for one in schema:
        value = columns.get(one.name)
        if isinstance(value, np.ndarray):
            array = pa.array(np.broadcast_to(value, keep.shape)[cells], from_pandas=True)
        else:
            array = pa.repeat(pa.scalar(value, one.type), len(cells[0]))
        out.append(array.cast(one.type))
    return pa.Table.from_arrays(out, schema=schema)


@dataclass
class Market:
    """Panels are (sessions, securities); prices are the raw ones, NaN without a trade."""

    calendar: TradingCalendar
    days: tuple[dt.date, ...]
    ids: tuple[int, ...]
    close: FloatArray
    high: FloatArray
    low: FloatArray
    prev_close: FloatArray
    value: FloatArray  # rupees traded
    delivery: FloatArray  # percent
    shares: FloatArray  # NaN: not in the file of the day
    levels: dict[str, FloatArray]
    facts: list[AttrRow]
    members: list[Interval]
    events: list[Event] = field(default_factory=list)
    at_band: FloatArray | None = None  # +1 upper, -1 lower, 0 neither; None: not known
    series: NDArray[np.str_] | None = None
    opening: dict[tuple[int, int], float] = field(default_factory=dict)  # else the close

    def fact(
        self,
        j: int,
        attr: Attr,
        value: str,
        start: int = 0,
        end: int | None = None,
        *,
        told: int | None = None,
    ) -> None:
        """A dated fact of security ``j``, from row ``start`` until row ``end``."""
        days = (*self.days, self.calendar.next_session(self.days[-1]))
        period = Period(days[start], None if end is None else days[end])
        published = to_utc(evening(days[start if told is None else told]))
        self.facts.append(AttrRow(self.ids[j], attr, value, period, published))

    def opens(self, j: int, row: int, share: float) -> None:
        """The first price of ``row`` is ``share`` of the last close before it."""
        closes = self.close[:row, j]
        self.opening[row, j] = closes[np.isfinite(closes)][-1] * share

    @property
    def open(self) -> FloatArray:
        prices = self.close.copy()
        for cell, price in self.opening.items():
            prices[cell] = price
        return np.round(prices, 2)

    def split(self, j: int, row: int, parts: int) -> None:
        """Every share becomes ``parts`` shares at the open of ``row``."""
        for prices in (self.close, self.high, self.low):
            prices[row:, j] = np.round(prices[row:, j] / parts, 2)
        self.prev_close[row + 1 :, j] = np.round(self.prev_close[row + 1 :, j] / parts, 2)
        self.shares[row:, j] *= parts
        ratio = str(Decimal(1) / parts)
        self.events.append(event(self.ids[j], CaType.SPLIT, self.days[row], r=ratio, m=str(parts)))

    def dividend(self, j: int, row: int, share: str) -> None:
        """The price falls by ``share`` of itself at the open of ``row``."""
        for prices in (self.close, self.high, self.low):
            prices[row:, j] = np.round(prices[row:, j] * (1 - float(share)), 2)
        self.prev_close[row + 1 :, j] = np.round(
            self.prev_close[row + 1 :, j] * (1 - float(share)), 2
        )
        ratio = str(1 - Decimal(share))
        self.events.append(
            event(self.ids[j], CaType.DIVIDEND, self.days[row], r=ratio, cash="1.00")
        )

    def quiet(self, j: int, rows: slice) -> None:
        """No trade in these sessions."""
        for panel in (self.close, self.high, self.low, self.prev_close, self.value, self.delivery):
            panel[rows, j] = np.nan

    def tables(self) -> dict[str, pa.Table]:
        day = np.array(self.days, dtype="datetime64[D]")[:, None]
        same = {"trade_date": day, "exchange": "NSE", "ingested_at": INGESTED}
        ids = np.array(self.ids)
        band = self.at_band
        codes = np.array(list(self.levels))
        levels = np.column_stack(list(self.levels.values()))
        return {
            "eq_eod": long_table(
                EQ_EOD_SCHEMA,
                np.isfinite(self.close),
                **same,
                security_id=ids,
                symbol=np.array([f"S{i}" for i in self.ids]),
                series="EQ" if self.series is None else self.series,
                open=self.open,
                high=np.round(self.high, 2),
                low=np.round(self.low, 2),
                close=np.round(self.close, 2),
                prev_close=np.round(self.prev_close, 2),
                volume=np.nan_to_num(self.value / self.close).astype(np.int64),
                turnover_inr=np.round(self.value, 2),
                deliv_pct=self.delivery,
                exch_token=ids + 5000,
                source_format="TEST",
            ),
            "eq_size": long_table(
                EQ_SIZE_SCHEMA,
                np.isfinite(self.shares),
                **same,
                security_id=ids,
                face_value=Decimal(10),
                shares=np.nan_to_num(self.shares).astype(np.int64),
                mcap_inr=Decimal(1),
                upper_band_hit=None if band is None else band == 1,
                lower_band_hit=None if band is None else band == -1,
            ),
            "index_eod": long_table(
                INDEX_EOD_SCHEMA,
                np.isfinite(levels),
                **same,
                index_code=codes,
                close=np.round(levels, 2),
            ),
        }

    def portal(self) -> DataPortal:
        tables = self.tables()
        return DataPortal(
            eq_eod=tables.pop("eq_eod"),
            daily=tables,
            calendar=self.calendar,
            config=PORTAL,
            adjustment=ADJUSTMENT,
            snapshot="made-up",
            events=self.events,
            memberships={"NIFTY500": self.members},
            facts=self.facts,
        )

    def view(self, row: int = -1) -> PortalView:
        """The evening of a session."""
        return self.portal().at(evening(self.days[row]))


def made_up(
    calendar: TradingCalendar,
    *,
    rows: int = 300,
    names: int = 40,
    lists: int = 30,
    seed: int = 1,
    drift: float = 0.0008,
) -> Market:
    """``lists``: the last sessions for which there are lists of members and market caps."""
    rng = np.random.default_rng(seed)
    days = calendar.sessions_in_range(calendar.shift(LAST, 1 - rows), LAST)
    ids = tuple(range(101, 101 + names))
    sector = np.arange(names) % len(SECTORS)
    broad = rng.normal(0.0004, 0.009, (rows, 1))
    groups = rng.normal(0.0, 0.005, (rows, len(SECTORS)))
    keep = 0.5 ** (1 / 200)  # half of a drift is left after 200 sessions
    own = np.empty((rows, names))
    own[0] = rng.normal(0.0, drift, names)
    for t in range(1, rows):
        own[t] = keep * own[t - 1] + rng.normal(0.0, drift * np.sqrt(1 - keep**2), names)
    returns = rng.uniform(0.7, 1.3, names) * broad + groups[:, sector] + own
    returns += rng.normal(0.0, 0.014, (rows, names))
    close = np.round(rng.uniform(100, 3000, names) * np.exp(np.cumsum(returns, axis=0)), 2)
    before = np.vstack([close[:1] / np.exp(returns[:1]), close[:-1]])
    reach = np.abs(rng.normal(0.0, 0.006, (2, rows, names)))
    shares = np.tile(rng.integers(20_000_000, 900_000_000, names).astype(float), (rows, 1))
    mcap = close * shares
    levels = {
        code: 20_000 * (mcap[:, :many] / mcap[:1, :many]).mean(axis=1)
        for code, many in (("NIFTY500", names), ("NIFTY50", names // 4))
    }
    levels["INDIAVIX"] = np.full(rows, 14.0)
    first = rows - lists
    shares[:first] = np.nan
    market = Market(
        calendar,
        days,
        ids,
        close,
        np.maximum(close, before) * (1 + reach[0]),
        np.minimum(close, before) * (1 - reach[1]),
        before,
        rng.uniform(2e8, 5e9, names) * rng.lognormal(0.0, 0.3, (rows, names)),
        rng.uniform(20, 80, (rows, names)),
        shares,
        levels,
        [],
        [
            Interval("NIFTY500", security_id, days[first], None, False, None)
            for security_id in ids[: names - 2]
        ],
    )
    for j in range(names):
        if j != 1:
            market.fact(j, Attr.FO_ELIGIBLE, "1")
        market.fact(j, Attr.SECTOR, SECTORS[sector[j]], first)
        market.fact(j, Attr.NSE_SYMBOL, f"S{ids[j]}")
        market.fact(j, Attr.PRICE_BAND, "0.2" if j == 1 else "NONE", first)
    return market
