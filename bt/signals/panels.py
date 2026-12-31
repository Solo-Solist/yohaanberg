"""The market as the signals and the risk model read it, from a portal view (ticket P4-03).

``read_panels`` turns what was known at one decision time into panels with one row per
session and one column per security. The securities are those that were ever in the universe,
those with a sector, and what the book holds.

NSE keeps no history of some lists, so the panels fill it like this (ADR 0066, part 4):

- The members of the index are known from the first list on. Before it the universe is the
  shares with a future on them, which every day's file of derivatives names.
- Before its first list a share has the sector of that list, and before the first file with
  market caps the number of shares of that file, corrected for splits.

A share is ``doubtful`` for a year after a change of its prices that nobody has explained: its
returns are wrong until somebody does (``bt.jobs.corporate_actions``).

NSE says how much of a day's trades was delivered only near midnight, after the decision of
that day (ADR 0094), so the deliveries are those of the session before.
"""

from __future__ import annotations

import datetime as dt
from bisect import bisect_left
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Annotated, Self

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pydantic import Field, model_validator

from bt.common.config import ConfigModel, UniverseConfig, load_yaml_model
from bt.common.errors import DataNotAvailable
from bt.data.adjust.engine import Event, floats
from bt.data.master.identifiers import Attr
from bt.data.master.timeline import AttrRow, Period
from bt.data.portal import PortalView
from bt.eval.prices import forward_fill
from bt.factors.config import PriceVolumeConfig, load_factors
from bt.factors.preprocess import CrossSection
from bt.factors.price_volume import (
    NO_SECTOR,
    YEAR,
    BoolArray,
    FloatArray,
    IntArray,
    Moments,
    PricePanel,
    carry_forward,
    daily_returns,
    rolling_mean,
    rolling_median,
)
from bt.risk.exposures import RiskInputs

BROAD, LARGE = "NIFTY500", "NIFTY50"
REBASED = 0.21  # no share opens further from its last close than its price band, 20% at most
# The attributes that hold the stages of each surveillance framework.
STAGES = {
    "ASM": (Attr.SURV_ASM_LT, Attr.SURV_ASM_ST),
    "GSM": (Attr.SURV_GSM,),
    "ESM": (Attr.SURV_ESM,),
}
_PRICES = (
    "open", "high", "low", "close", "prev_close", "cpf", "csf", "turnover_inr", "deliv_pct",
)  # fmt: skip


# ------------------------------------------------------------------------------ config


def _plain(name: str) -> str:
    return " ".join(name.replace(",", " ").casefold().split())


class SectorsConfig(ConfigModel):
    macro_sectors: Annotated[dict[str, tuple[str, ...]], Field(min_length=1)]
    financial: tuple[str, ...]

    @model_validator(mode="after")
    def _each_once(self) -> Self:
        if len(self.codes) != len(self.names):
            raise ValueError("a sector is listed twice")
        if unknown := set(self.financial) - set(self.names):
            raise ValueError(f"financial: no such sector {sorted(unknown)}")
        return self

    @cached_property
    def names(self) -> tuple[str, ...]:
        """The number of a sector is its place here."""
        return tuple(name for group in self.macro_sectors.values() for name in group)

    @cached_property
    def codes(self) -> dict[str, int]:
        """By ``_plain`` name."""
        return {_plain(name): number for number, name in enumerate(self.names)}

    @cached_property
    def macro_of(self) -> IntArray:
        """The number of the macro-sector of each sector."""
        sizes = [len(group) for group in self.macro_sectors.values()]
        return np.repeat(np.arange(len(sizes)), sizes)


class Rate(ConfigModel):
    start: dt.date
    percent: Annotated[float, Field(ge=0, lt=30)]


class RiskFreeConfig(ConfigModel):
    rates: Annotated[tuple[Rate, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _rising(self) -> Self:
        starts = [rate.start for rate in self.rates]
        if starts != sorted(set(starts)):
            raise ValueError("rates must be in the order of their dates, one a day")
        return self

    def per_session(self, days: Sequence[dt.date]) -> FloatArray:
        starts = np.array([rate.start for rate in self.rates], dtype="datetime64[D]")
        rows = np.searchsorted(starts, np.array(days, dtype="datetime64[D]"), side="right") - 1
        if rows[0] < 0:
            raise DataNotAvailable(f"config/risk_free.yaml has no rate for {days[0]}")
        yields = np.array([rate.percent for rate in self.rates])
        return np.asarray(yields[rows] / 100.0 / YEAR)


@dataclass(frozen=True)
class PanelsConfig:
    universe: UniverseConfig
    sectors: SectorsConfig
    risk_free: RiskFreeConfig
    factors: PriceVolumeConfig

    @classmethod
    def load(cls, config_dir: Path) -> PanelsConfig:
        return cls(
            load_yaml_model(config_dir / "universe.yaml", UniverseConfig),
            load_yaml_model(config_dir / "sectors.yaml", SectorsConfig),
            load_yaml_model(config_dir / "risk_free.yaml", RiskFreeConfig),
            load_factors(config_dir).price_volume,
        )


# ------------------------------------------------------------------------------ panels


@dataclass(frozen=True)
class Panels:
    """Row ``t`` is what was known on the evening of session ``t``."""

    risk: RiskInputs
    fno: BoolArray  # there was a future on the share
    doubtful: BoolArray  # its prices of the last year may be wrong
    config: PanelsConfig
    strange_sectors: tuple[str, ...]  # names that config/sectors.yaml does not have

    @property
    def panel(self) -> PricePanel:
        return self.risk.panel

    @cached_property
    def returns(self) -> FloatArray:
        return daily_returns(self.panel.close, self.config.factors.max_stale_sessions)[0]

    @cached_property
    def beta(self) -> FloatArray:
        """To the broad index, over a year."""
        moments = Moments(self.returns, self.panel.market[:, None])
        return moments.fit(YEAR, self.config.factors.min_obs(YEAR))[1]

    @cached_property
    def sections(self) -> tuple[CrossSection, ...]:
        """What the preprocessing of the factors needs of each session."""
        panel, sectors = self.panel, self.config.sectors
        groups = [*sectors.macro_sectors]
        # An unknown sector is number -1: the last place.
        names = np.array([*sectors.names, ""], dtype=object)
        parents = np.array([*(groups[i] for i in sectors.macro_of), ""], dtype=object)
        financial = np.isin(names.astype(str), sectors.financial)
        size = np.log(panel.mcap)
        return tuple(
            CrossSection(
                day,
                panel.ids,
                panel.universe[t],
                tuple(names[panel.sector[t]]),
                tuple(parents[panel.sector[t]]),
                size[t],
                self.beta[t],
                financial[panel.sector[t]],
            )
            for t, day in enumerate(panel.sessions)
        )


class _Grid:
    """Sessions by securities."""

    def __init__(self, days: Sequence[dt.date], ids: Sequence[int]) -> None:
        self.days, self.ids = np.array(days, dtype="datetime64[D]"), np.array(ids, dtype=np.int64)
        self.shape = (len(days), len(ids))

    def values(self, rows: pa.Table, column: str) -> FloatArray:
        """NaN where there is no row or no value. Rows of other securities are left out."""
        rows = rows.filter(pc.is_in(rows.column("security_id"), pa.array(self.ids)))
        out = np.full(self.shape, np.nan)
        t = np.searchsorted(self.days, rows.column("trade_date").to_numpy())
        j = np.searchsorted(self.ids, rows.column("security_id").to_numpy())
        out[t, j] = floats(rows.column(column))
        return out

    def codes(self, periods: Iterable[tuple[int, Period, int]], none: int) -> IntArray:
        """A number for each security and session that a period covers."""
        out = np.full(self.shape, none, dtype=np.int64)
        place = {security_id: j for j, security_id in enumerate(self.ids.tolist())}
        days = self.days.tolist()
        for security_id, period, code in periods:
            if security_id in place:
                end = None if period.end is None else bisect_left(days, period.end)
                out[bisect_left(days, period.start) : end, place[security_id]] = code
        return out

    def flags(self, periods: Iterable[tuple[int, Period]]) -> BoolArray:
        return np.asarray(self.codes(((i, period, 1) for i, period in periods), 0) == 1)

    def days_of(self, marks: Iterable[tuple[int, dt.date]]) -> BoolArray:
        """One session for each mark: that of its date, or the first one after it."""
        out = np.zeros(self.shape, dtype=bool)
        place = {security_id: j for j, security_id in enumerate(self.ids.tolist())}
        days = self.days.tolist()
        for security_id, day in marks:
            if security_id in place and days[0] <= day <= days[-1]:
                out[bisect_left(days, day), place[security_id]] = True
        return out


def _periods(facts: Iterable[AttrRow]) -> list[tuple[int, Period]]:
    return [(fact.security_id, fact.period) for fact in facts]


def _since_ever(facts: Iterable[AttrRow]) -> list[AttrRow]:
    """The first value of each security holds for the time before it too."""
    seen: set[int] = set()
    out = []
    for fact in sorted(facts, key=lambda fact: (fact.security_id, fact.period.start)):
        if fact.security_id not in seen:
            fact = replace(fact, period=Period(dt.date.min, fact.period.end))
        seen.add(fact.security_id)
        out.append(fact)
    return out


def _doubtful(
    grid: _Grid, events: Collection[Event], first: FloatArray, last: FloatArray
) -> BoolArray:
    """``first``: the opening price. ``last``: the close, both without splits."""
    known, undecided = (
        grid.days_of((e.security_id, e.ex_date) for e in some)
        for some in (events, [e for e in events if e.status == "pending_review"])
    )
    with np.errstate(invalid="ignore"):
        moved = np.abs(first[1:] / forward_fill(last)[:-1] - 1.0) > REBASED
    undecided[1:] |= moved & ~known[1:]
    return np.asarray(rolling_mean(undecided.astype(np.float64), YEAR, 1) > 0)


def _index_returns(view: PortalView, name: str, days: Sequence[dt.date]) -> FloatArray:
    """Of every session after the first. Labels cannot span a missing one."""
    levels = view.daily("index_eod", len(days))
    mine = levels.filter(pc.equal(levels.column("index_code").cast(pa.string()), name))
    level = dict(
        zip(mine.column("trade_date").to_pylist(), floats(mine.column("close")), strict=True)
    )
    if lost := [day for day in days if day not in level]:
        raise DataNotAvailable(f"no level of {name} on {lost[-1]}")
    closes = np.array([level[day] for day in days])
    return np.concatenate([[np.nan], closes[1:] / closes[:-1] - 1.0])


def tradable(
    member: BoolArray,
    excluded: BoolArray,
    value: FloatArray,
    at_band: FloatArray,
    config: UniverseConfig,
) -> BoolArray:
    """The universe of each session (spec 04 D1). ``value``: rupees traded, 0 on a day
    without a trade, NaN before the first one. ``at_band``: 1 on a day the price was at its
    band, else 0, NaN on a day without a trade."""
    rules = config.tradable
    traded = np.cumsum(np.isfinite(at_band), axis=0)
    window = rules.traded_value_median_window_sessions
    with np.errstate(invalid="ignore"):
        return np.asarray(
            member
            & ~excluded
            & (traded >= rules.min_history_sessions)
            & (rolling_median(value, window, window) >= rules.min_median_traded_value_inr)
            & (
                rolling_mean(at_band, rules.circuit_hit_lookback_sessions, 1)
                < rules.max_circuit_hit_ratio
            )
        )


def read_panels(
    view: PortalView,
    config: PanelsConfig,
    held: Collection[int] = (),
    sessions: int | None = None,
) -> Panels:
    """The panels up to the session of ``view``, of the last ``sessions`` where a number is
    given, with the securities of ``held`` in any case."""
    days = view.sessions()[-(sessions or 0) :]
    if len(days) < 2:
        raise DataNotAvailable(f"no two sessions with prices up to {view.session}")
    after = (*days[1:], view.following)
    sectors, futures = view.facts(Attr.SECTOR), view.facts(Attr.FO_ELIGIBLE)
    members = [
        (one.security_id, Period(one.start, one.end))
        for one in view.members(config.universe.research.index_membership)
        if not one.is_dummy
    ]
    wanted = {fact.security_id for fact in (*sectors, *futures)}
    wanted.update(held, (security_id for security_id, _ in members))
    bars = view.bars(sorted(wanted), ("series", *_PRICES), len(days))
    bars = bars.filter(pc.field("series").isin(config.universe.research.series))
    ids = np.unique(bars.column("security_id").to_numpy()).tolist()
    if lost := set(held) - set(ids):
        raise DataNotAvailable(f"no price of the securities {sorted(lost)}, which the book holds")

    grid = _Grid(days, ids)
    first, high, low, close, before, cpf, csf, value, delivery = (
        grid.values(bars, name) for name in _PRICES
    )
    traded = np.isfinite(close)
    if not traded[-1].any():
        raise DataNotAvailable(f"no prices of {days[-1]}")
    listed = np.logical_or.accumulate(traded)
    value = np.where(listed, np.nan_to_num(value), np.nan)  # a day without a trade counts as 0
    raw_close = close / cpf

    size = view.daily("eq_size", len(days))
    # Shares and prices as they would be without splits, so that either can be carried on.
    shares = grid.values(size, "shares") * forward_fill(csf[::-1])[::-1]
    shares = forward_fill(forward_fill(shares)[::-1])[::-1]
    whole = raw_close / csf
    price = carry_forward(whole, config.factors.max_stale_sessions)
    doubtful = _doubtful(grid, view.events(), first / cpf / csf, whole)

    reported = [grid.values(size, name) for name in ("upper_band_hit", "lower_band_hit")]
    at_band = np.fmax(*reported)
    # Where NSE did not say: one price all day, and not the one of the day before.
    at_band = np.where(np.isfinite(at_band), at_band, (high == low) & (close != before))
    at_band[~traded] = np.nan

    stage = {
        name: np.any(
            [_Grid(after, ids).flags(_periods(view.facts(attr))) for attr in attrs], axis=0
        )
        for name, attrs in STAGES.items()
    }
    fno = grid.flags(_periods(futures))
    member = grid.flags(members)
    if config.universe.research.include_fno_eligible:
        member |= fno
    watched = np.any(
        [stage[name] for name in config.universe.tradable.exclude_surveillance], axis=0
    )

    codes = config.sectors.codes
    panel = PricePanel(
        sessions=days,
        ids=tuple(ids),
        close=close,
        traded_value=value,
        delivery_pct=np.vstack([np.full((1, len(ids)), np.nan), delivery[:-1]]),
        mcap=shares * price,
        sector=grid.codes(
            (
                (fact.security_id, fact.period, codes.get(_plain(fact.value), NO_SECTOR))
                for fact in _since_ever(sectors)
            ),
            NO_SECTOR,
        ),
        universe=tradable(member, watched | doubtful, value, at_band, config.universe),
        market=_index_returns(view, BROAD, days),
        large_cap=_index_returns(view, LARGE, days),
        risk_free=config.risk_free.per_session(days),
        next_session=view.following,
    )
    excluded = np.any([*stage.values()], axis=0)
    return Panels(
        RiskInputs(panel, raw_close, config.sectors.macro_of, excluded | doubtful),
        fno,
        doubtful,
        config,
        tuple(sorted({f.value for f in sectors if _plain(f.value) not in codes})),
    )
