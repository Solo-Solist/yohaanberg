"""Universes, industries and style exposures of BT-IND1 (spec 07 s5.1 to s5.3).

Row ``t`` uses data up to the close of session ``t`` and explains the return of session
``t + 1``. The spec dates its windows from the day of the return, so "t-21..t-1" there is
the 21 sessions ending on row ``t`` here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bt.factors.price_volume import (
    NO_SECTOR,
    PricePanel,
    carry_forward,
    daily_returns,
    rolling_mean,
    rolling_median_mad,
)
from bt.risk.model_config import RiskModelConfig, UniverseRules

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

YEAR, MONTH = 252, 21
MAX_STALE = 5
NO_GROUP = -1


@dataclass(frozen=True)
class RiskInputs:
    panel: PricePanel  # adjusted closes, traded value, free-float market cap, sectors
    raw_close: FloatArray  # unadjusted close, for the price floor
    macro_of: IntArray  # macro-sector code of each sector code
    excluded: BoolArray | None = None  # surveillance: kept out of the estimation universe
    extra: Mapping[str, FloatArray] = field(default_factory=dict)  # further descriptors

    def __post_init__(self) -> None:
        shape = self.panel.close.shape
        panels: dict[str, NDArray[Any]] = {"raw_close": self.raw_close, **self.extra}
        if self.excluded is not None:
            panels["excluded"] = self.excluded
        for name, values in panels.items():
            if values.shape != shape:
                raise ValueError(f"{name} has shape {values.shape}, expected {shape}")
        if self.panel.sector.max() >= len(self.macro_of):
            raise ValueError("every sector code needs a macro-sector")
        if (self.macro_of < 0).any():
            raise ValueError("macro-sector codes are 0 or more")

    def first(self, rows: int) -> RiskInputs:
        """The inputs as they stood after the first ``rows`` sessions."""
        return RiskInputs(
            self.panel.first(rows),
            self.raw_close[:rows],
            self.macro_of,
            None if self.excluded is None else self.excluded[:rows],
            {name: values[:rows] for name, values in self.extra.items()},
        )


@dataclass(frozen=True)
class Exposures:
    """What the regression and the covariance need. Industry groups are numbered: the
    sectors first (an extra one for names without a sector), then the macro-sectors."""

    ids: tuple[int, ...]
    styles: tuple[str, ...]
    style: FloatArray  # (sessions, names, styles); NaN for a name not modelled that day
    sector: IntArray  # (sessions, names), names without a sector in the extra one
    macro_of: IntArray  # with the extra sector and its own macro-sector
    group: IntArray  # (sessions, names): the industry factor of the name; NO_GROUP: none
    group_of_sector: IntArray  # (sessions, sectors)
    cap: FloatArray
    returns: FloatArray  # excess of the risk-free rate; NaN on a day without a trade
    coverage: BoolArray
    estimation: BoolArray

    @property
    def sectors(self) -> int:
        return len(self.macro_of)

    @property
    def groups(self) -> int:
        return self.sectors + int(self.macro_of.max()) + 1

    @property
    def modelled(self) -> BoolArray:
        out: BoolArray = self.group != NO_GROUP
        return out


# ----------------------------------------------------------------------------- universes


def universes(
    inputs: RiskInputs, returns: FloatArray, rules: UniverseRules
) -> tuple[BoolArray, BoolArray]:
    """Coverage and estimation universe of each session."""
    panel = inputs.panel
    history = np.cumsum(np.isfinite(returns), axis=0)
    price = carry_forward(inputs.raw_close, MAX_STALE)
    value = np.nan_to_num(panel.traded_value)
    adv, _ = rolling_median_mad(value, rules.adv_sessions, rules.adv_sessions)
    with np.errstate(invalid="ignore"):
        coverage = (
            (history >= rules.min_history_sessions)
            & (price >= rules.min_price)
            & (adv >= rules.min_adv_inr)
            & np.isfinite(panel.mcap)
            & (panel.mcap > 0)
        )
        traded = rolling_mean(np.isfinite(panel.close).astype(float), rules.traded_sessions, 1)
        eligible = coverage & (traded >= rules.min_traded_share)
    if inputs.excluded is not None:
        eligible &= ~inputs.excluded
    estimation = np.zeros(coverage.shape, dtype=bool)
    for t in range(len(coverage)):
        names = np.flatnonzero(eligible[t])
        order = np.argsort(-panel.mcap[t, names], kind="stable")
        estimation[t, names[order[: rules.estimation_names]]] = True
    return coverage, estimation


def merge_industries(
    sector: IntArray, cap: FloatArray, macro_of: IntArray, rules: UniverseRules
) -> IntArray:
    """The industry group of every sector on one date, from the estimation names'
    sectors and caps: the sector itself, or its macro-sector where it has fewer than 8
    names or an effective number (of root-cap weights) under 5."""
    sectors = len(macro_of)
    root = np.sqrt(cap)
    count = np.bincount(sector, minlength=sectors)
    total = np.bincount(sector, weights=root, minlength=sectors)
    squares = np.bincount(sector, weights=root**2, minlength=sectors)
    effective = np.divide(total**2, squares, out=np.zeros(sectors), where=squares > 0)
    small = (count < rules.min_industry_names) | (effective < rules.min_industry_effective)
    return np.where(small, sectors + macro_of, np.arange(sectors)).astype(np.int64)


# --------------------------------------------------------------------------- descriptors


def _half_life_weights(window: int, half_life: float | None) -> FloatArray:
    """Weights of a window, oldest first."""
    age = np.arange(window - 1, -1, -1, dtype=np.float64)
    return np.ones(window) if half_life is None else np.asarray(0.5 ** (age / half_life))


def window_sum(
    values: FloatArray, window: int, *, half_life: float | None = None, skip: int = 0
) -> FloatArray:
    """Weighted sum over the ``window`` rows ending ``skip`` rows before each row; a
    missing value adds nothing. Each row is summed on its own, so it does not depend on
    where the data starts."""
    weights = _half_life_weights(window, half_life)
    filled = np.nan_to_num(values)
    out = np.zeros(filled.shape)
    for t in range(skip, len(filled)):
        end = t - skip + 1
        begin = max(0, end - window)
        out[t] = weights[window - (end - begin) :] @ filled[begin:end]
    return out


def market_return(returns: FloatArray, cap: FloatArray, estimation: BoolArray) -> FloatArray:
    """Cap-weighted return of the estimation universe of the session before."""
    out = np.full(len(returns), np.nan)
    for t in range(1, len(returns)):
        names = estimation[t - 1] & np.isfinite(returns[t])
        if names.any():
            out[t] = np.average(returns[t, names], weights=cap[t - 1, names])
    return out


def price_descriptors(
    panel: PricePanel, returns: FloatArray, market: FloatArray, min_share: float
) -> dict[str, FloatArray]:
    """The descriptors that need prices, volumes and market caps only. ``returns`` and
    ``market`` are in excess of the risk-free rate."""
    log_returns = np.log1p(returns)
    have = np.isfinite(returns).astype(np.float64)

    def enough(values: FloatArray, window: int, skip: int = 0) -> FloatArray:
        count = window_sum(have, window, skip=skip)
        return np.where(count >= min_share * window, values, np.nan)

    out: dict[str, FloatArray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["LNCAP"] = np.log(panel.mcap)
        m = np.broadcast_to(market[:, None], returns.shape)
        both = np.isfinite(returns) & np.isfinite(m)
        y, x = np.where(both, returns, np.nan), np.where(both, m, np.nan)

        def decayed(values: FloatArray, half_life: float) -> FloatArray:
            return window_sum(values, YEAR, half_life=half_life)

        weight = decayed(both.astype(np.float64), 63)
        mean_y, mean_x = decayed(y, 63) / weight, decayed(x, 63) / weight
        var_x = decayed(x * x, 63) / weight - mean_x**2
        var_y = decayed(y * y, 63) / weight - mean_y**2
        beta = (decayed(x * y, 63) / weight - mean_x * mean_y) / var_x
        paired = window_sum(both.astype(np.float64), YEAR) >= min_share * YEAR
        out["BETA"] = np.where(paired, beta, np.nan)
        out["HSIGMA"] = np.where(paired, np.sqrt(np.maximum(var_y - beta**2 * var_x, 0.0)), np.nan)

        weight = decayed(have, 42)
        mean = decayed(returns, 42) / weight
        spread = decayed(returns**2, 42) / weight - mean**2
        out["DASTD"] = enough(np.sqrt(np.maximum(spread, 0.0)), YEAR)

        span = YEAR - MONTH
        out["RSTR"] = enough(
            window_sum(log_returns, span, half_life=126, skip=MONTH - 1), span, MONTH - 1
        )
        out["STREV"] = enough(window_sum(log_returns, MONTH), MONTH)

        cumulative = np.stack([window_sum(log_returns, MONTH * k) for k in range(1, 13)])
        out["CMRA"] = enough(cumulative.max(axis=0) - cumulative.min(axis=0), YEAR)

        turnover = panel.traded_value / panel.mcap
        for name, months in (("STOM", 1), ("STOQ", 3), ("STOA", 12)):
            window = months * MONTH
            level = np.log(window_sum(turnover, window) / months)
            out[name] = enough(np.where(np.isfinite(level), level, np.nan), window)
    return out


# --------------------------------------------------------------------- style exposures


def standardise_exposure(values: FloatArray, estimation: BoolArray, cap: FloatArray) -> FloatArray:
    """Cap-weighted mean 0 and equal-weighted standard deviation 1 over the estimation
    names; the same shift and scale for the others."""
    names = estimation & np.isfinite(values)
    if names.sum() < 2 or np.ptp(values[names]) == 0:
        return np.full(values.shape, np.nan)
    centre = np.average(values[names], weights=cap[names])
    return np.asarray((values - centre) / values[names].std(), dtype=np.float64)


def _fitted(design: FloatArray, y: FloatArray, weights: FloatArray, at: FloatArray) -> FloatArray:
    root = np.sqrt(weights)
    slopes, *_ = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)
    return np.asarray(at @ slopes, dtype=np.float64)


def style_exposures_of_day(
    raw: Mapping[str, FloatArray],
    names: BoolArray,
    estimation: BoolArray,
    group: IntArray,
    cap: FloatArray,
    config: RiskModelConfig,
) -> FloatArray:
    """``(names, styles)`` for one date; NaN outside ``names``. Each descriptor is
    standardised, its errors (beyond 10 sd) set to missing, winsorised at 3 sd, and its
    missing values filled from a regression on industry and size. Then the factor is
    built, made orthogonal where configured (cap-weighted), and standardised again."""
    rule = config.exposures
    index = np.flatnonzero(names)
    inside, caps = estimation[index], cap[index]
    _, code = np.unique(group[index], return_inverse=True)
    dummies = np.eye(code.max() + 1)[code]

    def prepare(values: FloatArray) -> FloatArray:
        z = standardise_exposure(values, inside, caps)
        z = np.where(np.abs(z) > rule.error_sd, np.nan, z)
        z = standardise_exposure(z, inside, caps)
        return standardise_exposure(np.clip(z, -rule.winsor_sd, rule.winsor_sd), inside, caps)

    built: dict[str, FloatArray] = {}
    size = prepare(raw["LNCAP"][index])
    design = np.column_stack([dummies, size])
    for style in config.active_styles:
        total = np.zeros(len(index))
        for name, weight in style.descriptors.items():
            z = prepare(size**3 if name == "SIZE_CUBED" else raw[name][index])
            missing = ~np.isfinite(z)
            if missing.any():
                fit = inside & ~missing
                if fit.sum() <= design.shape[1]:
                    z = np.where(missing, 0.0, z)
                else:
                    z[missing] = _fitted(design[fit], z[fit], np.sqrt(caps[fit]), design[missing])
            total += weight * z
        if style.orthogonal_to:
            others = np.column_stack(
                [np.ones(len(index)), *(built[other] for other in style.orthogonal_to)]
            )
            total = total - _fitted(others[inside], total[inside], caps[inside], others)
            total = np.clip(
                standardise_exposure(total, inside, caps), -rule.winsor_sd, rule.winsor_sd
            )
        built[style.name] = np.nan_to_num(standardise_exposure(total, inside, caps))
    out = np.full((len(names), len(built)), np.nan)
    out[index] = np.column_stack(list(built.values()))
    return out


def build_exposures(inputs: RiskInputs, config: RiskModelConfig) -> Exposures:
    panel = inputs.panel
    raw_returns, _ = daily_returns(panel.close, MAX_STALE)
    coverage, estimation = universes(inputs, raw_returns, config.universe)
    returns = raw_returns - panel.risk_free[:, None]
    market = market_return(returns, panel.mcap, estimation)
    descriptors = {
        **price_descriptors(panel, returns, market, config.exposures.min_window_share),
        **inputs.extra,
    }
    needed = {d for style in config.active_styles for d in style.descriptors} - {"SIZE_CUBED"}
    absent = sorted(needed - set(descriptors))
    if absent:
        raise ValueError(f"no values for descriptors {absent}")

    macro_of = np.append(inputs.macro_of, inputs.macro_of.max() + 1).astype(np.int64)
    sector = np.where(panel.sector == NO_SECTOR, len(macro_of) - 1, panel.sector).astype(np.int64)
    rows, names = panel.close.shape
    active = config.active_styles
    style = np.full((rows, names, len(active)), np.nan)
    group = np.full((rows, names), NO_GROUP, dtype=np.int64)
    group_of_sector = np.tile(np.arange(len(macro_of), dtype=np.int64), (rows, 1))
    for t in range(rows):
        inside = estimation[t]
        if inside.sum() <= len(active) + 2:
            continue
        cap = panel.mcap[t]
        group_of_sector[t] = merge_industries(
            sector[t, inside], cap[inside], macro_of, config.universe
        )
        own = group_of_sector[t][sector[t]]
        # a name whose industry has no estimation name has no factor to stand on
        usable = coverage[t] & np.isin(own, own[inside])
        group[t, usable] = own[usable]
        style[t] = style_exposures_of_day(
            {name: descriptors[name][t] for name in needed | {"LNCAP"}},
            usable,
            inside,
            group[t],
            cap,
            config,
        )
    return Exposures(
        panel.ids,
        tuple(s.name for s in active),
        style,
        sector,
        macro_of,
        group,
        group_of_sector,
        panel.mcap,
        returns,
        coverage,
        estimation,
    )
