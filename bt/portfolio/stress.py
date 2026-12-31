"""What it costs to leave the book, and the shocks H1 to H9 (spec 07 s6.2 and s6.4; ticket
P3-12). Losses are positive, as fractions of NAV.

A long-only book is measured against its benchmark: a fall of the whole market is not a
loss there. What has to be sold is still the whole position.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from bt.common.config import LiquidationConfig
from bt.costs.model import impact_fraction
from bt.portfolio.problem import NO_GROUP, Holdings, Inputs
from bt.risk.scenario_config import ExitConfig, HypotheticalConfig

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class Market:
    """What the measures need beside ``Inputs``, per name in its order. What is unknown is
    None (or absent): the scenarios that need it are reported as missing."""

    half_spread: FloatArray
    impact: FloatArray  # y of the cost model
    cost_exponent: float
    index_half_spread: FloatArray  # per index future; without impact, as in ``Costs``
    locked: FloatArray | None = None  # ``locked_share``
    open_interest: FloatArray | None = None  # futures-equivalent, over the market-wide limit
    macro_beta: Mapping[str, FloatArray] = field(default_factory=dict)  # return per unit move
    affiliate_of: IntArray | None = None  # business group a name is close to; NO_GROUP: none


# ------------------------------------------------------------------------- leaving the book


def locked_share(returns: FloatArray, band: FloatArray, config: ExitConfig) -> FloatArray:
    """Per name: share of its trading days in the last ``locked_sessions`` that closed at
    the lower price band, where a holder cannot sell. ``band``: that of each day."""
    recent, bands = returns[-config.locked_sessions :], band[-config.locked_sessions :]
    traded = np.isfinite(recent).sum(axis=0)
    with np.errstate(invalid="ignore"):
        stuck = (recent <= -config.at_band_share * bands).sum(axis=0)
    return np.asarray(stuck / np.maximum(traded, 1), dtype=np.float64)


@dataclass(frozen=True)
class Exit:
    days: FloatArray  # per name, at the participation limit; infinite without volume
    left: float  # share of the book that is still there after ``book_max_days``
    cost: float  # spread and impact
    locked: float  # expected loss in names closed at their lower band


def leave(
    inputs: Inputs,
    book: Holdings,
    market: Market,
    rule: LiquidationConfig,
    *,
    adv_multiple: float = 1.0,
    spread_multiple: float = 1.0,
) -> Exit:
    size = book.cash + np.abs(book.futures)
    daily = rule.adv_participation * adv_multiple * inputs.adv
    with np.errstate(divide="ignore", invalid="ignore"):
        days = np.where(size > 0, size / daily, 0.0)
    total = float(size.sum())
    sold = float(np.minimum(size, rule.book_max_days * daily).sum())
    # a position that fits into one day trades at its own share of the volume
    participation = rule.adv_participation * np.minimum(days, 1.0)
    risk = inputs.risk
    common = ((risk.exposures @ risk.factor_covariance) * risk.exposures).sum(axis=1)
    volatility = np.sqrt(common + risk.specific_variance)
    impact = impact_fraction(participation, volatility, market.impact, market.cost_exponent)
    spread = size @ market.half_spread + np.abs(book.index) @ market.index_half_spread
    locked = 0.0
    if market.locked is not None and inputs.band is not None:
        locked = float((size * inputs.band * market.locked)[~inputs.fno].sum())
    return Exit(
        np.asarray(days, dtype=np.float64),
        1.0 - sold / total if total > 0 else 0.0,
        float(size @ impact + spread_multiple * spread),
        locked,
    )


# --------------------------------------------------------------------------- the scenarios


@dataclass(frozen=True)
class Shock:
    loss: float | None = None  # None: not known (see ``missing``), or not about a loss (H4)
    detail: Mapping[str, float] = field(default_factory=dict)
    missing: tuple[str, ...] = ()  # inputs that are not there


def margin_utilisation(
    inputs: Inputs, book: Holdings, *, multiple: float = 1.0, extra: float = 0.0, largest: int = 0
) -> float:
    """Initial margin over the cash and pledged shares there are to cover it; ``extra``
    margin applies to the ``largest`` single-stock positions."""
    size = np.abs(book.futures)
    margin = multiple * float(inputs.margin @ size + inputs.index_margin @ np.abs(book.index))
    margin += extra * float(np.sort(size)[::-1][:largest].sum())
    credit = 0.0 if inputs.collateral is None else float(inputs.collateral @ book.cash)
    free = 1.0 - float(book.cash.sum()) + credit
    return margin / free if free > 0 else (float("inf") if margin > 0 else 0.0)


def _factor_loss(inputs: Inputs, total: FloatArray, sd: Mapping[str, float]) -> float:
    """Loss when factors move by these multiples of their daily volatility."""
    risk = inputs.risk
    loads = total @ risk.exposures
    volatility = np.sqrt(np.diagonal(risk.factor_covariance))
    return -sum(
        multiple * float(loads[k] * volatility[k])
        for k, multiple in ((risk.factors.index(name), m) for name, m in sd.items())
    )


def hypothetical(
    inputs: Inputs,
    book: Holdings,
    offset: FloatArray,
    dry: Exit,
    market: Market,
    config: HypotheticalConfig,
) -> dict[str, Shock]:
    """``offset``: the benchmark of a long-only book, otherwise zeros. ``dry``: leaving the
    book with the multiples of the config section ``exit``."""
    x = book.net - offset
    total = x + inputs.index_weights @ book.index
    risk, fno = inputs.risk, inputs.fno
    out: dict[str, Shock] = {}

    gap = config.gap_down
    stuck = float(np.abs(x[~fno]).sum())
    if inputs.band is None and stuck > 0:
        out["H1"] = Shock(missing=("price bands",))
    else:
        band = np.zeros(len(x)) if inputs.band is None else inputs.band
        beta = float((inputs.beta * x)[fno].sum())
        beta += float(inputs.beta @ inputs.index_weights @ book.index)
        own = float((np.abs(x) * np.sqrt(risk.specific_variance))[fno].sum())
        loss = -gap.index_move * beta + gap.specific_sd * own + float((band * x)[~fno].sum())
        out["H1"] = Shock(loss, {"cannot_be_sold": stuck, "sessions": gap.locked_sessions})

    shorts = np.sort(np.maximum(-x, 0.0))[::-1]
    out["H2"] = Shock(config.squeeze.move * float(shorts[: config.squeeze.shorts].sum()))

    absent = tuple(name for name in config.factor_crash if name not in risk.factors)
    out["H3"] = (
        Shock(missing=absent) if absent else Shock(_factor_loss(inputs, total, config.factor_crash))
    )

    margin = config.margin_shock
    out["H4"] = Shock(
        detail={
            "margin_utilisation": margin_utilisation(
                inputs,
                book,
                multiple=margin.margin_multiple,
                extra=margin.extra_margin,
                largest=margin.positions,
            )
        }
    )

    size = book.cash + np.abs(book.futures)
    late = float(size[dry.days > config.drought.sessions].sum())
    out["H5"] = Shock(
        dry.cost,
        {"days_to_liquidate": float(dry.days.max(initial=0.0)), "needs_longer": late},
    )

    macro = config.macro
    absent = tuple(name for name in macro.moves if name not in market.macro_beta)
    absent += tuple(name for name in macro.factor_sd if name not in risk.factors)
    out["H6"] = (
        Shock(missing=absent)
        if absent
        else Shock(
            _factor_loss(inputs, total, macro.factor_sd)
            - sum(move * float(market.macro_beta[k] @ total) for k, move in macro.moves.items())
        )
    )

    blow = config.blow_up
    out["H7"] = Shock(
        -blow.long_move * float(x.max(initial=0.0)) + blow.short_move * float(shorts[0])
    )

    shares = np.maximum(book.cash - offset, 0.0)
    out["H8"] = Shock(config.auction.band * float(shares[fno].sum()))

    if inputs.business_group is None:
        out["H9"] = Shock(missing=("business groups",))
    else:
        near = np.full(len(x), NO_GROUP) if market.affiliate_of is None else market.affiliate_of
        losses = {
            int(g): -config.contagion.group_move * float(total[inputs.business_group == g].sum())
            - config.contagion.affiliate_move * float(total[near == g].sum())
            for g in np.unique(inputs.business_group)
            if g != NO_GROUP
        }
        worst = max(losses, key=lambda g: losses[g], default=None)
        out["H9"] = Shock(0.0) if worst is None else Shock(losses[worst], {"group": worst})
    return out
