"""How large the book may be and how capital is split between sleeves (spec 07 s4; ticket
P3-11).

``size_book`` gives the exposure for the next session, a number from 0 to 1: the
volatility scale times the drawdown multiplier times the Kelly ceiling. It goes into
``Inputs.exposure``, and the optimiser shrinks every limit on the size of the book by it.
``allocate`` splits capital between sleeves by risk budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.common.config import RiskConfig, SleeveConfig
from bt.risk.covariance import decay
from bt.risk.model import SESSIONS_PER_YEAR, Snapshot

FloatArray = NDArray[np.float64]


def drawdown_multiplier(nav: FloatArray, floor: float, lowest: float) -> FloatArray:
    """Grossman and Zhou: per day, the cushion above the floor (``floor`` times the
    highest NAV so far) as a share of its full size, at least ``lowest``. Days first;
    ``nav`` must be free of deposits and withdrawals."""
    if not (np.isfinite(nav) & (nav > 0)).all():
        raise ValueError("the NAV must be positive on every day")
    peak = np.maximum.accumulate(nav, axis=0)
    cushion = (nav - floor * peak) / ((1.0 - floor) * peak)
    return np.asarray(np.clip(cushion, lowest, 1.0), dtype=np.float64)


def kelly_share(sharpe: float, target: float, fraction: float) -> float:
    """Share of the volatility target that stays within ``fraction`` of full Kelly, whose
    volatility equals the Sharpe ratio. ``sharpe``: annual, after costs, shrunk."""
    return min(max(fraction * sharpe, 0.0) / target, 1.0)


@dataclass(frozen=True)
class Exposure:
    scale: float  # volatility target, smoothed
    drawdown: float
    kelly: float
    limits: float = 1.0  # further cut for VaR, stress and margin (``limits.plan_day``)

    @property
    def total(self) -> float:
        return self.scale * self.drawdown * self.kelly * self.limits


def size_book(
    weights: FloatArray,
    risk: Snapshot,
    recent: FloatArray,
    nav: FloatArray,
    sharpe: float,
    previous: Exposure | None,
    config: RiskConfig,
) -> Exposure:
    """The exposure for the next session.

    ``weights``: the book as it stands, index futures looked through, in the name order
    of ``risk``; for a long-only book less the benchmark, with ``nav`` relative to the
    benchmark too. ``recent``: daily returns of the same names, oldest first (a missing
    one counts as 0). ``previous``: the exposure this book was built with.

    The volatility is that of the book at full size, the current one over the exposure it
    was built with. Otherwise a cut would look like calm and be scaled back up."""
    sizing = config.sizing
    rule = sizing.volatility_scale
    target = (
        config.long_only.tracking_error_annual.soft
        if config.book_mode == "long_only"
        else config.limits.ex_ante_vol_annual.soft
    )
    if len(recent) < rule.realised_sessions:
        raise ValueError(f"{len(recent)} days of returns; {rule.realised_sessions} are needed")
    model = float(risk.volatility(weights, annual=True))
    book = np.nan_to_num(recent[-rule.realised_sessions :]) @ weights
    realised = float(book.std(ddof=1)) * float(np.sqrt(SESSIONS_PER_YEAR))
    blend = (1.0 - rule.realised_weight) * model + rule.realised_weight * realised
    volatility = max(model, blend)
    in_force = 1.0 if previous is None else previous.total
    raw = 1.0 if volatility == 0 else target * in_force / volatility
    raw = min(max(raw, rule.lowest), 1.0)
    scale = raw if previous is None else previous.scale + rule.smoothing * (raw - previous.scale)
    multiplier = drawdown_multiplier(
        nav, sizing.drawdown_floor_fraction_of_hwm, sizing.drawdown_lowest_multiplier
    )
    return Exposure(
        scale, float(multiplier[-1]), kelly_share(sharpe, target, sizing.kelly_fraction_ceiling)
    )


# ------------------------------------------------------------------------------- sleeves


def constant_correlation(returns: FloatArray, half_life: float) -> tuple[FloatArray, float]:
    """Exponentially weighted covariance shrunk towards one common correlation (Ledoit
    and Wolf 2004, "Honey, I shrunk the sample covariance matrix"), and the weight of
    that target. Their averages over time are weighted here, and their number of days is
    the effective one, ``1 / sum of squared weights``."""
    if not np.isfinite(returns).all():
        raise ValueError("the covariance needs complete returns")
    w = decay(len(returns), half_life)
    x = returns - w @ returns
    k = x.shape[1]
    sample = (x * w[:, None]).T @ x
    if k < 2:
        return sample, 0.0
    sd = np.sqrt(np.diagonal(sample))
    r = sample / np.outer(sd, sd)
    mean = (r.sum() - k) / (k * (k - 1))
    target = mean * np.outer(sd, sd)
    np.fill_diagonal(target, np.diagonal(sample))
    pair = x[:, :, None] * x[:, None, :] - sample  # per day, less its mean
    own = np.diagonal(pair, axis1=1, axis2=2)
    pi = np.einsum("t,tij->ij", w, pair**2)
    theta = np.einsum("t,ti,tij->ij", w, own, pair)  # of variance i with covariance ij
    cross = 0.5 * mean * (theta * sd[None, :] / sd[:, None])
    cross = cross + cross.T
    np.fill_diagonal(cross, np.diagonal(pi))
    distance = float(((target - sample) ** 2).sum())
    if distance == 0:
        return sample, 0.0
    intensity = float(np.clip((pi - cross).sum() / distance * (w**2).sum(), 0.0, 1.0))
    return intensity * target + (1.0 - intensity) * sample, intensity


def risk_budget_weights(covariance: FloatArray, budgets: FloatArray) -> FloatArray:
    """Positive weights that sum to 1 and carry these shares of the variance, by cyclical
    coordinate descent on ``x' S x / 2 - sum of b ln x``."""
    if (budgets <= 0).any() or not np.isclose(budgets.sum(), 1.0):
        raise ValueError("risk budgets must be positive and sum to 1")
    variance = np.diagonal(covariance)
    x = np.sqrt(budgets / variance)
    for _ in range(1000):
        for k in range(len(x)):
            others = covariance[k] @ x - variance[k] * x[k]
            root = np.sqrt(others**2 + 4.0 * variance[k] * budgets[k])
            x[k] = (root - others) / (2.0 * variance[k])
        if np.abs(x * (covariance @ x) - budgets).max() < 1e-12:
            return np.asarray(x / x.sum(), dtype=np.float64)
    raise ValueError("no weights with these risk budgets: is the covariance positive definite?")


@dataclass(frozen=True)
class Allocation:
    weights: FloatArray  # by risk budget, sum 1; the ``current`` of the next month
    capital: FloatArray  # weights times the drawdown multiplier; the rest stays in cash


def allocate(
    returns: FloatArray,
    budgets: FloatArray,
    current: FloatArray | None,
    config: SleeveConfig,
    lowest: float,
) -> Allocation:
    """Monthly split of capital between sleeves. ``returns``: daily returns of each
    sleeve on its own capital, ``(days, sleeves)``, all the history there is: the
    covariance uses the last ``window_sessions``, the drawdown all of it."""
    if len(returns) < config.window_sessions:
        raise ValueError(f"{len(returns)} days of returns; {config.window_sessions} are needed")
    covariance, _ = constant_correlation(returns[-config.window_sessions :], config.half_life)
    weights = risk_budget_weights(covariance, budgets)
    if current is not None:
        change = weights - current
        largest = float(np.abs(change).max())
        if largest > config.max_weight_change:
            weights = current + change * config.max_weight_change / largest
    nav = np.vstack([np.ones(returns.shape[1]), np.cumprod(1.0 + returns, axis=0)])
    multiplier = drawdown_multiplier(nav, config.drawdown_floor_fraction_of_hwm, lowest)[-1]
    return Allocation(weights, weights * multiplier)
