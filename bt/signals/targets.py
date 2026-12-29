"""Targets: residual forward returns and sample weights (spec 04 s4.2; ticket P3-01).

The label of row ``t`` at horizon ``h`` is the residual return from the close of
``t + skip`` to the close of ``t + skip + h`` (``skip`` is 1: the session after the
decision is not in the label):

    y = r_i - beta_i x r_m - (r_sector - beta_sector x r_m)

with ``r_m`` the broad index over the same window, the sector taken as it was known on
``t``, and the betas those of factor F11 on ``t``. Everything that defines the label
(membership, sector, weights, betas) is of row ``t``; only the returns are of the future.

A label is known at the close of row ``t + skip + h`` and not before. ``Targets`` carries
that row (``t1``) so that cross-validation can purge and embargo with the true interval
(pitfall P21) and nothing can train on a label that has not happened yet.

Labels of neighbouring dates overlap. Two remedies, as the spec offers them:
``uniqueness_weights`` (one over the number of labels in force, averaged over the
label's life) and ``month_end_schedule`` (month ends plus intra-month offsets, each
offset an equal share).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.factors.config import TargetsConfig
from bt.factors.preprocess import rank_gauss
from bt.factors.price_volume import NO_SECTOR, PricePanel, daily_returns, sector_mean
from bt.factors.stage_a import forward_returns

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class Targets:
    """Labels of one horizon. Panels are ``(sessions, names)``; a row without a label
    yet (the last ``skip + horizon`` rows) is NaN."""

    horizon: int
    skip: int
    total: FloatArray  # forward return of the name itself
    residual: FloatArray  # the label y
    ranked: FloatArray  # rank-gauss of y over the universe of the date (what models fit)
    sector_adjusted: BoolArray  # False where only the market term could be removed

    @property
    def rows(self) -> int:
        return len(self.residual)

    @property
    def t0(self) -> IntArray:
        """Row of the features of each label."""
        return np.arange(self.rows, dtype=np.int64)

    @property
    def t1(self) -> IntArray:
        """Row at whose close each label is known."""
        return self.t0 + self.skip + self.horizon

    def labelled_rows(self) -> IntArray:
        """Rows whose label lies inside the data."""
        return self.t0[self.t1 < self.rows]

    def known_by(self, row: int) -> IntArray:
        """Rows whose label is known at the close of ``row``: the only ones a model
        trained on that day may see."""
        return self.t0[self.t1 <= min(row, self.rows - 1)]


def _forward_index_return(returns: FloatArray, horizon: int, skip: int) -> FloatArray:
    """Compounded return of a daily series over rows ``t + skip + 1 .. t + skip + h``."""
    if not np.isfinite(returns[1:]).all():
        raise ValueError("the index return series has a gap; a label cannot span it")
    growth = np.concatenate([[0.0], np.cumsum(np.log1p(returns[1:]))])
    out = np.full(len(returns), np.nan)
    rows = len(returns) - skip - horizon
    if rows > 0:
        out[:rows] = np.expm1(growth[skip + horizon :] - growth[skip : skip + rows])
    return out


def residual_targets(
    panel: PricePanel,
    beta: FloatArray,
    horizon: int,
    config: TargetsConfig,
    *,
    max_stale_sessions: int,
) -> Targets:
    """Labels for one horizon. ``beta`` is the F11 panel (``BETA_BAB``); a name without
    one yet takes ``config.missing_beta``. The sector is the universe members of the
    name's sector on ``t`` that have a return, the name itself included, weighted by the
    market cap of ``t``. Its term is removed where it has at least
    ``config.min_sector_names`` such members; for the others (and for names without a
    sector) only the market term is.

    A name whose price stops inside the window (suspended or delisted for longer than
    ``max_stale_sessions``) has no label: the delisting return is not in the label yet."""
    if beta.shape != panel.close.shape:
        raise ValueError(f"beta has shape {beta.shape}, expected {panel.close.shape}")
    skip = config.skip_sessions
    _, prices = daily_returns(panel.close, max_stale_sessions)
    total = forward_returns(prices, horizon, skip=skip)
    market = _forward_index_return(panel.market, horizon, skip)[:, None]
    own_beta = np.where(np.isfinite(beta), beta, config.missing_beta)

    weights = panel.mcap
    members = panel.universe & np.isfinite(total) & np.isfinite(weights) & (weights > 0)
    sector_return = sector_mean(total, panel.sector, members, weights=weights)
    sector_beta = sector_mean(own_beta, panel.sector, members, weights=weights)
    size = _sector_sizes(panel.sector, members)
    adjusted = (
        (panel.sector != NO_SECTOR)
        & (size >= config.min_sector_names)
        & np.isfinite(sector_return)
        & np.isfinite(sector_beta)
    )

    residual = total - own_beta * market
    with np.errstate(invalid="ignore"):
        sector_term = sector_return - sector_beta * market
    residual = np.where(adjusted, residual - sector_term, residual)
    residual[~np.isfinite(total)] = np.nan

    ranked = np.full(total.shape, np.nan)
    for t in range(len(total)):
        row = np.where(panel.universe[t], residual[t], np.nan)
        if np.isfinite(row).any():
            ranked[t] = rank_gauss(row)
    return Targets(horizon, skip, total, residual, ranked, adjusted & np.isfinite(total))


def _sector_sizes(sector: IntArray, members: BoolArray) -> FloatArray:
    """For each name, the number of ``members`` in its sector on the row (0 for a name
    without a sector)."""
    groups = int(sector.max()) + 2
    codes = np.where(sector == NO_SECTOR, groups - 1, sector)
    rows = sector.shape[0]
    flat = (np.arange(rows)[:, None] * groups + codes).ravel()
    counts = np.bincount(flat, weights=members.ravel().astype(np.float64), minlength=rows * groups)
    sizes = np.take_along_axis(counts.reshape(rows, groups), codes, axis=1)
    sizes[sector == NO_SECTOR] = 0.0
    return np.asarray(sizes, dtype=np.float64)


def build_targets(
    panel: PricePanel, beta: FloatArray, config: TargetsConfig, *, max_stale_sessions: int
) -> dict[int, Targets]:
    """The labels of every configured horizon, keyed by horizon."""
    return {
        horizon: residual_targets(
            panel, beta, horizon, config, max_stale_sessions=max_stale_sessions
        )
        for horizon in config.horizons_sessions
    }


# ------------------------------------------------------------------------ sample weights


def uniqueness_weights(sample_rows: Sequence[int], horizon: int, *, skip: int = 1) -> FloatArray:
    """Average uniqueness of each sampled date (Lopez de Prado, Advances in Financial
    Machine Learning, ch. 4; SECONDARY: the chapter is behind a paywall, the definition
    is the one two write-ups of its snippets 4.1 and 4.2 give, see ADR 0045). A label is
    in force on the rows whose returns it holds, ``t + skip + 1 .. t + skip + h``; on
    each of them it shares the information with every other sampled label in force; its
    weight is the mean of ``1 / labels in force`` over its life. Daily sampling gives
    ``1 / h`` away from the ends; sampling every ``h`` sessions gives 1."""
    rows = np.asarray(sample_rows, dtype=np.int64)
    if rows.ndim != 1 or len(rows) == 0 or (np.diff(rows) <= 0).any():
        raise ValueError("sample rows must be a rising list of row numbers")
    if horizon < 1 or skip < 0:
        raise ValueError("the horizon is at least 1 session and the skip is not negative")
    first = rows + skip + 1
    last = rows + skip + horizon
    origin = int(first[0])
    in_force = np.zeros(int(last[-1]) - origin + 2)
    np.add.at(in_force, first - origin, 1.0)
    np.add.at(in_force, last - origin + 1, -1.0)
    in_force = np.cumsum(in_force)[:-1]
    shared = np.concatenate([[0.0], np.cumsum(1.0 / np.maximum(in_force, 1.0))])
    return np.asarray(
        (shared[last - origin + 1] - shared[first - origin]) / horizon, dtype=np.float64
    )


def month_end_schedule(
    sessions: Sequence[dt.date], horizon: int, config: TargetsConfig
) -> tuple[IntArray, FloatArray]:
    """Spec 04 s4.2: train on month-end dates plus intra-month offsets, each offset with
    an equal share. Returns the sampled rows and their weights.

    With ``phases`` = 4 and ``h`` = 21 the offsets are 0, 5, 10 and 15 sessions after
    each month end, each with weight 1/4. A date reached from two month ends is kept
    once. The last month end is used only if the month is over in the data."""
    phases = config.subsample_phases
    step = max(1, horizon // phases)
    months = [day.year * 12 + day.month for day in sessions]
    ends = [t for t in range(len(sessions) - 1) if months[t + 1] != months[t]]
    picked = sorted(
        {end + k * step for end in ends for k in range(phases) if end + k * step < len(sessions)}
    )
    rows = np.array(picked, dtype=np.int64)
    return rows, np.full(len(rows), 1.0 / phases)
