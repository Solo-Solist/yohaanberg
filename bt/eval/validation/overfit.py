"""Overfitting statistics over the trials of one hypothesis family (spec 08 s5.1,
ticket P2-07): probability of backtest overfitting by combinatorially symmetric
cross-validation, the effective number of trials, and false-discovery control.

PSR, DSR, MinTRL and MinBTL are in ``bt.eval.metrics``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.cluster.hierarchy import fcluster, linkage

from bt.common.errors import BTError

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

MIN_TRIALS_FOR_PBO = 10


class TooFewTrials(BTError):
    """PBO needs at least ten trials; with fewer it is not computed (spec 08 s5.1)."""


def _trial_matrix(returns: ArrayLike) -> FloatArray:
    matrix = np.asarray(returns, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("trial returns must be a matrix: one row per period, one column per trial")
    if not np.isfinite(matrix).all():
        raise ValueError("trial returns contain missing or infinite values")
    return matrix


def _sharpe(total: FloatArray, squares: FloatArray, count: int) -> FloatArray:
    mean = total / count
    variance = np.maximum(squares - count * mean**2, 0.0) / (count - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = mean / np.sqrt(variance)
    return np.where(variance > 0, ratio, 0.0)


@dataclass(frozen=True, slots=True)
class PBOResult:
    pbo: float  # share of combinations where the in-sample winner ranks at or below the median
    logits: FloatArray  # ln(omega / (1 - omega)) per combination
    in_sample: FloatArray  # per-period Sharpe of the winner in sample
    out_of_sample: FloatArray  # and out of sample
    degradation_slope: float  # OOS on IS regression across combinations
    degradation_intercept: float
    prob_oos_loss: float  # share of combinations where the winner's OOS Sharpe is negative
    dominates_first_order: bool  # winner's OOS distribution vs all trials' OOS
    trials: int
    blocks: int
    combinations: int
    sampled: bool
    rows_used: int
    rows_dropped: int


def pbo_cscv(
    returns: ArrayLike, blocks: int = 16, max_combinations: int = 20_000, seed: int = 0
) -> PBOResult:
    """Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado, Zhu).

    ``returns`` is periods x trials on the same dates. The rows are cut into ``blocks``
    equal contiguous blocks (the earliest rows are dropped if the count does not
    divide). Every choice of half the blocks is an in-sample set and the rest is out
    of sample; the trial with the best in-sample Sharpe ratio gets the relative rank
    ``omega = rank_OOS / (N + 1)`` of its out-of-sample Sharpe ratio. When there are
    more than ``max_combinations`` choices, that many are drawn at random with ``seed``.
    """
    matrix = _trial_matrix(returns)
    rows, trials = matrix.shape
    if trials < MIN_TRIALS_FOR_PBO:
        raise TooFewTrials(f"PBO needs at least {MIN_TRIALS_FOR_PBO} trials, got {trials}")
    if blocks < 2 or blocks % 2:
        raise ValueError("blocks must be an even number of at least 2")
    size = rows // blocks
    if size < 2:
        raise ValueError(f"{rows} periods are too few for {blocks} blocks")
    dropped = rows - size * blocks
    cut = matrix[dropped:].reshape(blocks, size, trials)
    block_sum, block_squares = cut.sum(axis=1), (cut**2).sum(axis=1)

    half = blocks // 2
    total = math.comb(blocks, half)
    sampled = total > max_combinations
    if sampled:
        rng = np.random.default_rng(seed)
        order = rng.permuted(np.tile(np.arange(blocks), (max_combinations, 1)), axis=1)
        chosen = order[:, :half]
    else:
        chosen = np.array(list(combinations(range(blocks), half)), dtype=np.int64)
    member = np.zeros((len(chosen), blocks), dtype=np.float64)
    np.put_along_axis(member, chosen, 1.0, axis=1)

    count = half * size
    is_sum, is_squares = member @ block_sum, member @ block_squares
    is_sharpe = _sharpe(is_sum, is_squares, count)
    oos_sharpe = _sharpe(
        block_sum.sum(axis=0) - is_sum, block_squares.sum(axis=0) - is_squares, count
    )

    winner = is_sharpe.argmax(axis=1)
    each = np.arange(len(chosen))
    won_is, won_oos = is_sharpe[each, winner], oos_sharpe[each, winner]
    # Two trials with the same returns can differ in the last digits: the matrix product
    # rounds each column in its own way on some processors.
    gap = oos_sharpe - won_oos[:, None]
    same = np.abs(gap) < 1e-12
    below = ((gap < 0) & ~same).sum(axis=1)
    tied = same.sum(axis=1) - 1
    omega = (1.0 + below + 0.5 * tied) / (trials + 1.0)
    logits = np.log(omega / (1.0 - omega))

    if np.ptp(won_is) > 0:
        slope, intercept = (float(v) for v in np.polyfit(won_is, won_oos, 1))
    else:
        slope, intercept = math.nan, math.nan
    grid = np.linspace(0.01, 0.99, 99)
    dominates = bool((np.quantile(won_oos, grid) >= np.quantile(oos_sharpe, grid)).all())
    return PBOResult(
        float((logits <= 0).mean()),
        logits,
        won_is,
        won_oos,
        slope,
        intercept,
        float((won_oos < 0).mean()),
        dominates,
        trials,
        blocks,
        len(chosen),
        sampled,
        size * blocks,
        dropped,
    )


@dataclass(frozen=True, slots=True)
class EffectiveTrials:
    k_eff: int
    n_raw: int
    labels: IntArray  # cluster of each trial, 0 .. k_eff - 1
    silhouette: float  # mean silhouette of the chosen clustering; NaN if none was chosen
    variance: float  # variance of per-period Sharpe across cluster-average series
    variance_raw: float  # and across all trials
    clustered: bool  # False: no cluster structure found, every trial counts


def _sharpe_variance(series: FloatArray) -> float:
    if series.shape[1] < 2:
        return 0.0
    ratios = series.mean(axis=0) / series.std(axis=0, ddof=1)
    return float(ratios.var(ddof=1))


def _mean_silhouette(distance: FloatArray, labels: IntArray) -> float:
    """Mean over trials of ``(b - a) / max(a, b)``: ``a`` the mean distance to the own
    cluster, ``b`` to the nearest other one. A cluster of one scores zero."""
    clusters = int(labels.max()) + 1
    member = np.zeros((len(labels), clusters))
    member[np.arange(len(labels)), labels] = 1.0
    sizes = member.sum(axis=0)
    totals = distance @ member  # summed distance of each trial to each cluster
    own_size = sizes[labels]
    own = totals[np.arange(len(labels)), labels]
    inside = np.divide(own, own_size - 1, out=np.zeros(len(labels)), where=own_size > 1)
    others = totals / sizes
    others[np.arange(len(labels)), labels] = np.inf
    outside = others.min(axis=1)
    scores = np.where(own_size > 1, (outside - inside) / np.maximum(inside, outside), 0.0)
    return float(scores.mean())


def effective_trials(returns: ArrayLike, min_silhouette: float = 0.25) -> EffectiveTrials:
    """Number of distinct bets among the trials of a family.

    Trials are clustered on the distance ``d_ij = sqrt(0.5 * (1 - rho_ij))`` with Ward
    linkage; the number of clusters is the one with the highest mean silhouette.
    ``K_eff`` is that number and ``V`` the variance of the per-period Sharpe ratio
    across the cluster-average return series.

    If even the best clustering has a mean silhouette below ``min_silhouette``, the
    trials show no cluster structure and every trial counts (``K_eff = N_raw``): a
    weak clustering must not make the deflated Sharpe ratio easier to pass.
    """
    matrix = _trial_matrix(returns)
    rows, trials = matrix.shape
    if rows < 3 or trials < 1:
        raise ValueError("at least 3 periods and 1 trial are needed")
    spread = matrix.std(axis=0)
    if (np.ptp(matrix, axis=0) == 0).any():
        raise ValueError("a trial has constant returns")
    variance_raw = _sharpe_variance(matrix)
    everyone = EffectiveTrials(
        trials,
        trials,
        np.arange(trials, dtype=np.int64),
        math.nan,
        variance_raw,
        variance_raw,
        False,
    )
    if trials < 3:
        return everyone
    # Euclidean distance between these points is exactly d_ij, so Ward linkage is valid.
    points = ((matrix - matrix.mean(axis=0)) / spread).T / (2.0 * math.sqrt(rows))
    distance = np.sqrt(np.maximum(0.5 * (1.0 - np.corrcoef(matrix, rowvar=False)), 0.0))
    tree = linkage(points, method="ward")
    best_score, best_labels = -math.inf, None
    for k in range(2, trials):
        labels = np.asarray(fcluster(tree, k, criterion="maxclust"), dtype=np.int64) - 1
        if len(np.unique(labels)) != k:
            continue
        score = _mean_silhouette(distance, labels)
        if score > best_score:
            best_score, best_labels = score, labels
    if best_labels is None or best_score < min_silhouette:
        return everyone
    k_eff = int(best_labels.max()) + 1
    averages = np.column_stack([matrix[:, best_labels == c].mean(axis=1) for c in range(k_eff)])
    return EffectiveTrials(
        k_eff, trials, best_labels, best_score, _sharpe_variance(averages), variance_raw, True
    )


def benjamini_yekutieli(p_values: ArrayLike, q: float = 0.05) -> BoolArray:
    """Which hypotheses are rejected with the false discovery rate held at ``q`` under
    any dependence: the largest ``i`` with ``p_(i) <= i * q / (m * sum_{j<=m} 1/j)`` and
    every smaller p-value."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or len(p) == 0 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("p-values must be a non-empty vector of numbers in [0, 1]")
    if not 0 < q < 1:
        raise ValueError("q must be in (0, 1)")
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    limits = np.arange(1, m + 1) * q / (m * (1.0 / np.arange(1, m + 1)).sum())
    passing = np.flatnonzero(p[order] <= limits)
    rejected = np.zeros(m, dtype=np.bool_)
    if len(passing):
        rejected[order[: passing[-1] + 1]] = True
    return rejected
