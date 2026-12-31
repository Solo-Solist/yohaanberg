"""Validation of the risk model (spec 07 s5.8): bias statistics, the Q-statistic and the
comparison of models by it, stability and collinearity of the styles, and the retention
test of candidate factors."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.risk.model_config import RiskValidationConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def bias_statistic(returns: FloatArray, volatility: FloatArray) -> FloatArray:
    """``std(r / sigma)`` over the first axis: 1 for a right forecast, above 1 where risk
    was understated."""
    if returns.shape != volatility.shape or len(returns) < 2:
        raise ValueError("returns and forecasts need the same shape and at least two rows")
    return np.asarray((returns / volatility).std(axis=0, ddof=1), dtype=np.float64)


def q_statistic(returns: FloatArray, volatility: FloatArray) -> FloatArray:
    """Mean of ``z^2 - ln z^2`` with ``z = r / sigma``: a likelihood loss, lower is better.
    Days with a return of exactly 0 are left out."""
    z2 = (returns / volatility) ** 2
    z2 = np.where(z2 > 0, z2, np.nan)
    return np.asarray(np.nanmean(z2 - np.log(z2), axis=0), dtype=np.float64)


@dataclass(frozen=True)
class BiasReport:
    whole: FloatArray  # per portfolio, over all days
    rolling: FloatArray  # (window ends, portfolios)
    band: tuple[float, float]

    @property
    def share_in_band(self) -> float:
        """Share of portfolios whose bias over the whole span is within the band."""
        return float(self._inside(self.whole).mean())

    @property
    def rolling_share_in_band(self) -> float:
        return float(self._inside(self.rolling).mean())

    def _inside(self, values: FloatArray) -> BoolArray:
        out: BoolArray = (values >= self.band[0]) & (values <= self.band[1])
        return out


def bias_report(
    returns: FloatArray, volatility: FloatArray, config: RiskValidationConfig
) -> BiasReport:
    """``(days, portfolios)`` of realised returns and of the forecasts made the day
    before."""
    window = config.bias_window
    if len(returns) < window:
        raise ValueError(f"{len(returns)} days; a rolling window needs {window}")
    z = returns / volatility
    windows = np.lib.stride_tricks.sliding_window_view(z, window, axis=0)
    return BiasReport(
        bias_statistic(returns, volatility), windows.std(axis=-1, ddof=1), config.bias_band
    )


def random_long_short(portfolios: int, names: int, rng: np.random.Generator) -> FloatArray:
    """Random weights with net 0 and gross 2."""
    weights = rng.standard_normal((portfolios, names))
    weights -= weights.mean(axis=1, keepdims=True)
    return np.asarray(2 * weights / np.abs(weights).sum(axis=1, keepdims=True), dtype=np.float64)


def minimum_variance(covariance: FloatArray) -> FloatArray:
    """Fully invested minimum-variance weights."""
    solved = np.linalg.solve(covariance, np.ones(len(covariance)))
    return np.asarray(solved / solved.sum(), dtype=np.float64)


def rank_models(
    returns: FloatArray, forecasts: Mapping[str, FloatArray], config: RiskValidationConfig
) -> dict[str, float]:
    """Q-statistic of each model's volatility forecasts for one book over the last
    ``comparison_sessions`` days, best model first. BT-IND1 must not be the last."""
    n = config.comparison_sessions
    if len(returns) < n:
        raise ValueError(f"{len(returns)} days; the comparison needs {n}")
    loss = {name: float(q_statistic(returns[-n:], v[-n:])) for name, v in forecasts.items()}
    return dict(sorted(loss.items(), key=lambda item: item[1]))


def exposure_stability(style: FloatArray, rows: Sequence[int]) -> FloatArray:
    """Mean over consecutive ``rows`` (month ends) of the cross-sectional correlation of
    each style with itself a month before."""
    if len(rows) < 2:
        raise ValueError("stability needs at least two dates")
    out = []
    for before, after in itertools.pairwise(rows):
        both = np.isfinite(style[[before, after]]).all(axis=(0, 2))
        if both.sum() < 3:
            raise ValueError(f"fewer than 3 names on rows {before} and {after}")
        a, b = style[before, both], style[after, both]
        a, b = a - a.mean(axis=0), b - b.mean(axis=0)
        out.append((a * b).sum(axis=0) / np.sqrt((a**2).sum(axis=0) * (b**2).sum(axis=0)))
    return np.asarray(np.mean(out, axis=0), dtype=np.float64)


def variance_inflation(style: FloatArray) -> FloatArray:
    """VIF of each style on one date: the diagonal of the inverse correlation matrix."""
    values = style[np.isfinite(style).all(axis=1)]
    return np.asarray(np.diagonal(np.linalg.inv(np.corrcoef(values.T))), dtype=np.float64)


def keep_candidate(
    t_statistics: FloatArray, stability: float, config: RiskValidationConfig
) -> bool:
    """Spec 07 s5.2: a candidate factor stays if, over the last 5 years, the mean absolute
    t-statistic of its daily return is above 1.5 and its stability above 0.80."""
    recent = t_statistics[-config.candidate_sessions :]
    recent = recent[np.isfinite(recent)]
    if len(recent) < config.candidate_sessions:
        return False
    return bool(
        np.abs(recent).mean() > config.candidate_min_abs_t and stability > config.min_stability
    )
