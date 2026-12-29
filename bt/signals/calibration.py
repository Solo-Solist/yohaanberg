"""From the score to probabilities and expected returns (spec 04 s5.1, s5.2; P3-06).

At each month end, from labels complete by then (``calibrate``):

- P(top) and P(bottom), the chance that the 21-session residual return lands in the top
  or bottom third of its date: two monotone maps of the score, isotonic, or logistic
  (Platt) while points are few. P(mid) is the rest, never under ``min_mid``;
- the expected residual return per horizon, ``IC x residual volatility x score``, with
  the realised IC of the score shrunk to zero;
- a check of that formula against what each twentieth of the scores really earned.

A refit serves the sessions after its month end, so the panels are out of sample.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import isotonic_regression
from scipy.special import expit

from bt.eval.metrics import rank_ic, ranks
from bt.factors.config import LinearConfig
from bt.factors.preprocess import FitRecord, check_fit
from bt.signals.config import CalibrationConfig, ExpectedReturnConfig, ProbabilityConfig
from bt.signals.linear import ICHistory, month_end_rows, monthly_ic_history, shrink_ic
from bt.signals.targets import Targets

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
ClassArray = NDArray[np.int8]

TOP, MID, BOTTOM, NO_CLASS = 1, 0, -1, -2
PRIMARY_HORIZON = 21


def tercile_classes(residual: FloatArray, min_names: int) -> ClassArray:
    """TOP, MID or BOTTOM third of the realised residual returns of each date."""
    out = np.full(residual.shape, NO_CLASS, dtype=np.int8)
    for t, row in enumerate(residual):
        have = np.flatnonzero(np.isfinite(row))
        if len(have) < min_names:
            continue
        place = (ranks(row[have]) - 0.5) / len(have)
        out[t, have] = np.where(place > 2 / 3, TOP, np.where(place < 1 / 3, BOTTOM, MID))
    return out


# --------------------------------------------------------------------------- the maps


@dataclass(frozen=True)
class IsotonicMap:
    """Straight lines between ``knots``, flat outside, averaged over ``width``. The
    average is exact, and it keeps a monotone map monotone."""

    knots: FloatArray
    values: FloatArray
    width: float

    def __call__(self, score: FloatArray) -> FloatArray:
        half = self.width / 2
        area = self._integral(score + half) - self._integral(score - half)
        out: FloatArray = area / self.width
        return out

    def _integral(self, x: FloatArray) -> FloatArray:
        k, v = self.knots, self.values
        if len(k) == 1:
            flat: FloatArray = (x - k[0]) * v[0]
            return flat
        area = np.concatenate([[0.0], np.cumsum(np.diff(k) * (v[1:] + v[:-1]) / 2)])
        i = np.clip(np.searchsorted(k, x, side="right") - 1, 0, len(k) - 2)
        inside = np.clip(x, k[0], k[-1])
        step = inside - k[i]
        slope = (v[i + 1] - v[i]) / (k[i + 1] - k[i])
        outside = np.where(x < k[0], (x - k[0]) * v[0], np.maximum(x - k[-1], 0.0) * v[-1])
        out: FloatArray = area[i] + step * (v[i] + slope * step / 2) + outside
        return out


@dataclass(frozen=True)
class LogisticMap:
    intercept: float
    slope: float

    def __call__(self, score: FloatArray) -> FloatArray:
        out: FloatArray = expit(self.intercept + self.slope * score)
        return out


Map = IsotonicMap | LogisticMap


def fit_isotonic(
    score: FloatArray, hit: FloatArray, *, increasing: bool, config: ProbabilityConfig
) -> IsotonicMap:
    order = np.argsort(score, kind="stable")
    parts = np.array_split(order, max(1, len(order) // config.points_per_knot))
    x = np.array([score[p].mean() for p in parts])
    y = np.array([hit[p].mean() for p in parts])
    n = np.array([len(p) for p in parts], dtype=np.float64)
    # Equal scores must have one probability.
    x, where = np.unique(x, return_inverse=True)
    weight = np.bincount(where, n)
    y = np.bincount(where, n * y) / weight
    fitted = isotonic_regression(y, weights=weight, increasing=increasing)
    starts = fitted.blocks[:-1]
    size = np.add.reduceat(weight, starts)
    return IsotonicMap(
        np.add.reduceat(weight * x, starts) / size,
        np.asarray(fitted.x[starts], dtype=np.float64),
        config.kernel_width,
    )


def fit_logistic(score: FloatArray, hit: FloatArray, *, increasing: bool) -> LogisticMap:
    """Platt's fit: maximum likelihood on targets pulled off 0 and 1, which keeps it
    finite when the classes separate. A slope of the wrong sign becomes zero."""
    positive = float(hit.sum())
    negative = len(hit) - positive
    target = np.where(hit > 0, (positive + 1) / (positive + 2), 1 / (negative + 2))
    design = np.column_stack([np.ones(len(score)), score])
    mean = float(target.mean())
    flat = np.array([np.log(mean / (1 - mean)), 0.0])

    def loss(beta: FloatArray) -> float:
        z = design @ beta
        return float((np.logaddexp(0.0, z) - target * z).sum())

    beta, current = flat, loss(flat)
    for _ in range(100):
        p = expit(design @ beta)
        gradient = design.T @ (target - p)
        hessian = (design * (p * (1 - p))[:, None]).T @ design + 1e-9 * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        scale = 1.0
        while scale > 1e-6 and loss(beta + scale * step) > current:
            scale /= 2
        beta = beta + scale * step
        previous, current = current, loss(beta)
        if previous - current < 1e-10:
            break
    if (beta[1] > 0) != increasing:
        beta = flat
    return LogisticMap(float(beta[0]), float(beta[1]))


def with_mid(
    top: FloatArray, bottom: FloatArray, min_mid: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(top, mid, bottom)``: where the outer two leave less than ``min_mid``, both are
    scaled down in proportion."""
    total = top + bottom
    scale = np.where(total > 1 - min_mid, (1 - min_mid) / np.maximum(total, 1e-12), 1.0)
    top, bottom = top * scale, bottom * scale
    return top, 1 - top - bottom, bottom


# ------------------------------------------------------------------- expected returns


def residual_volatility(residual_returns: FloatArray, config: ExpectedReturnConfig) -> FloatArray:
    """Daily volatility of each name's residual return over the window ending that day."""
    out = np.full(residual_returns.shape, np.nan)
    for t in range(config.volatility_min_sessions - 1, len(out)):
        window = residual_returns[max(0, t + 1 - config.volatility_window) : t + 1]
        enough = np.isfinite(window).sum(axis=0) >= config.volatility_min_sessions
        out[t, enough] = np.nanstd(window[:, enough], axis=0, ddof=1)
    return out


@dataclass(frozen=True)
class ScoreIC:
    months: int
    estimate: float
    kappa: float
    posterior: float  # shrunk to zero, and never negative


def score_history(score: FloatArray, targets: Targets, sessions: Sequence[dt.date]) -> ICHistory:
    """Rank IC of the final score at each month end, with the day it was known."""
    daily = np.full(len(score), np.nan)
    for t in month_end_rows(sessions):
        both = np.isfinite(score[t]) & np.isfinite(targets.residual[t])
        if both.sum() >= 3 and np.ptp(score[t, both]) > 0:
            daily[t] = rank_ic(score[t, both], targets.residual[t, both])
    return monthly_ic_history({"score": daily}, sessions, targets.horizon, skip=targets.skip)


def score_ic(history: ICHistory, linear: LinearConfig, min_months: int) -> ScoreIC | None:
    """The shrinkage of the linear baseline (s4.4) with a prior of zero."""
    if np.isfinite(history.ic).sum() < min_months:
        return None
    to_zero = linear.model_copy(update={"prior_ic": {"others": 0.0}})
    shrunk = shrink_ic(history, ["others"], to_zero)
    return ScoreIC(
        int(shrunk.months[0]),
        float(shrunk.estimate[0]),
        float(shrunk.kappa[0]),
        max(0.0, float(shrunk.posterior[0])),
    )


def expected_return(
    score: FloatArray, volatility: FloatArray, ic: float, horizon: int, cap: float
) -> FloatArray:
    """``IC x daily residual volatility x sqrt(h) x score``, as a fraction."""
    out: FloatArray = ic * volatility * np.sqrt(horizon) * np.clip(score, -cap, cap)
    return out


@dataclass(frozen=True)
class MapCheck:
    """Mean per score bucket, lowest scores first: what the formula says, and what was
    earned (made monotone, then shrunk to zero like the IC)."""

    formula: FloatArray
    empirical: FloatArray

    @property
    def gaps(self) -> tuple[float, float]:
        """Relative difference in the bottom and the top bucket."""
        bottom, top = (self._gap(i) for i in (0, -1))
        return bottom, top

    def _gap(self, i: int) -> float:
        difference = abs(float(self.empirical[i] - self.formula[i]))
        scale = abs(float(self.formula[i]))
        if scale == 0.0:
            return 0.0 if difference == 0.0 else float("inf")
        return difference / scale


def check_map(
    score: FloatArray, realised: FloatArray, formula: FloatArray, kappa: float, buckets: int
) -> MapCheck:
    parts = np.array_split(np.argsort(score, kind="stable"), buckets)
    means = np.array([realised[p].mean() for p in parts])
    weights = np.array([len(p) for p in parts], dtype=np.float64)
    fitted = isotonic_regression(means, weights=weights, increasing=True).x
    return MapCheck(np.array([formula[p].mean() for p in parts]), kappa * fitted)


# ------------------------------------------------------------------------ the refits


@dataclass(frozen=True)
class Refit:
    as_of: dt.date
    record: FitRecord
    method: Literal["isotonic", "logistic"]
    top: Map
    bottom: Map
    ic: dict[int, ScoreIC]  # per horizon; absent while the history is short
    check: MapCheck | None  # at 21 sessions


@dataclass(frozen=True)
class Calibrated:
    """``(sessions, names)`` panels, NaN before the first refit and without a score."""

    top: FloatArray
    mid: FloatArray
    bottom: FloatArray
    expected: dict[int, FloatArray]  # horizon -> residual return, as a fraction
    refits: tuple[Refit, ...]
    alerts: tuple[dt.date, ...]  # month ends at which the two return maps disagree


def _sample_rows(targets: Targets, row: int, config: ProbabilityConfig) -> IntArray:
    """Every 21st session back from the last one whose label is complete at ``row``."""
    known = targets.known_by(row)
    if not len(known):
        return known
    return np.arange(
        known[-1], max(-1, row - config.trailing_sessions), -config.sample_step_sessions
    )[::-1]


def calibrate(
    score: FloatArray,
    targets: Mapping[int, Targets],
    volatility: FloatArray,
    sessions: Sequence[dt.date],
    config: CalibrationConfig,
    linear: LinearConfig,
) -> Calibrated:
    """``score`` must itself be out of sample; ``volatility`` is ``residual_volatility``."""
    primary = targets[PRIMARY_HORIZON]
    shape = (len(sessions), score.shape[1])
    panels = [score, volatility, *(t.residual for t in targets.values())]
    if any(panel.shape != shape for panel in panels):
        raise ValueError("every panel needs one row per session and the same names")
    settings, returns = config.probabilities, config.expected_return
    classes = tercile_classes(primary.residual, settings.min_names)
    histories = {h: score_history(score, t, sessions) for h, t in targets.items()}
    top, mid, bottom = (np.full(shape, np.nan) for _ in range(3))
    expected = {h: np.full(shape, np.nan) for h in targets}
    refits: list[Refit] = []

    ends = month_end_rows(sessions)
    for end, following in zip(ends, [*ends[1:], len(sessions) - 1], strict=True):
        day = sessions[end]
        serve = slice(int(end) + 1, int(following) + 1)
        ics = {h: score_ic(past.as_of(day), linear, returns.min_ic_months)
               for h, past in histories.items()}  # fmt: skip
        found = {h: ic for h, ic in ics.items() if ic is not None}
        for h, ic in found.items():
            expected[h][serve] = expected_return(
                score[serve], volatility[serve], ic.posterior, h, returns.max_abs_score
            )
        rows = _sample_rows(primary, int(end), settings)
        usable = np.isfinite(score[rows]) & (classes[rows] != NO_CLASS)
        z, outcome = score[rows][usable], classes[rows][usable]
        if len(z) < settings.min_points:
            continue
        used = rows[usable.any(axis=1)]
        record = FitRecord(sessions[used[0]], sessions[primary.t1[used[-1]]], len(z))
        check_fit(record, train_end=day)
        is_top, is_bottom = ((outcome == c).astype(np.float64) for c in (TOP, BOTTOM))
        up: Map
        down: Map
        method: Literal["isotonic", "logistic"]
        if len(z) >= settings.isotonic_min_points:
            method = "isotonic"
            up = fit_isotonic(z, is_top, increasing=True, config=settings)
            down = fit_isotonic(z, is_bottom, increasing=False, config=settings)
        else:
            method = "logistic"
            up = fit_logistic(z, is_top, increasing=True)
            down = fit_logistic(z, is_bottom, increasing=False)
        top[serve], mid[serve], bottom[serve] = with_mid(
            up(score[serve]), down(score[serve]), settings.min_mid
        )
        check = None
        if PRIMARY_HORIZON in found:
            ic = found[PRIMARY_HORIZON]
            formula = expected_return(
                score[rows], volatility[rows], ic.posterior, PRIMARY_HORIZON, returns.max_abs_score
            )[usable]
            have = np.isfinite(formula)
            if have.sum() >= settings.min_points:
                realised = primary.residual[rows][usable]
                check = check_map(z[have], realised[have], formula[have], ic.kappa, returns.buckets)
        refits.append(Refit(day, record, method, up, down, found, check))
    return Calibrated(
        top, mid, bottom, expected, tuple(refits), _alerts(refits, config.expected_return)
    )


def _alerts(refits: Sequence[Refit], config: ExpectedReturnConfig) -> tuple[dt.date, ...]:
    """Month ends that close ``alert_months`` in a row of a gap over ``max_gap`` at the
    same end of the map."""
    out, run = [], [0, 0]
    for refit in refits:
        gaps = (0.0, 0.0) if refit.check is None else refit.check.gaps
        run = [n + 1 if gap > config.max_gap else 0 for n, gap in zip(run, gaps, strict=True)]
        if max(run) >= config.alert_months:
            out.append(refit.as_of)
    return tuple(out)
