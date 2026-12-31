"""Stage B: the linear baseline (spec 04 s4.4; ticket P3-02).

One refit, on a date ``as_of``, from what was known by then:

1. prior IC of each factor's family;
2. empirical-Bayes shrinkage of the factor's IC towards that prior (``shrink_ic``);
3. max-ICIR weights ``Sigma_IC^-1 x IC_post`` with a Ledoit-Wolf covariance of the monthly
   IC series, the sign rule for factors whose prior sign is strong, and the family and
   factor caps (``ic_weights``);
4. the composite ``sum_k w_k z_k``, rank-gaussed again (``composite``);
5. a ridge regression of the rank-gauss label on the factors, its penalty chosen on
   purged folds (``tune_ridge``); production weights are the average of 3 and 5, held
   to the same sign rule and caps (the ridge half would otherwise undo them);
6. smoothing against the weights of the refit before (``smooth_weights``).

Two things make a refit safe to use in a backtest. An IC of a month end is an input
only from the session its label was complete (``ICHistory.known_on``), and a training
sample only from the session its label was complete (``Samples.last_known``);
``fit_linear`` refuses anything later than ``as_of``. And the factors are handled in
name order, so the same inputs give the same weights bit for bit whatever order they
arrive in (``LinearFit.digest``).

Scores are the preprocessed factors: mean 0, sd 1, sign applied, a missing value 0.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from bt.common.hashing import hash_object
from bt.eval.validation import cv
from bt.factors.config import Family, LinearConfig
from bt.factors.preprocess import FitRecord, LeakageError, rank_gauss
from bt.factors.price_volume import FactorDef
from bt.signals.targets import Targets

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

MONTHS_PER_YEAR = 12


# ----------------------------------------------------------------------------- IC history


@dataclass(frozen=True)
class ICHistory:
    """Monthly rank ICs of the factors. ``decided_on`` is the date of the scores,
    ``known_on`` the date the label was complete: the IC exists from then on."""

    factors: tuple[str, ...]
    decided_on: tuple[dt.date, ...]
    known_on: tuple[dt.date, ...]
    ic: FloatArray  # (observations, factors); NaN where the factor had no IC

    def __post_init__(self) -> None:
        if self.ic.shape != (len(self.decided_on), len(self.factors)):
            raise ValueError("the IC table needs one row per observation and one column per factor")
        if len(self.known_on) != len(self.decided_on):
            raise ValueError("every observation needs the date it was known on")
        if len(set(self.factors)) != len(self.factors):
            raise ValueError("factor names must be unique")
        pairs = list(zip(self.decided_on, self.known_on, strict=True))
        if any(known <= decided for decided, known in pairs):
            raise ValueError("an IC is known only after the date of its scores")
        if any(b <= a for a, b in zip(self.decided_on, self.decided_on[1:], strict=False)):
            raise ValueError("observations must be in rising date order")

    def as_of(self, day: dt.date) -> ICHistory:
        """The observations whose label was complete by ``day``."""
        keep = [i for i, known in enumerate(self.known_on) if known <= day]
        return ICHistory(
            self.factors,
            tuple(self.decided_on[i] for i in keep),
            tuple(self.known_on[i] for i in keep),
            self.ic[keep],
        )

    def ordered(self, factors: Sequence[str]) -> ICHistory:
        """The same history with the columns of ``factors``, in that order."""
        missing = [name for name in factors if name not in self.factors]
        if missing:
            raise ValueError(f"no IC history for factors {missing}")
        columns = [self.factors.index(name) for name in factors]
        return ICHistory(tuple(factors), self.decided_on, self.known_on, self.ic[:, columns])


def month_end_rows(sessions: Sequence[dt.date]) -> IntArray:
    """Rows of the last session of each month that has ended in the data."""
    months = [day.year * MONTHS_PER_YEAR + day.month for day in sessions]
    return np.array(
        [t for t in range(len(sessions) - 1) if months[t + 1] != months[t]], dtype=np.int64
    )


def monthly_ic_history(
    daily_ic: Mapping[str, FloatArray],
    sessions: Sequence[dt.date],
    horizon: int,
    *,
    skip: int = 1,
) -> ICHistory:
    """The IC of each month end from daily IC series (Stage A's ``ic_series`` at the
    monthly horizon), with the date each one was known: the close of ``t + skip + h``.
    Month ends whose label runs past the data are left out."""
    factors = tuple(sorted(daily_ic))
    for name in factors:
        if len(daily_ic[name]) != len(sessions):
            raise ValueError(f"{name}: the IC series needs one value per session")
    rows = [int(t) for t in month_end_rows(sessions) if t + skip + horizon < len(sessions)]
    table = np.full((len(rows), len(factors)), np.nan)
    for k, name in enumerate(factors):
        table[:, k] = daily_ic[name][rows]
    return ICHistory(
        factors,
        tuple(sessions[t] for t in rows),
        tuple(sessions[t + skip + horizon] for t in rows),
        table,
    )


# ------------------------------------------------------------------- step 2: shrinkage


@dataclass(frozen=True)
class ShrunkIC:
    """Step 2, one entry per factor."""

    factors: tuple[str, ...]
    months: IntArray  # T: number of monthly ICs
    estimate: FloatArray  # IC_hat: exponentially weighted mean
    variance: FloatArray  # s^2: variance of the monthly IC through time
    tau2: FloatArray  # variance of the mean IC across the factor's family, floored
    kappa: FloatArray  # weight of the data
    prior: FloatArray
    posterior: FloatArray


def shrink_ic(history: ICHistory, families: Sequence[Family], config: LinearConfig) -> ShrunkIC:
    """``IC_post = IC_prior + kappa x (IC_hat - IC_prior)`` with
    ``kappa = 1 / (1 + s^2 / (T x tau^2))``. Every factor needs at least two ICs."""
    if len(families) != len(history.factors):
        raise ValueError("one family per factor")
    ic = history.ic
    have = np.isfinite(ic)
    months = have.sum(axis=0).astype(np.int64)
    if (months < 2).any():
        raise ValueError("a factor needs at least two monthly ICs to be shrunk")
    age = (len(ic) - 1 - np.arange(len(ic)))[:, None]
    decay = np.where(have, 0.5 ** (age / config.ic_half_life_months), 0.0)
    filled = np.where(have, ic, 0.0)
    estimate = (decay * filled).sum(axis=0) / decay.sum(axis=0)
    mean = filled.sum(axis=0) / months
    variance = np.where(have, (ic - mean) ** 2, 0.0).sum(axis=0) / (months - 1)
    floor = config.tau_floor**2
    tau2 = np.full(len(history.factors), floor)
    for family in sorted(set(families)):
        members = np.array([f == family for f in families])
        if members.sum() >= 2:
            tau2[members] = max(floor, float(np.var(mean[members], ddof=1)))
    kappa = 1.0 / (1.0 + variance / (months * tau2))
    prior = np.array([config.prior_ic.get(f, config.prior_ic["others"]) for f in families])
    posterior = prior + kappa * (estimate - prior)
    return ShrunkIC(history.factors, months, estimate, variance, tau2, kappa, prior, posterior)


# -------------------------------------------------------------------- step 3: weights


def ledoit_wolf(observations: FloatArray) -> tuple[FloatArray, float]:
    """Ledoit and Wolf (2004), equation 14: the sample covariance shrunk towards its
    mean variance times the identity. Returns ``(covariance, shrinkage)``, shrinkage
    being the weight of the identity. The columns are centred first (the paper takes
    the mean as zero), and the covariance divides by ``n`` as in the paper."""
    x = np.asarray(observations, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("the covariance needs at least two complete observations")
    n, p = x.shape
    x = x - x.mean(axis=0)
    sample = x.T @ x / n
    mean_variance = float(np.trace(sample)) / p
    identity = np.eye(p)
    d2 = float(((sample - mean_variance * identity) ** 2).sum()) / p
    if d2 == 0.0:
        return sample, 0.0
    # sum_k ||x_k x_k' - S||^2 = sum_k (x_k' x_k)^2 - n ||S||^2
    squares = float(((x * x).sum(axis=1) ** 2).sum()) - n * float((sample**2).sum())
    b2 = min(squares / p / n**2, d2)
    shrinkage = b2 / d2
    return shrinkage * mean_variance * identity + (1.0 - shrinkage) * sample, shrinkage


def _fill_to(size: FloatArray, cap: float, total: float) -> FloatArray:
    """``min(cap, phi x size)`` with ``phi`` such that it sums to ``total``: the largest
    entries sit at the cap and the others keep their proportions."""
    order = np.argsort(-size, kind="stable")
    ranked = size[order]
    out = np.zeros(len(size))
    rest = float(ranked.sum())
    for capped in range(len(ranked)):
        left = total - capped * cap
        if rest <= 0.0 or left <= 0.0:
            break
        phi = left / rest
        if phi * ranked[capped] <= cap:
            out[order[:capped]] = cap
            out[order[capped:]] = phi * ranked[capped:]
            return out
        rest -= float(ranked[capped])
    out[order] = np.where(ranked > 0, cap, 0.0)
    return out


def cap_shares(
    size: FloatArray, families: Sequence[str], max_factor: float, max_family: float
) -> tuple[FloatArray, bool]:
    """Shares of gross weight that respect both caps and stay as close to proportional
    to ``size`` as the caps allow: one multiplier for everything, a factor stops at its
    cap, a family stops at its cap with its members kept in proportion.

    Returns ``(shares, met)``. The shares sum to 1. With too few factors or families
    carrying weight the caps cannot hold (7 factors and 3 families is the least for 15%
    and 35%); then every weighted factor gets the share nearest the caps and ``met`` is
    False."""
    size = np.asarray(size, dtype=np.float64)
    if (size < 0).any() or not np.isfinite(size).all() or size.sum() <= 0:
        raise ValueError("sizes must be finite, not negative and not all zero")
    share = size / size.sum()
    groups = [np.flatnonzero([f == family for f in families]) for family in sorted(set(families))]

    def allocate(multiplier: float) -> FloatArray:
        out = np.zeros(len(share))
        for members in groups:
            wanted = np.minimum(max_factor, multiplier * share[members])
            if wanted.sum() > max_family:
                wanted = _fill_to(share[members], max_factor, max_family)
            out[members] = wanted
        return out

    positive = share[share > 0]
    high = max_factor / float(positive.min()) + 1.0
    most = allocate(high)
    if most.sum() < 1.0 - 1e-12:
        return most / most.sum(), False
    low = 1.0  # at 1 nothing exceeds its own share, so the sum is at most 1
    for _ in range(200):
        middle = 0.5 * (low + high)
        if allocate(middle).sum() < 1.0:
            low = middle
        else:
            high = middle
    out = allocate(high)
    return out / out.sum(), True


@dataclass(frozen=True)
class Constrained:
    """Weights after the sign rule and the caps; their absolute values sum to 1."""

    zeroed: tuple[str, ...]  # strong-sign factors whose weight was negative
    weights: FloatArray
    caps_met: bool


def constrain(
    names: Sequence[str],
    weights: FloatArray,
    families: Sequence[str],
    strong: Sequence[bool],
    config: LinearConfig,
) -> Constrained:
    """A negative weight of a strong-sign factor becomes 0, then the caps."""
    negative = np.asarray(strong, dtype=bool) & (weights < 0)
    signed = np.where(negative, 0.0, weights)
    if not np.abs(signed).sum() > 0:
        raise ValueError("no factor is left with a weight after the sign rule")
    shares, met = cap_shares(
        np.abs(signed), families, config.max_factor_share, config.max_family_share
    )
    zeroed = tuple(name for name, gone in zip(names, negative, strict=True) if gone)
    return Constrained(zeroed, np.sign(signed) * shares, met)


@dataclass(frozen=True)
class ICWeights:
    """Step 3."""

    raw: FloatArray  # Sigma^-1 x IC_post
    zeroed: tuple[str, ...]
    weights: FloatArray
    caps_met: bool


def ic_weights(
    shrunk: ShrunkIC,
    covariance: FloatArray,
    families: Sequence[str],
    strong: Sequence[bool],
    config: LinearConfig,
) -> ICWeights:
    raw = np.asarray(np.linalg.solve(covariance, shrunk.posterior), dtype=np.float64)
    held = constrain(shrunk.factors, raw, families, strong, config)
    return ICWeights(raw, held.zeroed, held.weights, held.caps_met)


# ---------------------------------------------------------------------- step 5: ridge


@dataclass(frozen=True)
class Samples:
    """Training rows of the ridge: one per (date, name)."""

    factors: tuple[str, ...]
    x: FloatArray  # (samples, factors): scores, a missing one 0
    y: FloatArray  # rank-gauss label
    weight: FloatArray
    t0: IntArray  # session row of the scores
    t1: IntArray  # session row at whose close the label was complete
    first: dt.date  # date of the earliest scores
    last_known: dt.date  # date the last label was complete

    def columns(self, factors: Sequence[str]) -> Samples:
        index = [self.factors.index(name) for name in factors]
        return Samples(
            tuple(factors),
            self.x[:, index],
            self.y,
            self.weight,
            self.t0,
            self.t1,
            self.first,
            self.last_known,
        )


def stack_samples(
    scores: Mapping[str, FloatArray],
    scored: BoolArray,
    targets: Targets,
    sessions: Sequence[dt.date],
    rows: Sequence[int],
    row_weights: Sequence[float],
    *,
    known_by: int,
) -> Samples:
    """The samples of the sampled ``rows`` whose label was complete at the close of
    session row ``known_by``: scored names with a ranked label. A missing score is 0,
    as preprocessing leaves it."""
    if len(rows) != len(row_weights):
        raise ValueError("one weight per sampled row")
    factors = tuple(sorted(scores))
    usable = set(targets.known_by(known_by).tolist())
    xs, ys, ws, starts = [], [], [], []
    for row, weight in zip(rows, row_weights, strict=True):
        if row not in usable:
            continue
        names = scored[row] & np.isfinite(targets.ranked[row])
        if not names.any():
            continue
        xs.append(np.column_stack([np.nan_to_num(scores[f][row, names]) for f in factors]))
        ys.append(targets.ranked[row, names])
        ws.append(np.full(int(names.sum()), float(weight)))
        starts.append(np.full(int(names.sum()), int(row), dtype=np.int64))
    if not xs:
        raise ValueError("no sample has a finished label yet")
    t0 = np.concatenate(starts)
    t1 = t0 + targets.skip + targets.horizon
    return Samples(
        factors,
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(ws),
        t0,
        t1,
        sessions[int(t0.min())],
        sessions[int(t1.max())],
    )


def ridge_coefficients(
    x: FloatArray, y: FloatArray, weight: FloatArray, alpha: float
) -> FloatArray:
    """Minimiser of the weighted mean squared error plus ``alpha x |b|^2``, no intercept
    (scores and label both have mean 0 on every date)."""
    return _ridge_path(x, y, weight, (alpha,))[:, 0]


def _ridge_path(
    x: FloatArray, y: FloatArray, weight: FloatArray, alphas: Sequence[float]
) -> FloatArray:
    """The coefficients for each penalty, one column each."""
    share = weight / weight.sum()
    gram, target = x.T @ (x * share[:, None]), x.T @ (share * y)
    return np.column_stack(
        [np.linalg.solve(gram + alpha * np.eye(len(gram)), target) for alpha in alphas]
    )


def _date_ics(predicted: FloatArray, y: FloatArray, dates: IntArray) -> FloatArray:
    """The rank correlation of the labels with each column of ``predicted`` on each date
    that has three names: ``(dates, columns)``, NaN where one side is constant."""
    order = np.argsort(dates, kind="stable")
    table = np.column_stack([y, predicted])[order]
    starts = np.flatnonzero(np.diff(dates[order])) + 1
    out = [np.empty((0, table.shape[1] - 1))]
    for block in np.split(table, starts):
        if len(block) >= 3:
            ranks = rankdata(block, axis=0)
            ranks -= ranks.mean(axis=0)
            spread = np.sqrt((ranks**2).sum(axis=0))
            with np.errstate(divide="ignore", invalid="ignore"):
                out.append((ranks[:, :1] * ranks[:, 1:]).sum(axis=0) / (spread[0] * spread[1:]))
    return np.vstack(out)


def mean_date_rank_ic(predicted: FloatArray, y: FloatArray, dates: IntArray) -> float:
    """Mean over the dates of the rank correlation of predictions and labels; NaN if no
    date has enough names."""
    ics = _date_ics(predicted[:, None], y, dates)
    return float(np.nanmean(ics)) if np.isfinite(ics).any() else float("nan")


@dataclass(frozen=True)
class RidgeFit:
    alpha: float
    coefficients: FloatArray
    validation: tuple[tuple[float, float], ...]  # (alpha, mean out-of-fold rank IC)
    folds: int
    embargo: int


def tune_ridge(samples: Samples, config: LinearConfig) -> RidgeFit:
    """The penalty with the highest mean daily rank IC on purged, embargoed folds (the
    larger penalty on a tie), then one fit on all samples."""
    span = int(samples.t0.max() - samples.t0.min()) + 1
    embargo = cv.default_embargo(config.horizon_sessions, span)
    splits = cv.purged_kfold(samples.t0, samples.t1, n_splits=config.ridge_folds, embargo=embargo)
    totals = np.zeros(len(config.ridge_alphas))
    counts = np.zeros(len(config.ridge_alphas))
    for split in splits:
        cv.check_no_leak(split, samples.t0, samples.t1, embargo=embargo)
        if not len(split.train):
            raise ValueError("a fold has no training sample left after the purge")
        train, test = split.train, split.test
        fitted = _ridge_path(
            samples.x[train], samples.y[train], samples.weight[train], config.ridge_alphas
        )
        ics = _date_ics(samples.x[test] @ fitted, samples.y[test], samples.t0[test])
        totals += np.nansum(ics, axis=0)
        counts += np.isfinite(ics).sum(axis=0)
    if not (counts > 0).all():
        raise ValueError("no validation date has enough names to rank")
    scores = totals / counts
    best = max(range(len(scores)), key=lambda i: (round(float(scores[i]), 12), i))
    alpha = config.ridge_alphas[best]
    return RidgeFit(
        alpha,
        ridge_coefficients(samples.x, samples.y, samples.weight, alpha),
        tuple((a, float(s)) for a, s in zip(config.ridge_alphas, scores, strict=True)),
        config.ridge_folds,
        embargo,
    )


# ------------------------------------------------------------- steps 4 and 6, and a refit


def unit_gross(weights: FloatArray) -> FloatArray:
    gross = float(np.abs(weights).sum())
    if not gross > 0:
        raise ValueError("the weights are all zero")
    return np.asarray(weights / gross, dtype=np.float64)


def smooth_weights(
    previous: Mapping[str, float] | None, new: Mapping[str, float], keep: float
) -> dict[str, float]:
    """Step 6: ``keep x previous + (1 - keep) x new``; the first refit is ``new``. A
    factor absent on one side counts as 0 there."""
    if previous is None:
        return {name: float(new[name]) for name in sorted(new)}
    names = sorted(set(previous) | set(new))
    return {
        name: keep * float(previous.get(name, 0.0)) + (1.0 - keep) * float(new.get(name, 0.0))
        for name in names
    }


def composite(
    scores: Mapping[str, FloatArray], weights: Mapping[str, float], scored: BoolArray
) -> FloatArray:
    """Step 4: ``sum_k w_k z_k`` over the scored names of each date, rank-gaussed again.
    A missing score is 0. NaN for a name that is not scored."""
    absent = [name for name, weight in weights.items() if weight != 0 and name not in scores]
    if absent:
        raise ValueError(f"no scores for weighted factors {absent}")
    total = np.zeros(scored.shape)
    for name in sorted(weights):
        if weights[name] != 0:
            total += weights[name] * np.nan_to_num(scores[name])
    out = np.full(scored.shape, np.nan)
    for t in range(len(out)):
        if scored[t].any():
            out[t] = rank_gauss(np.where(scored[t], total[t], np.nan))
    return out


@dataclass(frozen=True)
class LinearFit:
    """One refit: every number that led to the weights."""

    as_of: dt.date
    factors: tuple[str, ...]  # the factors with a weight, in name order
    families: tuple[str, ...]
    excluded: tuple[str, ...]  # offered, but with too little IC history
    shrunk: ShrunkIC
    covariance: FloatArray
    covariance_shrinkage: float
    covariance_months: int
    ic: ICWeights
    ridge: RidgeFit
    target: dict[str, float]  # average of the two sets, constrained, before smoothing
    target_zeroed: tuple[str, ...]  # strong-sign factors the ridge half had made negative
    target_caps_met: bool
    weights: dict[str, float]  # after smoothing: what the composite uses
    record: FitRecord

    def to_dict(self) -> dict[str, Any]:
        def by_factor(values: FloatArray) -> dict[str, float]:
            return {name: float(v) for name, v in zip(self.factors, values, strict=True)}

        return {
            "as_of": self.as_of.isoformat(),
            "factors": list(self.factors),
            "families": dict(zip(self.factors, self.families, strict=True)),
            "excluded": list(self.excluded),
            "ic": {
                "months": {
                    n: int(v) for n, v in zip(self.factors, self.shrunk.months, strict=True)
                },
                "estimate": by_factor(self.shrunk.estimate),
                "variance": by_factor(self.shrunk.variance),
                "tau2": by_factor(self.shrunk.tau2),
                "kappa": by_factor(self.shrunk.kappa),
                "prior": by_factor(self.shrunk.prior),
                "posterior": by_factor(self.shrunk.posterior),
            },
            "covariance": {
                "months": self.covariance_months,
                "shrinkage": self.covariance_shrinkage,
                "matrix": [[float(v) for v in row] for row in self.covariance],
            },
            "ic_weights": {
                "raw": by_factor(self.ic.raw),
                "zeroed": list(self.ic.zeroed),
                "weights": by_factor(self.ic.weights),
                "caps_met": self.ic.caps_met,
            },
            "ridge": {
                "alpha": self.ridge.alpha,
                "coefficients": by_factor(self.ridge.coefficients),
                "validation": [[a, s] for a, s in self.ridge.validation],
                "folds": self.ridge.folds,
                "embargo": self.ridge.embargo,
            },
            "target": self.target,
            "target_zeroed": list(self.target_zeroed),
            "target_caps_met": self.target_caps_met,
            "weights": self.weights,
            "fitted_on": {
                "start": self.record.fit_start.isoformat(),
                "end": self.record.fit_end.isoformat(),
                "samples": self.record.rows,
            },
        }

    @property
    def digest(self) -> str:
        """Content hash of the refit: equal for equal inputs."""
        return hash_object(self.to_dict())


def fit_linear(
    history: ICHistory,
    samples: Samples,
    catalogue: Mapping[str, FactorDef],
    config: LinearConfig,
    *,
    as_of: dt.date,
    previous: Mapping[str, float] | None = None,
) -> LinearFit:
    """Steps 1 to 6 on what was known on ``as_of``. ``previous`` is ``weights`` of the
    refit before. Raises ``LeakageError`` for a training sample whose label was not
    complete by ``as_of``; ICs known later are dropped."""
    if samples.last_known > as_of:
        raise LeakageError(
            f"a training label was complete only on {samples.last_known}, after the refit "
            f"date {as_of}"
        )
    offered = tuple(sorted(samples.factors))
    unknown = [name for name in offered if name not in catalogue]
    if unknown:
        raise ValueError(f"factors {unknown} are not in the catalogue")
    known = history.ordered(offered).as_of(as_of)
    have = np.isfinite(known.ic)
    complete = np.ones(len(have), dtype=bool)
    chosen = set()
    # Those with the longest history first: a new factor with a gap waits, not the others.
    for k in np.argsort(-have.sum(axis=0), kind="stable"):
        if (complete & have[:, k]).sum() >= config.min_months:
            complete &= have[:, k]
            chosen.add(offered[k])
    factors = tuple(name for name in offered if name in chosen)
    excluded = tuple(name for name in offered if name not in chosen)
    if not factors:
        raise ValueError(f"no factor has {config.min_months} monthly ICs by {as_of}")
    used = known.ordered(factors)
    families = tuple(catalogue[name].family for name in factors)
    shrunk = shrink_ic(used, families, config)
    covariance, shrinkage = ledoit_wolf(used.ic[complete])
    strong = [
        (catalogue[name].tier == "CORE" and catalogue[name].family in config.strong_sign_families)
        or name in config.strong_sign_factors
        for name in factors
    ]
    from_ic = ic_weights(shrunk, covariance, families, strong, config)
    ridge = tune_ridge(samples.columns(factors), config)
    share = config.ic_weight_share
    blended = share * from_ic.weights + (1.0 - share) * unit_gross(ridge.coefficients)
    held = constrain(factors, blended, families, strong, config)
    target = {name: float(w) for name, w in zip(factors, held.weights, strict=True)}
    last_ic = max(
        d for d, ok in zip(used.known_on, np.isfinite(used.ic).any(axis=1), strict=True) if ok
    )
    record = FitRecord(
        min(used.decided_on[0], samples.first), max(last_ic, samples.last_known), len(samples.y)
    )
    return LinearFit(
        as_of,
        factors,
        families,
        excluded,
        shrunk,
        covariance,
        shrinkage,
        int(complete.sum()),
        from_ic,
        ridge,
        target,
        held.zeroed,
        held.caps_met,
        smooth_weights(previous, target, config.smoothing_keep),
        record,
    )


# --------------------------------------------------------------------- IR decomposition


def effective_bets(correlation: FloatArray) -> float:
    """Spec 04 s4.1: ``(sum lambda)^2 / sum lambda^2`` over the eigenvalues of the
    correlation matrix of residual returns."""
    matrix = np.asarray(correlation, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("a correlation matrix is square")
    if not np.allclose(matrix, matrix.T, atol=1e-10):
        raise ValueError("a correlation matrix is symmetric")
    values = np.linalg.eigvalsh(matrix)
    return float(values.sum() ** 2 / (values**2).sum())


def fundamental_law(
    ic: float, bets: float, rebalances_per_year: int, transfer_coefficient: float
) -> float:
    """``IR = TC x IC x sqrt(BR)`` with breadth ``BR = bets x rebalances``."""
    if bets <= 0 or rebalances_per_year <= 0 or not 0 < transfer_coefficient <= 1:
        raise ValueError("bets and rebalances are positive and TC lies in (0, 1]")
    return float(transfer_coefficient * ic * np.sqrt(bets * rebalances_per_year))


@dataclass(frozen=True)
class Contribution:
    name: str
    family: str
    weight: float
    posterior_ic: float
    part: float  # weight x posterior IC
    share: float  # of the weighted IC of all factors


@dataclass(frozen=True)
class IRDecomposition:
    """Where the composite's expected skill comes from, and what it would be worth."""

    as_of: dt.date
    factors: tuple[Contribution, ...]
    families: tuple[tuple[str, float, float], ...]  # family, share of gross weight, of IC
    weighted_ic: float  # w' IC_post
    ic_volatility: float  # sqrt(w' Sigma_IC w)
    icir_monthly: float
    icir_annual: float
    composite_ic: float  # measured by the caller on the composite
    bets: float
    bets_measured: bool
    rebalances_per_year: int
    transfer_coefficient: float
    information_ratio: float

    def text(self) -> str:
        lines = [
            f"Linear baseline, refit of {self.as_of}: where the expected skill comes from",
            f"{'factor':<14}{'family':<10}{'weight':>9}{'IC post':>9}{'w x IC':>10}{'share':>8}",
        ]
        lines += [
            f"{c.name:<14}{c.family:<10}{c.weight:>9.4f}{c.posterior_ic:>9.4f}"
            f"{c.part:>10.5f}{c.share:>8.1%}"
            for c in self.factors
        ]
        lines.append(f"{'family':<14}{'weight share':>14}{'IC share':>10}")
        lines += [f"{f:<14}{w:>14.1%}{s:>10.1%}" for f, w, s in self.families]
        breadth = self.bets * self.rebalances_per_year
        bets = "measured" if self.bets_measured else "planning value, not measured"
        lines += [
            f"weighted IC (w' IC_post)        {self.weighted_ic:.5f}",
            f"its monthly volatility          {self.ic_volatility:.5f}",
            f"expected ICIR                   {self.icir_monthly:.3f} a month, "
            f"{self.icir_annual:.2f} a year",
            "Fundamental law: IR = TC x IC x sqrt(BR)",
            f"  IC   composite rank IC        {self.composite_ic:.4f}",
            f"  BR   {self.bets:.0f} bets x {self.rebalances_per_year} rebalances"
            f" = {breadth:.0f} ({bets})",
            f"  TC   transfer coefficient     {self.transfer_coefficient:.2f} (planning value)",
            f"  IR   before costs             {self.information_ratio:.2f}",
        ]
        return "\n".join(lines)


def decompose(
    fit: LinearFit,
    config: LinearConfig,
    *,
    composite_ic: float,
    bets: float | None = None,
) -> IRDecomposition:
    """The decomposition the spec wants printed (04 s4.1). ``composite_ic`` is the mean
    rank IC of the composite, measured by the caller; ``bets`` the effective number of
    independent bets if it was measured (``effective_bets``), else the planning value."""
    weights = np.array([fit.weights.get(name, 0.0) for name in fit.factors])
    parts = weights * fit.shrunk.posterior
    weighted = float(parts.sum())
    volatility = float(np.sqrt(weights @ fit.covariance @ weights))
    icir = weighted / volatility if volatility > 0 else float("nan")
    gross = float(np.abs(weights).sum())
    factors = tuple(
        Contribution(
            name,
            family,
            float(w),
            float(ic),
            float(part) + 0.0,  # + 0.0: a zero weight must not print as -0
            (float(part / weighted) if weighted else 0.0) + 0.0,
        )
        for name, family, w, ic, part in zip(
            fit.factors, fit.families, weights, fit.shrunk.posterior, parts, strict=True
        )
    )
    families = tuple(
        (
            family,
            float(sum(abs(c.weight) for c in factors if c.family == family) / gross),
            float(sum(c.share for c in factors if c.family == family)),
        )
        for family in sorted(set(fit.families))
    )
    planning = config.planning
    used = planning.effective_bets if bets is None else bets
    return IRDecomposition(
        fit.as_of,
        factors,
        families,
        weighted,
        volatility,
        icir,
        icir * float(np.sqrt(MONTHS_PER_YEAR)),
        composite_ic,
        used,
        bets is not None,
        planning.rebalances_per_year,
        planning.transfer_coefficient,
        fundamental_law(
            composite_ic, used, planning.rebalances_per_year, planning.transfer_coefficient
        ),
    )


# ------------------------------------------------------------------------ monthly refits


def refit_monthly(
    history: ICHistory,
    scores: Mapping[str, FloatArray],
    scored: BoolArray,
    targets: Targets,
    sessions: Sequence[dt.date],
    catalogue: Mapping[str, FactorDef],
    config: LinearConfig,
    *,
    sample_rows: Sequence[int],
    sample_weights: Sequence[float],
    first_refit: dt.date,
) -> list[LinearFit]:
    """One refit at every month end from ``first_refit`` on, each from what was known
    at that close and smoothed against the one before."""
    fits: list[LinearFit] = []
    previous: Mapping[str, float] | None = None
    for row in month_end_rows(sessions):
        day = sessions[int(row)]
        if day < first_refit:
            continue
        samples = stack_samples(
            scores, scored, targets, sessions, sample_rows, sample_weights, known_by=int(row)
        )
        fit = fit_linear(history, samples, catalogue, config, as_of=day, previous=previous)
        fits.append(fit)
        previous = fit.weights
    return fits


def walk_forward_composite(
    fits: Sequence[LinearFit],
    scores: Mapping[str, FloatArray],
    scored: BoolArray,
    sessions: Sequence[dt.date],
) -> FloatArray:
    """The composite of every session from the weights of the latest refit made on or
    before it. NaN before the first refit."""
    out = np.full(scored.shape, np.nan)
    ordered = sorted(fits, key=lambda fit: fit.as_of)
    days = np.array([day.toordinal() for day in sessions])
    for i, fit in enumerate(ordered):
        until = ordered[i + 1].as_of.toordinal() if i + 1 < len(ordered) else days[-1] + 1
        rows = np.flatnonzero((days >= fit.as_of.toordinal()) & (days < until))
        if len(rows):
            out[rows] = composite(
                {name: panel[rows] for name, panel in scores.items()}, fit.weights, scored[rows]
            )
    return out
