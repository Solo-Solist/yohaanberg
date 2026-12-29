"""Macro regime model (spec 04 s7; ticket P3-07).

Weekly features (``weekly_features``), a Gaussian hidden Markov model with three states on
three of them (``fit_hmm``), a transparent rules overlay (``rule_flags``), and the walk
through time that says, for each week, what was known then (``regime_path``).

**Filtered probabilities only.** ``HMMFit.filtered`` gives P(state of week t | weeks up
to t). Fitting needs the backward pass too, over the training weeks; what it computes
stays inside ``fit_hmm``, and nothing in this module returns a smoothed probability. A
refit uses the weeks up to its own and serves the weeks after it.

What a regime may change (spec 04 D8, s7.3): the weight of the momentum family
(``momentum_multiplier``, ``guard_weights``) and a stress signal for gross exposure.
Anything else has to pass ``conditional_use`` (T18) first.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bt.eval.metrics import mean_t_stat
from bt.factors.preprocess import FitRecord
from bt.signals.regime_config import (
    FeatureConfig,
    HMMConfig,
    MacroPressureConfig,
    MomentumGuardConfig,
    RegimeConfig,
    RegimeUseConfig,
    RulesConfig,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
Source = Literal["hmm", "rules"]

STATES = ("calm", "normal", "stress")
SESSIONS_PER_YEAR = 252


# ------------------------------------------------------------------------------ features


@dataclass(frozen=True)
class MarketSeries:
    """Daily series, one value per session, each as known at that session's close. The
    optional ones feed the diagnostics; the model and the rules need the others."""

    sessions: tuple[dt.date, ...]
    next_session: dt.date
    index: FloatArray  # level of the broad index, total return
    vix: FloatArray  # India VIX
    breadth: FloatArray | None = None  # x8: share of the index above its own average
    gsec_10y: FloatArray | None = None  # yield
    usdinr: FloatArray | None = None
    brent_inr: FloatArray | None = None
    fpi_flow_share: FloatArray | None = None  # net FPI equity flow over index market cap

    def __post_init__(self) -> None:
        n = len(self.sessions)
        if any(b <= a for a, b in zip(self.sessions, self.sessions[1:], strict=False)):
            raise ValueError("sessions must be strictly increasing")
        if n == 0 or self.next_session <= self.sessions[-1]:
            raise ValueError("next_session must follow the last session")
        for name in ("index", "vix", "breadth", "gsec_10y", "usdinr", "brent_inr"):
            values = getattr(self, name)
            if values is not None and values.shape != (n,):
                raise ValueError(f"{name} needs one value per session")
        if self.fpi_flow_share is not None and self.fpi_flow_share.shape != (n,):
            raise ValueError("fpi_flow_share needs one value per session")
        if not (np.isfinite(self.index).all() and (self.index > 0).all()):
            raise ValueError("the index needs a positive level on every session")

    def first(self, rows: int) -> MarketSeries:
        """The series as they stood after the first ``rows`` sessions."""
        if rows == len(self.sessions):
            return self

        def cut(values: FloatArray | None) -> FloatArray | None:
            return None if values is None else values[:rows]

        return MarketSeries(
            self.sessions[:rows],
            self.sessions[rows],
            self.index[:rows],
            self.vix[:rows],
            cut(self.breadth),
            cut(self.gsec_10y),
            cut(self.usdinr),
            cut(self.brent_inr),
            cut(self.fpi_flow_share),
        )


def week_end_rows(sessions: Sequence[dt.date], next_session: dt.date) -> IntArray:
    """Rows of the last session of each week that is over (Friday, or the day before a
    holiday at the end of the week)."""
    following = [*sessions[1:], next_session]
    return np.array(
        [
            t
            for t, (day, after) in enumerate(zip(sessions, following, strict=True))
            if day.isocalendar()[:2] != after.isocalendar()[:2]
        ],
        dtype=np.int64,
    )


@dataclass(frozen=True)
class WeeklyFeatures:
    """One row per finished week. NaN where the history is too short or a series is not
    supplied."""

    rows: IntArray  # session row of each week end
    days: tuple[dt.date, ...]
    index_return: FloatArray  # x1
    log_volatility: FloatArray  # x2
    vix: FloatArray  # x3
    gsec_change: FloatArray  # x4
    usdinr_change: FloatArray  # x5
    brent_change: FloatArray  # x6
    fpi_flow: FloatArray  # x7
    breadth: FloatArray  # x8
    below_average: BoolArray  # the index is below its own moving average
    average_known: BoolArray

    def model_matrix(self) -> FloatArray:
        """x1, x2, x3: all the model sees."""
        return np.column_stack([self.index_return, self.log_volatility, self.vix])


def _change(values: FloatArray | None, rows: IntArray, weeks: int, *, log: bool) -> FloatArray:
    out = np.full(len(rows), np.nan)
    if values is not None and len(rows) > weeks:
        level = np.log(values[rows]) if log else values[rows]
        out[weeks:] = level[weeks:] - level[:-weeks]
    return out


def weekly_features(series: MarketSeries, config: FeatureConfig) -> WeeklyFeatures:
    rows = week_end_rows(series.sessions, series.next_session)
    count = len(rows)
    daily = np.concatenate([[np.nan], np.diff(np.log(series.index))])
    volatility = np.full(count, np.nan)
    for w in range(config.volatility_weeks, count):
        window = daily[rows[w - config.volatility_weeks] + 1 : rows[w] + 1]
        volatility[w] = np.log(window.std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR))
    flow = np.full(count, np.nan)
    if series.fpi_flow_share is not None:
        for w in range(config.flow_weeks, count):
            flow[w] = series.fpi_flow_share[rows[w - config.flow_weeks] + 1 : rows[w] + 1].sum()
    span = config.moving_average_sessions
    total = np.concatenate([[0.0], np.cumsum(series.index)])
    known = rows + 1 >= span
    below = np.zeros(count, dtype=bool)
    ends = rows[known] + 1
    below[known] = series.index[rows[known]] < (total[ends] - total[ends - span]) / span
    return WeeklyFeatures(
        rows=rows,
        days=tuple(series.sessions[int(t)] for t in rows),
        index_return=_change(series.index, rows, config.return_weeks, log=True),
        log_volatility=volatility,
        vix=series.vix[rows],
        gsec_change=_change(series.gsec_10y, rows, config.change_weeks, log=False),
        usdinr_change=_change(series.usdinr, rows, config.change_weeks, log=True),
        brent_change=_change(series.brent_inr, rows, config.change_weeks, log=True),
        fpi_flow=flow,
        breadth=np.full(count, np.nan) if series.breadth is None else series.breadth[rows],
        below_average=below,
        average_known=known,
    )


# ----------------------------------------------------------------------- hidden Markov model


@dataclass(frozen=True)
class _Params:
    """Parameters of R models at once: every array starts with the model axis."""

    start: FloatArray  # (R, K)
    move: FloatArray  # (R, K, K): move[i, j] = P(j next | i now)
    mean: FloatArray  # (R, K, D)
    cov: FloatArray  # (R, K, D, D)

    def pick(self, index: int) -> _Params:
        s = slice(index, index + 1)
        return _Params(self.start[s], self.move[s], self.mean[s], self.cov[s])


def _log_density(x: FloatArray, params: _Params) -> FloatArray:
    """Log density of each week in each state: ``(R, T, K)``."""
    low = np.linalg.cholesky(params.cov)
    gap = x[None, None, :, :] - params.mean[:, :, None, :]  # (R, K, T, D)
    scaled = np.linalg.solve(low, np.swapaxes(gap, 2, 3))  # (R, K, D, T)
    log_det = 2.0 * np.log(np.diagonal(low, axis1=2, axis2=3)).sum(axis=2)
    value = -0.5 * ((scaled**2).sum(axis=2) + log_det[:, :, None] + x.shape[1] * np.log(2 * np.pi))
    return np.asarray(np.swapaxes(value, 1, 2), dtype=np.float64)


def _forward(density: FloatArray, params: _Params) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Filtered probabilities ``(R, T, K)``, the log-likelihood, and the terms the
    backward pass needs."""
    top = density.max(axis=2, keepdims=True)
    likelihood = np.exp(density - top)
    filtered = np.empty(density.shape)
    scale = np.empty(density.shape[:2])
    now = params.start * likelihood[:, 0]
    for t in range(density.shape[1]):
        if t:
            now = (now[:, None, :] @ params.move)[:, 0, :] * likelihood[:, t]
        scale[:, t] = now.sum(axis=1)
        now = now / scale[:, t, None]
        filtered[:, t] = now
    log_likelihood = (np.log(scale) + top[:, :, 0]).sum(axis=1)
    return filtered, log_likelihood, likelihood / scale[:, :, None]


def _em_step(x: FloatArray, params: _Params, floor: float) -> tuple[_Params, FloatArray]:
    """One Baum-Welch step for all models; also the log-likelihood of ``params``."""
    filtered, log_likelihood, ratio = _forward(_log_density(x, params), params)
    weeks = len(x)
    ahead = np.ones(filtered[:, 0].shape)
    occupancy = np.empty(filtered.shape)
    occupancy[:, -1] = filtered[:, -1]
    moves = np.zeros(params.move.shape)
    for t in range(weeks - 2, -1, -1):
        arriving = ratio[:, t + 1] * ahead
        moves += filtered[:, t, :, None] * arriving[:, None, :]
        ahead = (params.move @ arriving[:, :, None])[:, :, 0]
        occupancy[:, t] = filtered[:, t] * ahead
    moves *= params.move
    size = occupancy.sum(axis=1)  # (R, K)
    mean = np.swapaxes(occupancy, 1, 2) @ x / size[:, :, None]
    gap = x[None, None, :, :] - mean[:, :, None, :]
    weighted = gap * np.swapaxes(occupancy, 1, 2)[:, :, :, None]
    cov = np.swapaxes(weighted, 2, 3) @ gap / size[:, :, None, None]
    cov = 0.5 * (cov + np.swapaxes(cov, 2, 3)) + floor * np.eye(x.shape[1])
    # a small count in every cell keeps each move possible
    moves += 1e-6
    return (
        _Params(occupancy[:, 0], moves / moves.sum(axis=2, keepdims=True), mean, cov),
        log_likelihood,
    )


@dataclass(frozen=True)
class HMMFit:
    """One refit; the states are ordered by their mean log volatility (x2)."""

    record: FitRecord
    centre: FloatArray  # of the training weeks: the features are scaled with these
    spread: FloatArray
    params: _Params = field(repr=False)
    log_likelihood: float
    restarts_agreeing: int  # restarts that ended within 1.0 of the best likelihood
    state_share: FloatArray  # expected share of the training weeks in each state
    converged: bool

    def filtered(self, x: FloatArray) -> FloatArray:
        """P(state of week t | weeks up to t) for each row of ``x``."""
        scaled = (x - self.centre) / self.spread
        probabilities, _, _ = _forward(_log_density(scaled, self.params), self.params)
        return np.asarray(probabilities[0], dtype=np.float64)

    @property
    def means(self) -> FloatArray:
        """State means in the units of the features."""
        return np.asarray(self.params.mean[0] * self.spread + self.centre, dtype=np.float64)

    @property
    def transitions(self) -> FloatArray:
        return np.asarray(self.params.move[0], dtype=np.float64)


def fit_hmm(x: FloatArray, days: Sequence[dt.date], config: HMMConfig) -> HMMFit:
    """Baum-Welch from ``config.restarts`` random starts, all run together; the one with
    the highest likelihood is kept. The draw depends on the seed and on the number of
    weeks only, so a refit is the same whenever it is made."""
    if x.ndim != 2 or len(x) != len(days):
        raise ValueError("one day per row of features")
    if not np.isfinite(x).all():
        raise ValueError("the model needs every feature on every week")
    if len(x) < config.min_weeks:
        raise ValueError(f"{len(x)} weeks; {config.min_weeks} are needed for a fit")
    centre, spread = x.mean(axis=0), x.std(axis=0)
    if (spread == 0).any():
        raise ValueError("a feature does not vary")
    z = (x - centre) / spread
    rng = np.random.default_rng([config.seed, len(x)])
    k, r, d = config.states, config.restarts, x.shape[1]
    picks = np.stack([rng.choice(len(z), size=k, replace=False) for _ in range(r)])
    stay = rng.uniform(0.80, 0.98, (r, k))
    move = np.repeat(((1 - stay) / (k - 1))[:, :, None], k, axis=2)
    move[:, np.arange(k), np.arange(k)] = stay
    params = _Params(
        np.full((r, k), 1.0 / k), move, z[picks], np.broadcast_to(np.cov(z.T), (r, k, d, d)).copy()
    )
    last = np.full(r, -np.inf)
    converged = False
    for _ in range(config.max_iterations):
        params_next, likelihood = _em_step(z, params, config.variance_floor)
        if (likelihood - last < config.tolerance).all():
            converged = True
            break
        params, last = params_next, likelihood
    _, likelihood, _ = _forward(_log_density(z, params), params)
    best = int(likelihood.argmax())
    chosen = params.pick(best)
    order = np.argsort(chosen.mean[0, :, 1], kind="stable")
    chosen = _Params(
        chosen.start[:, order],
        chosen.move[:, order][:, :, order],
        chosen.mean[:, order],
        chosen.cov[:, order],
    )
    share = _forward(_log_density(z, chosen), chosen)[0][0].mean(axis=0)
    return HMMFit(
        FitRecord(days[0], days[-1], len(x)),
        centre,
        spread,
        chosen,
        float(likelihood[best]),
        int((likelihood > likelihood[best] - 1.0).sum()),
        share,
        converged,
    )


# --------------------------------------------------------------------------- rules overlay


@dataclass(frozen=True)
class RuleFlags:
    stress: BoolArray
    rebound: BoolArray
    risk_on: BoolArray
    ready: BoolArray  # enough history for the rules to say anything


def rule_flags(features: WeeklyFeatures, config: RulesConfig) -> RuleFlags:
    """STRESS: VIX above its trailing 80th percentile and the index below its 200-session
    average. REBOUND: STRESS within the last 8 weeks (this one included) and a 4-week
    return above 5%. RISK_ON: VIX below its trailing median and breadth above 60%; never
    without breadth data. The trailing window ends with the week itself."""
    count = len(features.rows)
    stress, risk_on = np.zeros(count, dtype=bool), np.zeros(count, dtype=bool)
    ready = np.zeros(count, dtype=bool)
    for w in range(count):
        window = features.vix[max(0, w - config.lookback_weeks + 1) : w + 1]
        window = window[np.isfinite(window)]
        now = features.vix[w]
        if len(window) < config.min_weeks or not np.isfinite(now) or not features.average_known[w]:
            continue
        ready[w] = True
        high = np.percentile(window, config.stress_vix_percentile)
        stress[w] = now > high and features.below_average[w]
        risk_on[w] = now < np.median(window) and features.breadth[w] > config.risk_on_breadth
    recent = np.array(
        [stress[max(0, w - config.rebound_weeks + 1) : w + 1].any() for w in range(count)],
        dtype=bool,
    )
    with np.errstate(invalid="ignore"):
        rebound = recent & (features.index_return > config.rebound_return)
    return RuleFlags(stress, rebound, risk_on, ready)


def macro_pressure(features: WeeklyFeatures, config: MacroPressureConfig) -> FloatArray:
    """Diagnostic, not a regime: the mean of z(x4), z(x5), z(x6) and -z(x7), each scaled
    over its trailing window. NaN unless all four exist."""
    parts = (
        features.gsec_change,
        features.usdinr_change,
        features.brent_change,
        -features.fpi_flow,
    )
    out = np.full(len(features.rows), np.nan)
    for w in range(len(out)):
        scores = []
        for part in parts:
            window = part[max(0, w - config.lookback_weeks + 1) : w + 1]
            window = window[np.isfinite(window)]
            if len(window) < config.min_weeks or not np.isfinite(part[w]) or np.ptp(window) == 0:
                break
            scores.append((part[w] - window.mean()) / window.std())
        else:
            out[w] = float(np.mean(scores))
    return out


# ------------------------------------------------------------------------- through time


@dataclass(frozen=True)
class Refit:
    fit: HMMFit
    agreement: float  # with the refit before, on the weeks both saw; NaN for the first
    stable: bool


@dataclass(frozen=True)
class RegimePath:
    """What was known at each week end. ``probabilities`` are filtered, NaN where no
    model served the week."""

    features: WeeklyFeatures
    flags: RuleFlags
    probabilities: FloatArray  # (weeks, states)
    source: tuple[Source, ...]
    stress: FloatArray  # P(stress): the model's, or 0 or 1 from the rules
    labels: tuple[str, ...]
    refits: tuple[Refit, ...]
    pressure: FloatArray

    def week_of(self, sessions: int) -> IntArray:
        """For each of the first ``sessions`` rows, the last week that had ended by its
        close; -1 before the first."""
        return np.asarray(
            np.searchsorted(self.features.rows, np.arange(sessions), side="right") - 1,
            dtype=np.int64,
        )

    def daily(self, weekly: FloatArray | BoolArray, sessions: int, before: float) -> FloatArray:
        """A weekly series on every session: the value of the last week that had ended."""
        week = self.week_of(sessions)
        out = np.full(sessions, before, dtype=np.float64)
        out[week >= 0] = np.asarray(weekly, dtype=np.float64)[week[week >= 0]]
        return out

    def daily_labels(self, sessions: int) -> tuple[str, ...]:
        """One label per session, for Stage A's IC by regime."""
        return tuple("unknown" if w < 0 else self.labels[w] for w in self.week_of(sessions))

    def stressed(self, config: RegimeUseConfig) -> BoolArray:
        """Weeks on which the portfolio section should take its stress targets."""
        out: BoolArray = self.stress > config.stress_probability
        return out


def _is_quarter_end(day: dt.date, following: dt.date) -> bool:
    return (day.year, (day.month - 1) // 3) != (following.year, (following.month - 1) // 3)


def regime_path(series: MarketSeries, config: RegimeConfig) -> RegimePath:
    """The model refitted at each quarter end on the weeks up to it, serving the weeks
    after it. A refit that is not stable hands its quarter to the rules, as do the weeks
    before the first refit."""
    features = weekly_features(series, config.features)
    flags = rule_flags(features, config.rules)
    x = features.model_matrix()
    count = len(x)
    in_window = np.array([day >= config.hmm.first_date for day in features.days], dtype=bool)
    usable = np.flatnonzero(in_window & np.isfinite(x).all(axis=1))
    begin = int(usable[0]) if len(usable) else count
    if not np.isfinite(x[begin:]).all():
        raise ValueError("a gap in the index or VIX series after its first complete week")
    probabilities = np.full((count, config.hmm.states), np.nan)
    source: list[Source] = ["rules"] * count
    refits: list[Refit] = []
    current: Refit | None = None
    quarter_from = begin
    ends = [*features.days[1:], series.next_session]
    for w in range(begin, count):
        quarter_end = _is_quarter_end(features.days[w], ends[w])
        if quarter_end or w == count - 1:
            if current is not None and current.stable:
                served = current.fit.filtered(x[begin : w + 1])
                probabilities[quarter_from : w + 1] = served[quarter_from - begin :]
                source[quarter_from : w + 1] = ["hmm"] * (w + 1 - quarter_from)
            if quarter_end and w + 1 - begin >= config.hmm.min_weeks:
                seen = slice(begin, w + 1)
                current = _refit(x[seen], features.days[seen], current, config.hmm)
                refits.append(current)
            quarter_from = w + 1
    labels, stress = [], np.empty(count)
    names = STATES if config.hmm.states == 3 else (STATES[0], STATES[-1])
    for w in range(count):
        if source[w] == "hmm":
            stress[w] = probabilities[w, -1]
            labels.append(names[int(probabilities[w].argmax())])
        else:
            stress[w] = float(flags.stress[w])
            labels.append(
                "unknown"
                if not flags.ready[w]
                else "stress"
                if flags.stress[w]
                else "calm"
                if flags.risk_on[w]
                else "normal"
            )
    return RegimePath(
        features,
        flags,
        probabilities,
        tuple(source),
        stress,
        tuple(labels),
        tuple(refits),
        macro_pressure(features, config.macro_pressure),
    )


def _refit(
    x: FloatArray, days: Sequence[dt.date], before: Refit | None, config: HMMConfig
) -> Refit:
    fit = fit_hmm(x, days, config)
    agreement = float("nan")
    if before is not None:
        shared = x[: before.fit.record.rows]
        agreement = float(
            (
                fit.filtered(shared).argmax(axis=1) == before.fit.filtered(shared).argmax(axis=1)
            ).mean()
        )
    stable = bool(fit.state_share.min() >= config.min_state_share) and not (
        agreement < config.min_agreement
    )
    return Refit(fit, agreement, stable)


# --------------------------------------------------------------------- how it may be used


@dataclass(frozen=True)
class MomentumGuard:
    multiplier: FloatArray  # per session, in [0, 1]
    volatility: FloatArray  # annualised, of the momentum factor return
    target: FloatArray  # median of the volatility so far


def momentum_multiplier(
    factor_return: FloatArray, rebound: BoolArray, config: MomentumGuardConfig
) -> MomentumGuard:
    """Weight multiplier of the momentum family: ``min(1, target / volatility)``, halved
    in REBOUND. ``factor_return`` is the daily return of our own long-short momentum
    portfolio, ``rebound`` the flag on every session.

    The spec's target is the full-sample median of the volatility. A backtest cannot know
    that, so the median of the values up to the session is used."""
    if factor_return.shape != rebound.shape:
        raise ValueError("one rebound flag per session")
    if not np.isfinite(factor_return).all():
        raise ValueError("the momentum factor return needs a value on every session")
    n, span = len(factor_return), config.volatility_sessions
    volatility = np.full(n, np.nan)
    if n >= span:
        windows = np.lib.stride_tricks.sliding_window_view(factor_return, span)
        volatility[span - 1 :] = windows.std(axis=1, ddof=1) * np.sqrt(SESSIONS_PER_YEAR)
    target = np.full(n, np.nan)
    for t in range(span - 1 + config.min_history_sessions - 1, n):
        target[t] = np.median(volatility[span - 1 : t + 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.minimum(1.0, target / volatility)
    multiplier = np.where(np.isfinite(scaled), scaled, 1.0)
    return MomentumGuard(
        np.where(rebound, config.rebound_multiplier * multiplier, multiplier), volatility, target
    )


def guard_weights(
    weights: Mapping[str, float], families: Mapping[str, str], multiplier: float
) -> dict[str, float]:
    """The composite's weights with the momentum family scaled down. The composite is
    ranked again afterwards, so the others need no scaling up."""
    if not 0 <= multiplier <= 1:
        raise ValueError("the multiplier lies between 0 and 1")
    return {
        name: weight * (multiplier if families[name] == "momentum" else 1.0)
        for name, weight in weights.items()
    }


def states_with_history(path: RegimePath, config: RegimeUseConfig) -> tuple[str, ...]:
    """The regimes that may have estimates of their own: those with 24 months of weeks
    in the training data of the latest refit."""
    if not path.refits:
        return ()
    fit = path.refits[-1].fit
    names = STATES if len(fit.state_share) == 3 else (STATES[0], STATES[-1])
    weeks = fit.state_share * fit.record.rows
    return tuple(n for n, w in zip(names, weeks, strict=True) if w >= config.min_state_weeks)


@dataclass(frozen=True)
class ConditionalUse:
    enabled: bool
    dates: int
    conditional: float  # mean
    unconditional: float
    t: float  # of the difference, Newey-West


def conditional_use(
    conditional: FloatArray,
    unconditional: FloatArray,
    days: Sequence[dt.date],
    config: RegimeUseConfig,
    *,
    horizon: int,
) -> ConditionalUse:
    """T18: a regime-dependent variant is used only if it beats the same thing without
    the regime, out of sample since 2018, with t >= 2 on the difference. The two series
    are per date (rank IC or net return); ``horizon`` is the label's, for the lags."""
    if not len(conditional) == len(unconditional) == len(days):
        raise ValueError("the two series and the days must be equally long")
    keep = np.array([day >= config.evaluate_from for day in days], dtype=bool)
    a, b = conditional[keep], unconditional[keep]
    if len(a) < 2 * horizon + 2:
        raise ValueError(f"too few dates since {config.evaluate_from}")
    gap = a - b
    t = 0.0 if np.ptp(gap) == 0 else mean_t_stat(gap, horizon=horizon)
    return ConditionalUse(t >= config.min_t, len(a), float(a.mean()), float(b.mean()), float(t))
