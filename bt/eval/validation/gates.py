"""Promotion gates G1 to G6 of spec 08 s5.3: the ones decided by the validation library.

Each function takes statistics that were already computed and returns a ``GateOutcome``
with the numbers behind the verdict. G7 to G11 (robustness, attribution, capacity,
vault, calibration) need engine reruns and data and are evaluated by the report code.

The thresholds are the spec's starting values. ``GateThresholds`` can be made stricter
and refuses any value looser than the spec: a gate is never relaxed to let a strategy
pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np
from numpy.typing import ArrayLike

from bt.common.errors import BTError
from bt.eval import metrics
from bt.eval.validation.overfit import EffectiveTrials, PBOResult
from bt.eval.validation.spa import SPAResult


class GateRelaxedError(BTError):
    """A threshold was set looser than the spec allows."""


# (spec value, direction): "min" = the statistic must be at least this, so a stricter
# setting is higher; "max" = at most this, so a stricter setting is lower.
_SPEC: dict[str, tuple[float, str]] = {
    "g1_t_new": (3.0, "min"),
    "g1_t_replication": (2.0, "min"),
    "g2_median_sharpe": (0.5, "min"),
    "g2_share_positive": (0.8, "min"),
    "g2_drawdown_multiple": (1.5, "max"),
    "g3_dsr": (0.95, "min"),
    "g4_pbo": (0.10, "max"),
    "g4_prob_oos_loss": (0.20, "max"),
    "g5_expected_max_sharpe": (1.0, "max"),
    "g5_alpha": (0.05, "max"),
    "g6_p_value": (0.05, "max"),
}


@dataclass(frozen=True, slots=True)
class GateThresholds:
    g1_t_new: float = 3.0
    g1_t_replication: float = 2.0
    g2_median_sharpe: float = 0.5
    g2_share_positive: float = 0.8
    g2_drawdown_multiple: float = 1.5
    g3_dsr: float = 0.95
    g4_pbo: float = 0.10
    g4_prob_oos_loss: float = 0.20
    g5_expected_max_sharpe: float = 1.0
    g5_alpha: float = 0.05
    g6_p_value: float = 0.05

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            spec, direction = _SPEC[item.name]
            looser = value < spec if direction == "min" else value > spec
            if looser or not math.isfinite(value):
                raise GateRelaxedError(
                    f"{item.name} = {value} is looser than the spec's {spec}; "
                    "a gate can only be tightened"
                )


SPEC_THRESHOLDS = GateThresholds()


@dataclass(frozen=True, slots=True)
class GateOutcome:
    gate: str
    passed: bool
    values: dict[str, float] = field(default_factory=dict)
    detail: str = ""


def g1_signal_significance(
    ic_series: ArrayLike,
    horizon: int,
    *,
    replication: bool = False,
    thresholds: GateThresholds = SPEC_THRESHOLDS,
) -> GateOutcome:
    """Mean rank IC with a Newey-West t-statistic (lag = the larger of horizon - 1 and
    the automatic rule): at least 3.0 for a new signal, 2.0 for a pre-registered
    replication of a published anomaly."""
    ic = np.asarray(ic_series, dtype=np.float64)
    lag = metrics.newey_west_lag(len(ic), horizon)
    t = metrics.mean_t_stat(ic, lags=lag)
    need = thresholds.g1_t_replication if replication else thresholds.g1_t_new
    return GateOutcome(
        "G1",
        bool(t >= need),
        {"mean_ic": float(ic.mean()), "t_stat": t, "lags": float(lag), "threshold": need},
        "replication" if replication else "new signal",
    )


def g2_oos_paths(
    path_returns: ArrayLike,
    *,
    risk_budget_drawdown: float,
    periods: int = 252,
    thresholds: GateThresholds = SPEC_THRESHOLDS,
) -> GateOutcome:
    """Distribution over the combinatorial CV paths (rows) of the annualised net Sharpe
    ratio (or information ratio, when the rows are active returns): median at least
    0.5, at least 80% of paths positive, worst path drawdown within 1.5 times the
    strategy's drawdown budget."""
    paths = np.asarray(path_returns, dtype=np.float64)
    if paths.ndim != 2 or paths.shape[0] < 1:
        raise ValueError("path returns must be paths x periods")
    if risk_budget_drawdown <= 0:
        raise ValueError("the drawdown budget must be positive")
    ratios = np.array([metrics.sharpe_annualised(row, periods) for row in paths])
    worst = max(metrics.drawdown(metrics.nav_from_returns(row)).max_drawdown for row in paths)
    median, share = float(np.median(ratios)), float((ratios > 0).mean())
    limit = thresholds.g2_drawdown_multiple * risk_budget_drawdown
    passed = (
        median >= thresholds.g2_median_sharpe
        and share >= thresholds.g2_share_positive
        and worst <= limit
    )
    return GateOutcome(
        "G2",
        bool(passed),
        {
            "median_sharpe": median,
            "share_positive": share,
            "worst_drawdown": worst,
            "drawdown_limit": limit,
            "paths": float(len(paths)),
        },
    )


def _deflated(returns: ArrayLike, trials: int, variance: float) -> float:
    r = np.asarray(returns, dtype=np.float64)
    return metrics.deflated_sharpe_ratio(
        metrics.sharpe_ratio(r),
        len(r),
        metrics.skewness(r),
        metrics.kurtosis(r),
        trials=trials,
        variance=variance,
    )


def g3_deflated_sharpe(
    returns: ArrayLike, trials: EffectiveTrials, *, thresholds: GateThresholds = SPEC_THRESHOLDS
) -> GateOutcome:
    """Deflated Sharpe ratio of the walk-forward net returns with the effective number
    of trials: at least 0.95. The version with every raw trial is always reported."""
    effective = _deflated(returns, trials.k_eff, trials.variance)
    raw = _deflated(returns, trials.n_raw, trials.variance_raw)
    return GateOutcome(
        "G3",
        bool(effective >= thresholds.g3_dsr),
        {
            "dsr_k_eff": effective,
            "dsr_n_raw": raw,
            "k_eff": float(trials.k_eff),
            "n_raw": float(trials.n_raw),
        },
    )


def g4_overfitting(pbo: PBOResult, *, thresholds: GateThresholds = SPEC_THRESHOLDS) -> GateOutcome:
    """Probability of backtest overfitting at most 0.10 and probability of an
    out-of-sample loss at most 0.20."""
    passed = pbo.pbo <= thresholds.g4_pbo and pbo.prob_oos_loss <= thresholds.g4_prob_oos_loss
    return GateOutcome(
        "G4",
        bool(passed),
        {
            "pbo": pbo.pbo,
            "prob_oos_loss": pbo.prob_oos_loss,
            "trials": float(pbo.trials),
            "combinations": float(pbo.combinations),
        },
    )


def g5_length(
    returns: ArrayLike,
    k_eff: int,
    *,
    periods: int = 252,
    thresholds: GateThresholds = SPEC_THRESHOLDS,
) -> GateOutcome:
    """The development sample is at least as long as the minimum backtest length for
    ``k_eff`` trials (expected maximum Sharpe 1.0 a year) and as the minimum track
    record length against a Sharpe ratio of zero at 5%."""
    r = np.asarray(returns, dtype=np.float64)
    years = len(r) / periods
    min_btl = (
        0.0
        if k_eff < 2
        else metrics.min_backtest_length_years(k_eff, thresholds.g5_expected_max_sharpe)
    )
    min_trl = metrics.min_track_record_length(
        metrics.sharpe_ratio(r),
        metrics.skewness(r),
        metrics.kurtosis(r),
        benchmark_sharpe=0.0,
        alpha=thresholds.g5_alpha,
    )
    return GateOutcome(
        "G5",
        bool(years >= min_btl and len(r) >= min_trl),
        {
            "years": years,
            "min_backtest_years": min_btl,
            "observations": float(len(r)),
            "min_track_record": min_trl,
        },
    )


def g6_data_snooping(
    spa: SPAResult,
    selected: int,
    superior: tuple[int, ...],
    *,
    thresholds: GateThresholds = SPEC_THRESHOLDS,
) -> GateOutcome:
    """Hansen's consistent SPA p-value over the variant family at most 0.05, and the
    selected variant in the stepwise set of superior variants."""
    in_set = selected in superior
    return GateOutcome(
        "G6",
        bool(spa.p_consistent <= thresholds.g6_p_value and in_set),
        {
            "p_consistent": spa.p_consistent,
            "p_upper": spa.p_upper,
            "selected_in_set": float(in_set),
        },
    )
