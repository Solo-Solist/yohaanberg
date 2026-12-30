"""From the panels to the score and the expected returns of every session (spec 04 s4 and
s5, as far as they are built; ticket P4-03).

``work_out`` goes the whole way each evening: factors, labels, the monthly refits of the
linear baseline for each horizon, the blend, and the map from score to return. It reads
nothing but the panels and keeps nothing from one evening to the next, so a backtest and the
evening run that are given the same data get the same numbers.

How much history that takes, in sessions: 240 until a name can be in the universe, then 24
month ends with a finished label until there are weights, then 12 more until the score has a
record of its own from which a return can be expected. ``Signals.missing`` says which of
these is not there yet.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from bt.common.config import HorizonsConfig, load_yaml_model
from bt.factors.config import FactorsConfig, load_factors
from bt.factors.price_volume import PRICE_VOLUME, BoolArray, FloatArray, compute_price_volume, lag
from bt.factors.stage_a import preprocessed_scores, rank_ic_series
from bt.signals.calibration import Calibrated, calibrate, residual_volatility
from bt.signals.config import CalibrationConfig, EnsembleConfig, load_calibration, load_ensemble
from bt.signals.ensemble import ensemble_score
from bt.signals.linear import (
    ICHistory,
    LinearFit,
    month_end_rows,
    monthly_ic_history,
    refit_monthly,
    walk_forward_composite,
)
from bt.signals.panels import Panels
from bt.signals.targets import (
    Targets,
    build_targets,
    month_end_schedule,
    residual_targets,
)

BETA = "BETA_BAB"


@dataclass(frozen=True)
class SignalsConfig:
    factors: FactorsConfig
    ensemble: EnsembleConfig
    calibration: CalibrationConfig
    horizons: HorizonsConfig

    @classmethod
    def load(cls, config_dir: Path) -> SignalsConfig:
        return cls(
            load_factors(config_dir),
            load_ensemble(config_dir),
            load_calibration(config_dir),
            load_yaml_model(config_dir / "horizons.yaml", HorizonsConfig),
        )


@dataclass(frozen=True)
class Signals:
    """Panels are ``(sessions, names)``, NaN where there is nothing to say."""

    sessions: tuple[dt.date, ...]
    ids: tuple[int, ...]
    factors: dict[str, FloatArray]  # preprocessed, as the weights apply to them
    scored: BoolArray
    fits: dict[int, list[LinearFit]]  # by horizon
    score: FloatArray
    volatility: FloatArray  # of the daily residual return
    calibrated: Calibrated
    history: dict[int, tuple[ICHistory, ICHistory]]  # by horizon: of the factors, of their score

    @cached_property
    def missing(self) -> str:
        """Why the last session has no expected returns; empty when it has them."""
        if not self.scored[-1].any():
            return "no share can be scored: too few sessions with prices, or too little data"
        if not np.isfinite(self.score[-1]).any():
            return "no weights yet: they need 24 month ends whose labels are finished"
        if not all(np.isfinite(panel[-1]).any() for panel in self.calibrated.expected.values()):
            return "no expected returns yet: they need 12 month ends of the score itself"
        return ""


def _first_refit(
    history: ICHistory, sessions: Sequence[dt.date], min_months: int
) -> dt.date | None:
    """The first month end by which a factor has enough finished ICs."""
    for row in month_end_rows(sessions):
        known = np.isfinite(history.as_of(sessions[row]).ic).sum(axis=0)
        if len(known) and known.max() >= min_months:
            return sessions[int(row)]
    return None


def _baseline(
    factors: dict[str, FloatArray],
    scored: BoolArray,
    targets: Targets,
    sessions: Sequence[dt.date],
    config: FactorsConfig,
) -> tuple[ICHistory, list[LinearFit], FloatArray]:
    """The monthly ICs of one horizon, the refits and what they predict for each session."""
    horizon, min_names = targets.horizon, config.stage_a.min_names
    linear = config.linear.model_copy(update={"horizon_sessions": horizon})
    ends = np.zeros(len(sessions), dtype=bool)
    ends[month_end_rows(sessions)] = True
    asked = scored & ends[:, None]  # only the ICs of month ends are read
    daily = {
        name: rank_ic_series(z, targets.residual, asked, min_names) for name, z in factors.items()
    }
    history = monthly_ic_history(daily, sessions, horizon, skip=targets.skip)
    first = _first_refit(history, sessions, linear.min_months)
    if first is None:
        return history, [], np.full(scored.shape, np.nan)
    rows, weights = month_end_schedule(sessions, horizon, config.targets)
    fits = refit_monthly(
        history,
        factors,
        scored,
        targets,
        sessions,
        PRICE_VOLUME,
        linear,
        sample_rows=rows.tolist(),
        sample_weights=weights.tolist(),
        first_refit=first,
    )
    return history, fits, walk_forward_composite(fits, factors, scored, sessions)


def work_out(panels: Panels, config: SignalsConfig, factors: Sequence[str]) -> Signals:
    """``factors``: names of ``PRICE_VOLUME`` that may get a weight."""
    panel, sessions = panels.panel, panels.panel.sessions
    rules, stale = config.factors, config.factors.price_volume.max_stale_sessions
    raw = compute_price_volume(panel, rules.price_volume)
    z = preprocessed_scores(
        {name: raw[name] for name in factors},
        {name: PRICE_VOLUME[name].spec for name in factors},
        panels.sections,
        rules.preprocess,
    )
    absent = np.mean([~np.isfinite(panel) for panel in z.values()], axis=0)
    scored = panel.universe & (absent <= rules.preprocess.max_missing_share)
    targets = build_targets(panel, raw[BETA], rules.targets, max_stale_sessions=stale)

    known, fits, predictions, records = {}, {}, {}, {}
    for horizon, target in targets.items():
        known[horizon], fits[horizon], predicted = _baseline(z, scored, target, sessions, rules)
        predictions[horizon] = {config.ensemble.baseline: predicted}
        daily = rank_ic_series(predicted, target.residual, scored, rules.stage_a.min_names)
        records[horizon] = monthly_ic_history(
            {config.ensemble.baseline: daily}, sessions, horizon, skip=target.skip
        )
    neutral = config.ensemble.neutralisation
    score = ensemble_score(
        predictions,
        records,
        panels.sections,
        {name: raw[name] for name in neutral.styles if name not in neutral.pending_styles},
        {},  # no other member has passed T14
        config.ensemble,
        horizon_weights=config.horizons.blend_manual_mode,
        half_life=config.horizons.signal_smoothing_half_life_sessions,
    ).score

    # The residual return of a day is the label of one session, seen once it is over.
    one = residual_targets(panel, raw[BETA], 1, rules.targets, max_stale_sessions=stale)
    volatility = residual_volatility(
        lag(one.residual, one.skip + 1), config.calibration.expected_return
    )
    calibrated = calibrate(score, targets, volatility, sessions, config.calibration, rules.linear)
    history = {h: (known[h], replace(records[h], factors=("the score",))) for h in targets}
    return Signals(sessions, panel.ids, z, scored, fits, score, volatility, calibrated, history)
