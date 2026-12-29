"""Risk model BT-IND1 (spec 07 s5; ticket P3-08): the walk through time.

``build_exposures`` -> ``factor_returns`` -> ``snapshots``. The snapshot of row ``t`` is
the forecast for the session after it: exposures ``X``, factor covariance ``F`` and
specific variances, all from data up to the close of ``t``.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bt.risk.covariance import (
    adjust_eigenfactors,
    eigen_bias,
    raw_covariance,
    regime_multiplier,
    specific_risk,
)
from bt.risk.exposures import Exposures
from bt.risk.factor_returns import FactorReturns
from bt.risk.model_config import RiskModelConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

SESSIONS_PER_YEAR = 252


@dataclass(frozen=True)
class Snapshot:
    """The forecast made at the close of ``row``. Variances are per session."""

    row: int
    names: IntArray  # columns of the panel that are modelled
    ids: tuple[int, ...]
    factors: tuple[str, ...]
    exposures: FloatArray  # (names, factors)
    factor_covariance: FloatArray
    specific_variance: FloatArray
    factor_multiplier: float  # lambda^2 of the regime adjustment
    specific_multiplier: float

    def variance(self, weights: FloatArray) -> FloatArray:
        """Predicted variance of one portfolio, or of each row of several."""
        loads = weights @ self.exposures
        common = ((loads @ self.factor_covariance) * loads).sum(axis=-1)
        return np.asarray(common + weights**2 @ self.specific_variance, dtype=np.float64)

    def volatility(self, weights: FloatArray, *, annual: bool = False) -> FloatArray:
        scale = SESSIONS_PER_YEAR if annual else 1
        return np.sqrt(self.variance(weights) * scale)

    def covariance(self) -> FloatArray:
        common = self.exposures @ self.factor_covariance @ self.exposures.T
        return np.asarray(common + np.diag(self.specific_variance), dtype=np.float64)

    def with_events(self, ids: Collection[int], multiple: float) -> Snapshot:
        """Names with a known event on the session (results, index rebalance, F&O ban
        entry, block deal) at ``multiple`` times their normal specific volatility."""
        hit = np.isin(np.array(self.ids), np.array(sorted(ids)))
        return Snapshot(
            self.row,
            self.names,
            self.ids,
            self.factors,
            self.exposures,
            self.factor_covariance,
            np.where(hit, multiple**2, 1.0) * self.specific_variance,
            self.factor_multiplier,
            self.specific_multiplier,
        )


def group_name(group: int, sectors: int) -> str:
    return f"SECTOR_{group}" if group < sectors else f"MACRO_{group - sectors}"


def snapshots(
    exposures: Exposures,
    returns: FactorReturns,
    config: RiskModelConfig,
    *,
    horizon: Literal["short", "long"] = "short",
    first: int = 0,
) -> Iterator[Snapshot]:
    """The forecasts of every row from the first that has ``history.min_sessions`` factor
    returns behind it; those before row ``first`` are computed (the regime adjustments
    need them) but not returned."""
    cov, hist = config.covariance[horizon], config.history
    valid = np.isfinite(returns.country)
    if not valid.any():
        return
    begin = int(np.argmax(valid))
    if not valid[begin:].all():
        missing = begin + int(np.argmin(valid[begin:]))
        raise ValueError(f"no factor returns on row {missing}, inside the history")
    factor_bias: list[float] = []
    specific_bias: list[float] = []
    bias: FloatArray | None = None
    bias_columns: tuple[int, ...] = ()
    bias_row = 0
    sigma_factor: FloatArray | None = None
    sigma_specific = np.full(exposures.returns.shape[1], np.nan)
    active = np.zeros(0, dtype=np.int64)
    for t in range(begin + hist.min_sessions - 1, len(valid)):
        # how yesterday's forecasts, before their regime adjustment, fared today
        if sigma_factor is not None:
            today = np.concatenate(
                [[returns.country[t]], returns.group[t, active], returns.style[t]]
            )
            factor_bias.append(float(((today / sigma_factor) ** 2).mean()))
            seen = np.isfinite(returns.specific[t]) & np.isfinite(sigma_specific)
            ratio = (returns.specific[t, seen] / sigma_specific[seen]) ** 2
            specific_bias.append(float(np.average(ratio, weights=exposures.cap[t - 1, seen])))
        modelled = np.flatnonzero(exposures.modelled[t])
        group = exposures.group[t, modelled]
        active = np.unique(group)
        begin_window = max(begin, t - hist.window_sessions + 1)
        window = slice(begin_window, t + 1)
        history = np.column_stack(
            [returns.country[window], returns.group[window][:, active], returns.style[window]]
        )
        raw = raw_covariance(history, cov)
        columns = tuple(active.tolist())
        stale = bias is None or t - bias_row >= config.eigenfactor.refresh_sessions
        if stale or columns != bias_columns:
            bias = eigen_bias(raw, len(history), cov, config.eigenfactor, t)
            bias_columns, bias_row = columns, t
        assert bias is not None
        factor = adjust_eigenfactors(raw, bias, config.eigenfactor.scale)
        sigma_factor = np.sqrt(np.diagonal(factor))

        dummies = (group[:, None] == active[None, :]).astype(np.float64)
        matrix = np.column_stack([np.ones(len(modelled)), dummies, exposures.style[t, modelled]])
        cap = exposures.cap[t, modelled]
        sigma = specific_risk(
            returns.specific[window][:, modelled],
            matrix,
            cap,
            cov.volatility_half_life,
            config.specific,
        )
        sigma_specific = np.full(exposures.returns.shape[1], np.nan)
        sigma_specific[modelled] = sigma
        if t < first:
            continue
        scale_f = regime_multiplier(np.array(factor_bias), cov.vra_half_life, hist.vra_min_sessions)
        scale_s = regime_multiplier(
            np.array(specific_bias), cov.vra_half_life, hist.vra_min_sessions
        )
        yield Snapshot(
            t,
            modelled,
            tuple(exposures.ids[i] for i in modelled),
            (
                "COUNTRY",
                *(group_name(int(g), exposures.sectors) for g in active),
                *exposures.styles,
            ),
            matrix,
            scale_f * factor,
            scale_s * sigma**2,
            scale_f,
            scale_s,
        )
