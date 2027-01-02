"""Statistical challenger of BT-IND1 and its two alarms (spec 07 s5.6; ticket P3-09).

Principal components of the returns that the country factor leaves over. The model knows
no sectors and no styles, so a common risk for which BT-IND1 has no factor shows up here:
as a higher forecast for a book that carries it, and as a component that resembles none
of BT-IND1's factors. Volatilities are estimated as in BT-IND1, so the two forecasts
differ by their correlations only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.risk.covariance import decay, raw_covariance, shrink_to_size_group, specific_volatility
from bt.risk.exposures import Exposures
from bt.risk.factor_returns import FactorReturns
from bt.risk.model import Snapshot
from bt.risk.model_config import ChallengerConfig, RiskModelConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

TINY = 1e-300


@dataclass(frozen=True)
class Challenger:
    snapshot: Snapshot  # factors COUNTRY, PC1, PC2, ...; used like the one of BT-IND1
    closest: tuple[str, ...]  # per component: the factor of BT-IND1 most correlated with it
    correlation: FloatArray  # and the size of that correlation
    explained: FloatArray  # share of the component that all factors explain together


def challenger(
    exposures: Exposures, returns: FactorReturns, base: Snapshot, config: RiskModelConfig
) -> Challenger:
    """The forecast for the day and the names of ``base``, the short-horizon forecast of
    BT-IND1, whose regime adjustment it shares."""
    pca, cov = config.challenger, config.covariance["short"]
    begin = int(np.argmax(np.isfinite(returns.country)))
    rows = slice(max(begin, base.row + 1 - pca.window_sessions), base.row + 1)
    estimation = exposures.estimation[base.row, base.names]
    if estimation.sum() <= pca.factors:
        raise ValueError(f"{estimation.sum()} names cannot carry {pca.factors} components")

    left = exposures.returns[rows][:, base.names] - returns.country[rows, None]
    have = np.isfinite(left)
    left = np.where(have, left, 0.0)
    w = decay(len(left), pca.half_life)[:, None]
    scale = np.sqrt((w * left**2).sum(axis=0) / np.maximum((w * have).sum(axis=0), TINY))
    z = left / np.maximum(scale, TINY)
    core = z[:, estimation]
    values, vectors = np.linalg.eigh(core.T @ (w * core))
    top = slice(None, -pca.factors - 1, -1)
    components = core @ vectors[:, top] / np.sqrt(values[top])  # variance 1, uncorrelated
    loadings = _loadings(z, have, components, w, pca.min_observations)
    rest = np.where(have, left - components @ loadings.T * scale, np.nan)

    factor = raw_covariance(
        np.column_stack([returns.country[rows], components]),
        cov.model_copy(update={"correlation_half_life": pca.half_life, "correlation_lags": 0}),
    )
    own, _, _ = specific_volatility(rest, cov.volatility_half_life, config.specific)
    cap = exposures.cap[base.row, base.names]
    known = np.isfinite(own)
    own = np.where(known, own, np.average(own[known], weights=cap[known]))
    specific = shrink_to_size_group(
        own, cap, config.specific.size_groups, config.specific.shrinkage_q
    ).volatility
    snapshot = Snapshot(
        base.row,
        base.names,
        base.ids,
        ("COUNTRY", *(f"PC{k + 1}" for k in range(pca.factors))),
        np.column_stack([np.ones(len(cap)), loadings * scale[:, None]]),
        base.factor_multiplier * factor,
        base.specific_multiplier * specific**2,
        base.factor_multiplier,
        base.specific_multiplier,
    )

    groups = np.unique(exposures.group[base.row, base.names])
    known_returns = returns.columns(rows, groups)
    a, b = (np.sqrt(w) * (x - (w * x).sum(axis=0)) for x in (components, known_returns))
    size = np.sqrt((a**2).sum(axis=0))
    # an industry that gets its first share today has made nothing so far
    moved = np.maximum(np.sqrt((b**2).sum(axis=0)), TINY)
    correlation = np.abs(a.T @ b) / np.outer(size, moved)
    fitted = b @ np.linalg.lstsq(b, a, rcond=None)[0]
    return Challenger(
        snapshot,
        tuple(base.factors[j] for j in correlation.argmax(axis=1)),
        correlation.max(axis=1),
        (fitted**2).sum(axis=0) / size**2,
    )


def _loadings(
    z: FloatArray, have: BoolArray, components: FloatArray, w: FloatArray, min_observations: int
) -> FloatArray:
    """Regression of every name on the components over the days it has a return. For a
    full history these are the scaled eigenvectors."""
    k = components.shape[1]
    pairs = (components[:, :, None] * components[:, None, :]).reshape(len(z), k * k)
    gram = ((w * have).T @ pairs).reshape(-1, k, k)
    gram[have.sum(axis=0) < min_observations] = np.eye(k)
    target = (w * z).T @ components
    return np.asarray(np.linalg.solve(gram, target[:, :, None])[:, :, 0], dtype=np.float64)


# ------------------------------------------------------------------------------- alarms


def volatility_alarm(
    challenger: FloatArray, model: FloatArray, config: ChallengerConfig
) -> BoolArray:
    """Per day: the challenger's forecast for the book was above ``alarm_ratio`` times
    BT-IND1's on this and the days before it, ``alarm_sessions`` in a row."""
    above = np.asarray(challenger > config.alarm_ratio * model)
    out = np.zeros(above.shape, dtype=np.bool_)
    n = config.alarm_sessions
    if len(above) >= n:
        out[n - 1 :] = np.lib.stride_tricks.sliding_window_view(above, n, axis=0).all(axis=-1)
    return out


@dataclass(frozen=True)
class MissingFactor:
    """A "missing factor" ticket. A high ``explained`` means a mixture of known factors
    rather than a new one."""

    component: str
    risk_share: float  # of the book's variance
    closest: str
    correlation: float
    explained: float
    ids: tuple[int, ...]  # the five names that give the book most of its exposure to it

    def __str__(self) -> str:
        return (
            f"{self.component} carries {self.risk_share:.0%} of the book's variance; closest "
            f"known factor {self.closest} (correlation {self.correlation:.2f}), all known "
            f"factors together explain {self.explained:.0%} of it; mostly from ids "
            f"{', '.join(map(str, self.ids))}"
        )


def missing_factors(
    model: Challenger, weights: FloatArray, config: ChallengerConfig
) -> tuple[MissingFactor, ...]:
    """The components with a large part in the risk of the book (``weights`` over
    ``snapshot.names``) that resemble no factor of BT-IND1."""
    s = model.snapshot
    parts = weights[:, None] * s.exposures
    exposure = parts.sum(axis=0)
    share = exposure * (s.factor_covariance @ exposure) / s.variance(weights)
    out = []
    for k, component in enumerate(s.factors[1:]):
        if share[k + 1] > config.alarm_risk_share and (
            model.correlation[k] < config.alarm_correlation
        ):
            order = np.argsort(-parts[:, k + 1] * np.sign(exposure[k + 1]), kind="stable")
            out.append(
                MissingFactor(
                    component,
                    float(share[k + 1]),
                    model.closest[k],
                    float(model.correlation[k]),
                    float(model.explained[k]),
                    tuple(s.ids[i] for i in order[:5]),
                )
            )
    return tuple(out)
