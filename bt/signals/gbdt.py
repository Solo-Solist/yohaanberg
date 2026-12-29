"""Stage C, members C1 and C2: gradient-boosted trees (spec 04 s4.5; ticket P3-03).

C1 is a LightGBM regression on the rank-gauss label, stopped early on the mean daily
rank IC of the validation window. C2 is a pair of LambdaRank models, one that ranks the
top quintile of each date high (long) and one that ranks the bottom quintile high
(short); the member's score is long minus short.

A refit, on a date ``as_of``, sees the samples whose label was complete by then
(``fit_members`` refuses others). The window is the spec's: validation is the last 24
months of those samples; training is everything whose label was complete before the
first validation date (the purge, pitfall P21), and it must span 7 years.

A member is off until ``bt.signals.members.promotion`` says otherwise (spec 04 T14).

LightGBM is an optional dependency (extra ``ml``); only this module imports it.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from bt.common.hashing import sha256_hex
from bt.factors.preprocess import FitRecord, LeakageError, rank_gauss
from bt.signals.config import MembersConfig
from bt.signals.linear import Samples, mean_date_rank_ic
from bt.signals.members import Window, group_sizes, training_window

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

Kind = Literal["regression", "rank_long", "rank_short"]
REGRESSION, RANK = "gbdt_regression", "gbdt_rank"


def relevance(y: FloatArray, dates: IntArray, levels: int) -> IntArray:
    """Quantile of the label within its date: 0 (lowest) to ``levels - 1``."""
    out = np.zeros(len(y), dtype=np.int64)
    start = 0
    for size in group_sizes(dates):
        ranks = rankdata(y[start : start + size], method="ordinal").astype(np.int64) - 1
        out[start : start + size] = ranks * levels // size
        start += int(size)
    return out


# -------------------------------------------------------------------------------- models


@dataclass(frozen=True)
class GBDTModel:
    kind: Kind
    features: tuple[str, ...]
    booster: lgb.Booster = field(repr=False, compare=False)
    rounds: int  # trees kept: the best round of the validation window
    metric: str
    validation_score: float
    train_samples: int
    validation_samples: int

    def predict(self, x: FloatArray) -> FloatArray:
        if x.ndim != 2 or x.shape[1] != len(self.features):
            raise ValueError(f"expected {len(self.features)} feature columns")
        return np.asarray(self.booster.predict(x, num_iteration=self.rounds), dtype=np.float64)

    @property
    def digest(self) -> str:
        """Hash of the trees: equal for equal data and settings."""
        return sha256_hex(self.booster.model_to_string(num_iteration=self.rounds).encode())


def _params(config: MembersConfig, features: Sequence[str], kind: Kind) -> dict[str, Any]:
    g = config.gbdt
    unknown = sorted(set(g.monotone) - set(features))
    if unknown:
        raise ValueError(f"monotone constraints name unknown features {unknown}")
    params: dict[str, Any] = {
        "num_leaves": g.num_leaves,
        "max_depth": g.max_depth,
        "learning_rate": g.learning_rate,
        "min_data_in_leaf": g.min_data_in_leaf,
        "feature_fraction": g.feature_fraction,
        "bagging_fraction": g.bagging_fraction,
        "bagging_freq": g.bagging_freq,
        "lambda_l2": g.lambda_l2,
        "seed": g.seed,
        "num_threads": g.num_threads,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    if g.monotone:
        # the short model ranks low labels high, so its constraints point the other way
        flip = -1 if kind == "rank_short" else 1
        params["monotone_constraints"] = [flip * g.monotone.get(name, 0) for name in features]
    if kind == "regression":
        params |= {"objective": "regression", "metric": "None"}
    else:
        params |= {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [config.rank.ndcg_at],
            "lambdarank_truncation_level": config.rank.truncation_level,
        }
    return params


def fit_model(samples: Samples, window: Window, config: MembersConfig, kind: Kind) -> GBDTModel:
    """One model on the training part of the window, stopped at the round the
    validation part scores best: mean daily rank IC for the regression, NDCG at the
    configured depth for the rank models."""
    train, valid = window.train, window.validation
    names = list(samples.factors)
    params = _params(config, names, kind)
    feval = None
    if kind == "regression":
        label: NDArray[Any] = samples.y
        groups: tuple[IntArray | None, IntArray | None] = (None, None)
        metric = "rank_ic"
        y_valid, dates_valid = samples.y[valid], samples.t0[valid]

        def feval(predicted: NDArray[Any], _: lgb.Dataset) -> tuple[str, float, bool]:
            return metric, mean_date_rank_ic(predicted, y_valid, dates_valid), True

    else:
        levels = config.rank.relevance_levels
        label = relevance(samples.y, samples.t0, levels)
        if kind == "rank_short":
            label = levels - 1 - label
        groups = (group_sizes(samples.t0[train]), group_sizes(samples.t0[valid]))
        metric = f"ndcg@{config.rank.ndcg_at}"
    train_set = lgb.Dataset(
        samples.x[train],
        label=label[train],
        weight=samples.weight[train],
        group=groups[0],
        feature_name=names,
    )
    valid_set = lgb.Dataset(
        samples.x[valid],
        label=label[valid],
        weight=samples.weight[valid],
        group=groups[1],
        reference=train_set,
    )
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=config.gbdt.max_rounds,
        valid_sets=[valid_set],
        valid_names=["validation"],
        feval=feval,
        callbacks=[
            lgb.early_stopping(
                config.gbdt.early_stopping_rounds, first_metric_only=True, verbose=False
            )
        ],
    )
    rounds = booster.best_iteration or booster.current_iteration()
    return GBDTModel(
        kind,
        tuple(names),
        booster,
        int(rounds),
        metric,
        float(booster.best_score["validation"][metric]),
        len(train),
        len(valid),
    )


# ------------------------------------------------------------------------------- members


@dataclass(frozen=True)
class Members:
    """The tree members of one refit."""

    as_of: dt.date
    features: tuple[str, ...]
    regression: GBDTModel
    rank_long: GBDTModel
    rank_short: GBDTModel
    record: FitRecord

    def predict(self, x: FloatArray, dates: IntArray) -> dict[str, FloatArray]:
        """Raw member predictions for stacked rows in date order: the regression's
        output, and for the rank member long minus short, each rank-gaussed within its
        date first."""
        long, short = self.rank_long.predict(x), self.rank_short.predict(x)
        pair = np.empty(len(x))
        start = 0
        for size in group_sizes(dates):
            rows = slice(start, start + int(size))
            pair[rows] = rank_gauss(long[rows]) - rank_gauss(short[rows])
            start += int(size)
        return {REGRESSION: self.regression.predict(x), RANK: pair}

    def scores(self, scores: Mapping[str, FloatArray], scored: BoolArray) -> dict[str, FloatArray]:
        """Each member's prediction for every scored name of every date, rank-gaussed
        per date (stage D, step 1). A missing score is 0. NaN where not scored."""
        rows, names = np.nonzero(scored)
        out = {name: np.full(scored.shape, np.nan) for name in (REGRESSION, RANK)}
        if not len(rows):
            return out
        x = np.column_stack([np.nan_to_num(scores[f][rows, names]) for f in self.features])
        for member, raw in self.predict(x, rows.astype(np.int64)).items():
            panel = out[member]
            panel[rows, names] = raw
            for t in np.unique(rows):
                panel[t] = rank_gauss(panel[t])
        return out

    @property
    def digest(self) -> str:
        models = (self.regression, self.rank_long, self.rank_short)
        return sha256_hex("".join(model.digest for model in models).encode())


def fit_members(samples: Samples, config: MembersConfig, *, as_of: dt.date) -> Members:
    """C1 and C2 from the samples known on ``as_of``. Raises ``LeakageError`` for a
    sample whose label was complete later."""
    if samples.last_known > as_of:
        raise LeakageError(
            f"a training label was complete only on {samples.last_known}, after the refit "
            f"date {as_of}"
        )
    window = training_window(samples, config.window)
    models = {
        kind: fit_model(samples, window, config, kind)
        for kind in ("regression", "rank_long", "rank_short")
    }
    return Members(
        as_of,
        samples.factors,
        models["regression"],
        models["rank_long"],
        models["rank_short"],
        FitRecord(samples.first, samples.last_known, len(samples.y)),
    )
