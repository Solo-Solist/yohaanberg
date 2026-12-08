"""Stage C, members C1 and C2: gradient-boosted trees (spec 04 s4.5; ticket P3-03).

C1 is a LightGBM regression on the rank-gauss label, stopped early on the mean daily
rank IC of the validation window. C2 is a pair of LambdaRank models, one that ranks the
top quintile of each date high (long) and one that ranks the bottom quintile high
(short); the member's score is long minus short.

A refit, on a date ``as_of``, sees the samples whose label was complete by then
(``fit_members`` refuses others). The window is the spec's: validation is the last 24
months of those samples; training is everything whose label was complete before the
first validation date (the purge, pitfall P21), and it must span 7 years.

A member is off until ``promotion`` says otherwise (spec 04 T14): it has to beat the
linear baseline net of costs out of sample by an IR of 0.1 with a paired-bootstrap
p-value under 0.1, and the hyperparameter grid has to have a PBO under 0.2. Those
net-of-cost returns come from the optimiser, which does not exist yet (P3-10).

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
from bt.eval.validation import cv
from bt.factors.preprocess import FitRecord, LeakageError, rank_gauss
from bt.signals.config import SESSIONS_PER_YEAR, MembersConfig, PromotionConfig, WindowConfig
from bt.signals.linear import Samples, mean_date_rank_ic

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

Kind = Literal["regression", "rank_long", "rank_short"]
REGRESSION, RANK = "gbdt_regression", "gbdt_rank"


# -------------------------------------------------------------------------------- window


@dataclass(frozen=True)
class Window:
    train: IntArray  # sample positions
    validation: IntArray
    first_validation: int  # session row the validation window starts at


def training_window(samples: Samples, config: WindowConfig) -> Window:
    """Validation: the samples of the last ``validation_sessions`` sessions. Training:
    the samples whose label was complete before the first validation session."""
    if (np.diff(samples.t0) < 0).any():
        raise ValueError("samples must be in date order")
    first = int(samples.t0.max()) - config.validation_sessions + 1
    validation = np.flatnonzero(samples.t0 >= first).astype(np.int64)
    train = np.flatnonzero(samples.t1 < first).astype(np.int64)
    span = int(samples.t0[train].max() - samples.t0[train].min()) + 1 if len(train) else 0
    if span < config.min_train_sessions:
        raise ValueError(
            f"the training window spans {span} sessions; {config.min_train_sessions} are needed"
        )
    spans = ((int(samples.t0[validation].min()), int(samples.t1[validation].max())),)
    cv.check_no_leak(cv.Split(train, validation, (0,), spans), samples.t0, samples.t1)
    return Window(train, validation, first)


def group_sizes(dates: IntArray) -> IntArray:
    """Number of samples of each date, for samples in date order."""
    _, counts = np.unique(dates, return_counts=True)
    return counts.astype(np.int64)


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


# ------------------------------------------------------------------- promotion (T14)


@dataclass(frozen=True)
class Promotion:
    enabled: bool
    sessions: int
    member_ir: float
    baseline_ir: float
    gain: float
    p_value: float
    pbo: float
    reasons: tuple[str, ...]  # why not, when not enabled


def information_ratio(active: FloatArray) -> float:
    """Annualised mean over standard deviation of daily active returns."""
    spread = float(active.std(ddof=1))
    if spread == 0:
        raise ValueError("active returns have no variation")
    return float(active.mean() / spread * np.sqrt(SESSIONS_PER_YEAR))


def _bootstrap_p(member: FloatArray, baseline: FloatArray, config: PromotionConfig) -> float:
    """Paired circular block bootstrap: the share of resampled histories in which the
    member's IR is not above the baseline's. Both series are resampled with the same
    days, so what they have in common cancels."""
    n = len(member)
    block = min(config.bootstrap_block_sessions, n)
    blocks = -(-n // block)
    rng = np.random.default_rng(config.bootstrap_seed)
    offsets = np.arange(block)
    not_better = 0
    for _ in range(config.bootstrap_draws):
        starts = rng.integers(0, n, blocks)
        days = ((starts[:, None] + offsets) % n).ravel()[:n]
        a, b = member[days], baseline[days]
        sa, sb = a.std(ddof=1), b.std(ddof=1)
        if sa == 0 or sb == 0 or a.mean() / sa <= b.mean() / sb:
            not_better += 1
    return (not_better + 1) / (config.bootstrap_draws + 1)


def promotion(
    member_active: FloatArray,
    baseline_active: FloatArray,
    sessions: Sequence[dt.date],
    pbo: float,
    config: PromotionConfig,
) -> Promotion:
    """Spec 04 T14. The two series are daily active returns net of costs of the member's
    book and of the linear baseline's, out of sample, on the same sessions; ``pbo`` is
    the CSCV probability of backtest overfitting over the member's hyperparameter grid.
    Only sessions from ``config.since`` count."""
    member = np.asarray(member_active, dtype=np.float64)
    baseline = np.asarray(baseline_active, dtype=np.float64)
    if not len(member) == len(baseline) == len(sessions):
        raise ValueError("the two return series and the sessions must be equally long")
    if not (np.isfinite(member).all() and np.isfinite(baseline).all()):
        raise ValueError("returns must be finite")
    if not 0 <= pbo <= 1:
        raise ValueError("PBO is a probability")
    keep = np.array([day >= config.since for day in sessions])
    member, baseline = member[keep], baseline[keep]
    if len(member) < SESSIONS_PER_YEAR:
        raise ValueError(f"fewer than {SESSIONS_PER_YEAR} sessions since {config.since}")
    member_ir, baseline_ir = information_ratio(member), information_ratio(baseline)
    gain = member_ir - baseline_ir
    p_value = _bootstrap_p(member, baseline, config)
    reasons = []
    if gain < config.min_ir_gain:
        reasons.append(f"IR gain {gain:.2f} is below {config.min_ir_gain:.2f}")
    if p_value >= config.max_p_value:
        reasons.append(f"paired-bootstrap p {p_value:.3f} is not below {config.max_p_value:.2f}")
    if pbo >= config.max_pbo:
        reasons.append(f"PBO {pbo:.2f} is not below {config.max_pbo:.2f}")
    return Promotion(
        not reasons, len(member), member_ir, baseline_ir, gain, p_value, pbo, tuple(reasons)
    )
