"""BUY, HOLD and AVOID from calibrated probabilities (spec 04 s5.3; ticket P3-06).

``tune_thresholds`` runs once on 2010 to 2018, ``freeze_thresholds`` writes the result to
a file it will not overwrite, ``assign_labels`` applies it. ``acceptance`` is T16.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from bt.common.config import ConfigModel, load_yaml_model
from bt.eval.metrics import Calibration, brier_skill_score, calibration
from bt.factors.preprocess import LeakageError
from bt.signals.calibration import BOTTOM, NO_CLASS, PRIMARY_HORIZON, TOP, Calibrated, ClassArray
from bt.signals.config import BASE_RATE, AcceptanceConfig, LabelConfig, ThresholdPair

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

BUY, HOLD, AVOID, NO_LABEL = "BUY", "HOLD", "AVOID", ""


class Thresholds(ConfigModel):
    buy: ThresholdPair
    avoid: ThresholdPair
    tuned_from: dt.date
    tuned_to: dt.date
    buy_share: float  # what the thresholds gave on the tuning window
    avoid_share: float


def _pays(calibrated: Calibrated, round_trip_cost: FloatArray, multiple: float) -> BoolArray:
    """A missing cost or expected return does not pay."""
    out: BoolArray = calibrated.expected[PRIMARY_HORIZON] > multiple * round_trip_cost
    return out


def _solve(
    strong: FloatArray, weak: FloatArray, allowed: BoolArray, start: ThresholdPair, share: float
) -> tuple[ThresholdPair, float]:
    """Both thresholds move together between the base rate and beyond the spec's values,
    in the spec's proportion, so that one number is fitted to one share."""
    up, down = start.strong - BASE_RATE, BASE_RATE - start.weak
    room = np.minimum((strong - BASE_RATE) / up, (BASE_RATE - weak) / down)
    room = np.where(allowed, room, -np.inf)
    levels, counts = np.unique(room[room > 0], return_counts=True)
    if not len(levels):
        raise ValueError("no name is on the right side of the base rate: nothing to tune")
    shares = np.cumsum(counts[::-1])[::-1] / len(room)
    best = int(np.argmin(np.abs(shares - share)))
    level = float(levels[best]) * (1 - 1e-9)  # the name on the threshold stays in
    pair = ThresholdPair(strong=BASE_RATE + level * up, weak=BASE_RATE - level * down)
    return pair, float(shares[best])


def tune_thresholds(
    calibrated: Calibrated,
    round_trip_cost: FloatArray,
    filtered: BoolArray,
    sessions: Sequence[dt.date],
    config: LabelConfig,
) -> Thresholds:
    """Thresholds that give BUY and AVOID the target share of the names with a
    probability. Any session outside the tuning window is refused. The shares reached
    are in the result: costs and hard filters can put the BUY target out of reach."""
    outside = [d for d in sessions if not config.tune_from <= d <= config.tune_to]
    if outside:
        raise LeakageError(
            f"thresholds are tuned on {config.tune_from}..{config.tune_to} only; "
            f"{len(outside)} sessions are outside, the last {outside[-1]}"
        )
    have = np.isfinite(calibrated.top)
    if not have.any():
        raise ValueError("no probabilities in the tuning window")
    top, bottom, free = calibrated.top[have], calibrated.bottom[have], ~filtered[have]
    pays = _pays(calibrated, round_trip_cost, config.cost_multiple)[have]
    buy, buy_share = _solve(top, bottom, free & pays, config.buy, config.target_share)
    # A filtered name is AVOID whatever its probabilities, so it uses up the target.
    rest = config.target_share - float((~free).mean())
    avoid, avoid_share = _solve(bottom, top, free, config.avoid, max(rest, 0.0))
    return Thresholds(
        buy=buy,
        avoid=avoid,
        tuned_from=sessions[0],
        tuned_to=sessions[-1],
        buy_share=buy_share,
        avoid_share=avoid_share + float((~free).mean()),
    )


def freeze_thresholds(path: Path, thresholds: Thresholds) -> None:
    """Write them once. An existing file is an error: tuned thresholds are not retuned."""
    with path.open("x", encoding="utf-8") as file:
        yaml.safe_dump(thresholds.model_dump(), file, sort_keys=False)


def load_thresholds(path: Path) -> Thresholds:
    return load_yaml_model(path, Thresholds)


def combine_filters(filters: Mapping[str, BoolArray]) -> BoolArray:
    """Hard filters by name (pledge, surveillance stage, circuit hits, auditor)."""
    if not filters:
        raise ValueError("name at least one hard filter")
    out: BoolArray = np.logical_or.reduce(list(filters.values()))
    return out


@dataclass(frozen=True)
class Labels:
    label: NDArray[np.str_]  # "" where the name has no probability and no filter applies
    confidence: FloatArray  # max(P(top), P(bottom)) - 1/3
    level: NDArray[np.str_]  # Low, Med or High

    def share(self, label: str) -> float:
        """Share of the labelled names."""
        return float((self.label == label).sum() / (self.label != NO_LABEL).sum())


def assign_labels(
    calibrated: Calibrated,
    round_trip_cost: FloatArray,
    filtered: BoolArray,
    thresholds: Thresholds,
    config: LabelConfig,
) -> Labels:
    """``round_trip_cost`` is a fraction of the position, per date and name; ``filtered``
    marks names under a hard filter."""
    top, bottom = calibrated.top, calibrated.bottom
    if round_trip_cost.shape != top.shape or filtered.shape != top.shape:
        raise ValueError("costs and filters need the shape of the probabilities")
    buy = (
        (top >= thresholds.buy.strong)
        & (bottom <= thresholds.buy.weak)
        & _pays(calibrated, round_trip_cost, config.cost_multiple)
    )
    avoid = (bottom >= thresholds.avoid.strong) & (top <= thresholds.avoid.weak)
    label = np.full(top.shape, NO_LABEL, dtype="<U5")
    label[np.isfinite(top)] = HOLD
    label[buy] = BUY
    label[avoid | filtered] = AVOID
    confidence = np.maximum(top, bottom) - BASE_RATE
    level = np.select(
        [
            confidence > config.confidence_high,
            confidence >= config.confidence_medium,
            np.isfinite(confidence),
        ],
        ["High", "Med", "Low"],
        default="",
    )
    return Labels(label, confidence, level)


@dataclass(frozen=True)
class Acceptance:
    """T16. ``reliability`` holds the bins of the reliability diagram."""

    reliability: dict[str, Calibration]  # "top", "bottom"
    brier_skill: dict[str, float]
    log_loss: float  # three classes; ln 3 = 1.0986 for the base rates
    buy_hit_rate: float  # P(top | BUY); NaN without a BUY that has an outcome
    buys: int
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


def acceptance(
    calibrated: Calibrated,
    labels: Labels,
    classes: ClassArray,
    sessions: Sequence[dt.date],
    config: AcceptanceConfig,
) -> Acceptance:
    """``classes`` is ``tercile_classes`` of the realised 21-session residual return."""
    have = np.isfinite(calibrated.top) & (classes != NO_CLASS)
    outcome = classes[have]
    reliability, skill, failures = {}, {}, []
    for name, panel, wanted in (
        ("top", calibrated.top, TOP),
        ("bottom", calibrated.bottom, BOTTOM),
    ):
        hit = (outcome == wanted).astype(np.float64)
        reliability[name] = calibration(panel[have], hit)
        skill[name] = brier_skill_score(panel[have], hit)
        if reliability[name].ece > config.max_ece:
            failures.append(f"ECE of P({name}) is {reliability[name].ece:.4f}")
        if skill[name] <= config.min_brier_skill:
            failures.append(f"Brier skill of P({name}) is {skill[name]:.5f}")
    given = np.where(
        outcome == TOP,
        calibrated.top[have],
        np.where(outcome == BOTTOM, calibrated.bottom[have], calibrated.mid[have]),
    )
    since = np.array([day >= config.hit_rate_since for day in sessions])[:, None]
    bought = (labels.label == BUY) & (classes != NO_CLASS) & since
    buys = int(bought.sum())
    rate = float((classes[bought] == TOP).mean()) if buys else float("nan")
    if not rate > config.min_buy_hit_rate:
        failures.append(f"hit rate of BUY is {rate:.3f} over {buys} labels")
    return Acceptance(
        reliability,
        skill,
        float(-np.log(np.maximum(given, 1e-12)).mean()),
        rate,
        buys,
        tuple(failures),
    )
