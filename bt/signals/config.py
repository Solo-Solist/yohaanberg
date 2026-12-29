"""Schemas of ``config/members.yaml`` (the ML members of spec 04 s4.5 and the rule that
lets one into the blend, T14), ``config/ensemble.yaml`` (stage D, s4.6) and
``config/calibration.yaml`` (probabilities, expected returns and labels, s5)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model

SESSIONS_PER_YEAR = 252


class WindowConfig(ConfigModel):
    min_train_sessions: Annotated[int, Field(ge=7 * SESSIONS_PER_YEAR)]
    validation_sessions: Annotated[int, Field(ge=2 * SESSIONS_PER_YEAR)]


class GBDTConfig(ConfigModel):
    num_leaves: Annotated[int, Field(ge=2)]
    max_depth: PositiveInt
    learning_rate: Annotated[float, Field(gt=0, le=1)]
    max_rounds: Annotated[int, Field(gt=0, le=3000)]
    early_stopping_rounds: PositiveInt
    min_data_in_leaf: PositiveInt
    feature_fraction: Fraction
    bagging_fraction: Fraction
    bagging_freq: Annotated[int, Field(ge=0)]
    lambda_l2: Annotated[float, Field(ge=0)]
    monotone: dict[str, Literal[1, -1]]
    seed: int
    num_threads: PositiveInt


class RankConfig(ConfigModel):
    relevance_levels: Annotated[int, Field(ge=2, le=31)]
    truncation_level: PositiveInt
    ndcg_at: PositiveInt


class MLPConfig(ConfigModel):
    hidden: Annotated[tuple[PositiveInt, ...], Field(min_length=1, max_length=3)]
    dropout: Annotated[float, Field(ge=0, lt=1)]
    l1_first_layer: Annotated[float, Field(ge=0)]
    learning_rate: Annotated[float, Field(gt=0, le=1)]
    loss: Literal["ic", "mse"]
    max_epochs: PositiveInt
    patience_epochs: PositiveInt
    batch_norm_momentum: Annotated[float, Field(gt=0, le=1)]
    seeds: PositiveInt
    first_seed: Annotated[int, Field(ge=0)]


class PromotionConfig(ConfigModel):
    since: dt.date
    min_ir_gain: Annotated[float, Field(ge=0.10)]
    max_p_value: Annotated[float, Field(gt=0, le=0.10)]
    max_pbo: Annotated[float, Field(ge=0, le=0.20)]
    bootstrap_block_sessions: PositiveInt
    bootstrap_draws: Annotated[int, Field(ge=1000)]
    bootstrap_seed: int


class MembersConfig(ConfigModel):
    window: WindowConfig
    gbdt: GBDTConfig
    rank: RankConfig
    mlp: MLPConfig
    promotion: PromotionConfig


def load_members(config_dir: Path) -> MembersConfig:
    return load_yaml_model(config_dir / "members.yaml", MembersConfig)


# ------------------------------------------------------------------------------- stage D


class MemberFilterConfig(ConfigModel):
    trailing_months: PositiveInt
    min_share_of_median: Annotated[float, Field(ge=0, le=1)]
    min_months: PositiveInt

    @model_validator(mode="after")
    def _fits(self) -> Self:
        if self.min_months > self.trailing_months:
            raise ValueError("min_months is longer than the trailing window")
        return self


class NeutralisationConfig(ConfigModel):
    sector_strength: Annotated[float, Field(ge=0, le=1)]
    style_strength: Annotated[float, Field(ge=0, le=1)]
    styles: tuple[str, ...]
    pending_styles: tuple[str, ...]
    max_style_exposure: Annotated[float, Field(gt=0, le=1)]
    min_sector_names: Annotated[int, Field(ge=2)]

    @model_validator(mode="after")
    def _pending_are_styles(self) -> Self:
        unknown = sorted(set(self.pending_styles) - set(self.styles))
        if unknown:
            raise ValueError(f"pending styles {unknown} are not in styles")
        return self


class CrowdingConfig(ConfigModel):
    window_sessions: PositiveInt
    cap_percentile: Annotated[float, Field(gt=50, lt=100)]
    basket_size: PositiveInt


class EnsembleConfig(ConfigModel):
    families: dict[str, str]  # member -> family
    baseline: str
    member_filter: MemberFilterConfig
    neutralisation: NeutralisationConfig
    blend_shrinkage: Annotated[float, Field(ge=0, le=1)]
    crowding_guard: CrowdingConfig

    @model_validator(mode="after")
    def _baseline_is_a_member(self) -> Self:
        if self.baseline not in self.families:
            raise ValueError("the baseline is not a member")
        return self


def load_ensemble(config_dir: Path) -> EnsembleConfig:
    return load_yaml_model(config_dir / "ensemble.yaml", EnsembleConfig)


# ------------------------------------------------------------------ calibration and labels

BASE_RATE = 1.0 / 3.0


class ProbabilityConfig(ConfigModel):
    trailing_sessions: PositiveInt
    sample_step_sessions: PositiveInt
    isotonic_min_points: PositiveInt
    min_points: PositiveInt
    min_names: Annotated[int, Field(ge=3)]
    points_per_knot: PositiveInt
    kernel_width: Annotated[float, Field(gt=0)]
    min_mid: Annotated[float, Field(ge=0, lt=BASE_RATE)]


class ExpectedReturnConfig(ConfigModel):
    volatility_window: Annotated[int, Field(ge=2)]
    volatility_min_sessions: Annotated[int, Field(ge=2)]
    max_abs_score: Annotated[float, Field(gt=0, le=3)]
    min_ic_months: Annotated[int, Field(ge=2)]
    buckets: Annotated[int, Field(ge=2)]
    max_gap: Annotated[float, Field(gt=0)]
    alert_months: PositiveInt


class ThresholdPair(ConfigModel):
    """The tercile the label bets on must be likelier than the base rate, the opposite
    one less likely."""

    strong: Annotated[float, Field(gt=BASE_RATE, lt=1)]
    weak: Annotated[float, Field(gt=0, lt=BASE_RATE)]


class LabelConfig(ConfigModel):
    buy: ThresholdPair
    avoid: ThresholdPair
    cost_multiple: Annotated[float, Field(ge=1)]
    target_share: Annotated[float, Field(gt=0, lt=0.5)]
    tune_from: dt.date
    tune_to: Annotated[dt.date, Field(le=dt.date(2018, 12, 31))]
    confidence_medium: Annotated[float, Field(gt=0)]
    confidence_high: Annotated[float, Field(gt=0)]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.tune_from >= self.tune_to:
            raise ValueError("the tuning window is empty")
        if self.confidence_medium >= self.confidence_high:
            raise ValueError("confidence_medium must be below confidence_high")
        return self


class AcceptanceConfig(ConfigModel):
    """T16. It can be made stricter, not looser."""

    max_ece: Annotated[float, Field(gt=0, le=0.03)]
    min_brier_skill: Annotated[float, Field(ge=0)]
    min_buy_hit_rate: Annotated[float, Field(ge=0.38)]
    hit_rate_since: Annotated[dt.date, Field(le=dt.date(2018, 1, 1))]


class CalibrationConfig(ConfigModel):
    probabilities: ProbabilityConfig
    expected_return: ExpectedReturnConfig
    labels: LabelConfig
    acceptance: AcceptanceConfig


def load_calibration(config_dir: Path) -> CalibrationConfig:
    return load_yaml_model(config_dir / "calibration.yaml", CalibrationConfig)
