"""Schemas of ``config/factors.yaml``: preprocessing (spec 04 s2.4), the settings of
the price and volume factors (spec 04 s3.1), the targets (s4.2), single-factor
validation (s4.3) and the linear baseline (s4.4)."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model

# Factor families of spec 04 s4.4: each has a prior IC and shares a weight cap.
Family = Literal["momentum", "quality", "low_risk", "value", "sue", "insider", "others"]

# -------------------------------------------------------------------------- preprocessing


class PreprocessConfig(ConfigModel):
    min_coverage: Fraction
    robust_z: Annotated[float, Field(gt=0)]
    fallback_percentiles: tuple[float, float]
    min_sector_names: PositiveInt
    max_missing_share: Annotated[float, Field(ge=0, lt=1)]
    min_group_names: Annotated[int, Field(ge=3)]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        low, high = self.fallback_percentiles
        if not 0 <= low < high <= 100:
            raise ValueError("fallback_percentiles must be two rising values within 0..100")
        return self


# --------------------------------------------------------------- price and volume factors


class MomentumScoreConfig(ConfigModel):
    """F03. The shape is from a secondary source; the price dates and the cap are not
    confirmed against the index methodology document."""

    windows_sessions: tuple[PositiveInt, PositiveInt]
    weights: tuple[float, float]
    volatility_window_sessions: PositiveInt
    z_cap: Annotated[float, Field(gt=0)]

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> Self:
        if not math.isclose(sum(self.weights), 1.0) or min(self.weights) < 0:
            raise ValueError("weights must be two non-negative numbers that sum to 1")
        return self


class BetaConfig(ConfigModel):
    """F11, Frazzini and Pedersen (2014), equations 14 and 15."""

    correlation_window_sessions: PositiveInt
    correlation_min_obs: PositiveInt
    volatility_window_sessions: PositiveInt
    volatility_min_obs: PositiveInt
    overlap_sessions: PositiveInt
    shrink_weight: Fraction
    prior: float

    @model_validator(mode="after")
    def _fits(self) -> Self:
        if self.correlation_min_obs > self.correlation_window_sessions:
            raise ValueError("correlation_min_obs is larger than the correlation window")
        if self.volatility_min_obs > self.volatility_window_sessions:
            raise ValueError("volatility_min_obs is larger than the volatility window")
        return self


class SeasonalityConfig(ConfigModel):
    years: PositiveInt
    min_years: PositiveInt

    @model_validator(mode="after")
    def _fits(self) -> Self:
        if self.min_years > self.years:
            raise ValueError("min_years is larger than years")
        return self


class PriceVolumeConfig(ConfigModel):
    min_obs_share: Fraction
    max_stale_sessions: Annotated[int, Field(ge=0)]
    momentum_score: MomentumScoreConfig
    beta: BetaConfig
    seasonality: SeasonalityConfig

    def min_obs(self, window: int) -> int:
        return max(2, math.ceil(self.min_obs_share * window))


# --------------------------------------------------------------- single-factor validation


class SubPeriod(ConfigModel):
    name: str
    start: dt.date
    end: dt.date | None  # None: up to the last session

    @property
    def last(self) -> dt.date:
        return dt.date.max if self.end is None else self.end

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end is not None and self.end < self.start:
            raise ValueError(f"sub-period {self.name} ends before it starts")
        return self


class LiveRule(ConfigModel):
    """Spec 04 s4.3. The bounds are the spec's numbers: the config can ask for more,
    never for less."""

    min_t: Annotated[float, Field(ge=3.0)]
    recent_from: dt.date
    min_recent_t: Annotated[float, Field(ge=1.5)]
    min_monotonicity: Annotated[float, Field(ge=0.7, le=1.0)]


class StageAConfig(ConfigModel):
    min_names: Annotated[int, Field(ge=10)]
    deciles: Annotated[int, Field(ge=2)]
    cap_weight_percentile: Annotated[float, Field(gt=0, le=100)]
    decay_lags_sessions: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    sub_periods: Annotated[tuple[SubPeriod, ...], Field(min_length=1)]
    live: LiveRule

    @model_validator(mode="after")
    def _enough_names(self) -> Self:
        if self.min_names < self.deciles:
            raise ValueError("min_names is smaller than the number of deciles")
        return self


# -------------------------------------------------------------------------------- targets


class TargetsConfig(ConfigModel):
    """Labels of spec 04 s4.2."""

    horizons_sessions: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    skip_sessions: Annotated[int, Field(ge=1)]  # D2: every target skips a day; never 0
    missing_beta: Annotated[float, Field(gt=0)]
    min_sector_names: Annotated[int, Field(ge=2)]
    subsample_phases: PositiveInt

    @model_validator(mode="after")
    def _rising(self) -> Self:
        if list(self.horizons_sessions) != sorted(set(self.horizons_sessions)):
            raise ValueError("horizons_sessions must be rising and without repeats")
        return self


# ------------------------------------------------------------------------ linear baseline


class PlanningNumbers(ConfigModel):
    """Inputs of the fundamental law that are not measured yet (spec 04 s4.1)."""

    transfer_coefficient: Fraction
    effective_bets: Annotated[float, Field(gt=0)]
    rebalances_per_year: PositiveInt


class LinearConfig(ConfigModel):
    """Stage B of spec 04 s4.4. The two caps can be lowered, not raised."""

    horizon_sessions: PositiveInt
    prior_ic: dict[Family, Annotated[float, Field(gt=0, lt=1)]]
    ic_half_life_months: PositiveInt
    tau_floor: Annotated[float, Field(gt=0)]
    min_months: Annotated[int, Field(ge=12)]
    max_family_share: Annotated[float, Field(gt=0, le=0.35)]
    max_factor_share: Annotated[float, Field(gt=0, le=0.15)]
    strong_sign_families: tuple[Family, ...]
    strong_sign_factors: tuple[str, ...]
    ridge_alphas: Annotated[tuple[Annotated[float, Field(gt=0)], ...], Field(min_length=1)]
    ridge_folds: Annotated[int, Field(ge=2)]
    ic_weight_share: Annotated[float, Field(ge=0, le=1)]
    smoothing_keep: Annotated[float, Field(ge=0, lt=1)]
    planning: PlanningNumbers

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if "others" not in self.prior_ic:
            raise ValueError("prior_ic needs the family 'others'")
        if list(self.ridge_alphas) != sorted(set(self.ridge_alphas)):
            raise ValueError("ridge_alphas must be rising and without repeats")
        if self.max_factor_share > self.max_family_share:
            raise ValueError("the factor cap is above the family cap")
        return self


# ---------------------------------------------------------------------------------- file


class FactorsConfig(ConfigModel):
    preprocess: PreprocessConfig
    price_volume: PriceVolumeConfig
    targets: TargetsConfig
    stage_a: StageAConfig
    linear: LinearConfig


def load_factors(config_dir: Path) -> FactorsConfig:
    return load_yaml_model(config_dir / "factors.yaml", FactorsConfig)
