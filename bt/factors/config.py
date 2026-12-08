"""Schemas of ``config/factors.yaml``: preprocessing (spec 04 s2.4) and the settings
of the price and volume factors (spec 04 s3.1)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, model_validator

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model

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


# ---------------------------------------------------------------------------------- file


class FactorsConfig(ConfigModel):
    preprocess: PreprocessConfig
    price_volume: PriceVolumeConfig


def load_factors(config_dir: Path) -> FactorsConfig:
    return load_yaml_model(config_dir / "factors.yaml", FactorsConfig)
