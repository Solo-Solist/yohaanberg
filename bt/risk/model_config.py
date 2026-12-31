"""Schema of ``config/risk_model.yaml`` (spec 07 s5)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model

Positive = Annotated[float, Field(gt=0)]


class UniverseRules(ConfigModel):
    min_history_sessions: PositiveInt
    min_price: Positive
    adv_sessions: PositiveInt
    min_adv_inr: Positive
    estimation_names: PositiveInt
    traded_sessions: PositiveInt
    min_traded_share: Fraction
    min_industry_names: PositiveInt
    min_industry_effective: Positive


class StyleConfig(ConfigModel):
    name: str
    descriptors: dict[str, Positive]
    orthogonal_to: tuple[str, ...] = ()
    pending: bool = False
    candidate: bool = False

    @model_validator(mode="after")
    def _weights(self) -> Self:
        if not math.isclose(sum(self.descriptors.values()), 1.0):
            raise ValueError(f"{self.name}: descriptor weights must sum to 1")
        return self


class ExposureConfig(ConfigModel):
    min_window_share: Fraction
    winsor_sd: Positive
    error_sd: Positive
    return_winsor_robust_sd: Positive


class CovarianceConfig(ConfigModel):
    volatility_half_life: PositiveInt
    correlation_half_life: PositiveInt
    volatility_lags: Annotated[int, Field(ge=0)]
    correlation_lags: Annotated[int, Field(ge=0)]
    vra_half_life: PositiveInt


class EigenConfig(ConfigModel):
    simulations: PositiveInt
    scale: Annotated[float, Field(ge=0, le=2)]
    refresh_sessions: PositiveInt
    seed: int


class SpecificConfig(ConfigModel):
    lags: Annotated[int, Field(ge=0)]
    autocorrelation_half_life: PositiveInt
    good_history_sessions: PositiveInt
    blend_from_sessions: PositiveInt
    blend_over_sessions: PositiveInt
    shrinkage_q: Annotated[float, Field(ge=0)]
    size_groups: PositiveInt
    event_multiple: Annotated[float, Field(ge=1)]


class HistoryConfig(ConfigModel):
    window_sessions: PositiveInt
    min_sessions: Annotated[int, Field(ge=20)]
    vra_min_sessions: PositiveInt


class ChallengerConfig(ConfigModel):
    """The alarm levels can be made more sensitive than the spec, not less."""

    window_sessions: PositiveInt
    half_life: PositiveInt
    factors: PositiveInt
    min_observations: PositiveInt
    alarm_ratio: Annotated[float, Field(gt=1, le=1.25)]
    alarm_sessions: Annotated[int, Field(ge=1, le=3)]
    alarm_risk_share: Annotated[float, Field(gt=0, le=0.20)]
    alarm_correlation: Annotated[float, Field(ge=0.50, le=1)]


class RiskValidationConfig(ConfigModel):
    bias_window: PositiveInt
    bias_band: tuple[float, float]
    comparison_sessions: PositiveInt
    min_stability: Fraction
    max_vif: Positive
    candidate_sessions: PositiveInt
    candidate_min_abs_t: Positive


class RiskModelConfig(ConfigModel):
    universe: UniverseRules
    styles: Annotated[tuple[StyleConfig, ...], Field(min_length=1)]
    exposures: ExposureConfig
    covariance: dict[Literal["short", "long"], CovarianceConfig]
    eigenfactor: EigenConfig
    specific: SpecificConfig
    history: HistoryConfig
    challenger: ChallengerConfig
    validation: RiskValidationConfig

    @property
    def active_styles(self) -> tuple[StyleConfig, ...]:
        return tuple(s for s in self.styles if not s.pending)

    @model_validator(mode="after")
    def _order(self) -> Self:
        seen: set[str] = set()
        for style in self.active_styles:
            if style.name in seen:
                raise ValueError(f"style {style.name} is listed twice")
            late = sorted(set(style.orthogonal_to) - seen)
            if late:
                raise ValueError(f"{style.name} is orthogonal to {late}, not listed before it")
            seen.add(style.name)
        if "SIZE" not in seen:
            raise ValueError("the model needs the SIZE factor: missing values are imputed with it")
        return self


def load_risk_model(config_dir: Path) -> RiskModelConfig:
    return load_yaml_model(config_dir / "risk_model.yaml", RiskModelConfig)
