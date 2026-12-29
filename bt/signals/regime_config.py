"""Schema of ``config/regime.yaml`` (spec 04 s7)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated

from pydantic import Field

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model


class FeatureConfig(ConfigModel):
    return_weeks: PositiveInt
    volatility_weeks: PositiveInt
    change_weeks: PositiveInt
    flow_weeks: PositiveInt
    moving_average_sessions: Annotated[int, Field(ge=2)]


class HMMConfig(ConfigModel):
    states: Annotated[int, Field(ge=2, le=3)]
    restarts: PositiveInt
    first_date: dt.date
    min_weeks: Annotated[int, Field(ge=52)]
    max_iterations: PositiveInt
    tolerance: Annotated[float, Field(gt=0)]
    variance_floor: Annotated[float, Field(gt=0)]
    seed: int
    min_agreement: Fraction
    min_state_share: Annotated[float, Field(ge=0, lt=0.34)]


class RulesConfig(ConfigModel):
    lookback_weeks: PositiveInt
    min_weeks: Annotated[int, Field(ge=2)]
    stress_vix_percentile: Annotated[float, Field(gt=50, lt=100)]
    rebound_weeks: PositiveInt
    rebound_return: Annotated[float, Field(gt=0)]
    risk_on_breadth: Fraction


class MacroPressureConfig(ConfigModel):
    lookback_weeks: PositiveInt
    min_weeks: Annotated[int, Field(ge=2)]


class MomentumGuardConfig(ConfigModel):
    volatility_sessions: Annotated[int, Field(ge=2)]
    rebound_multiplier: Fraction
    min_history_sessions: PositiveInt


class RegimeUseConfig(ConfigModel):
    stress_probability: Fraction
    min_state_weeks: Annotated[int, Field(ge=104)]
    evaluate_from: dt.date
    min_t: Annotated[float, Field(ge=2.0)]


class RegimeConfig(ConfigModel):
    features: FeatureConfig
    hmm: HMMConfig
    rules: RulesConfig
    macro_pressure: MacroPressureConfig
    momentum_guard: MomentumGuardConfig
    use: RegimeUseConfig


def load_regime(config_dir: Path) -> RegimeConfig:
    return load_yaml_model(config_dir / "regime.yaml", RegimeConfig)
