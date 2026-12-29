"""Schema of ``config/optimiser.yaml`` (spec 07 s3)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model

Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]
AtLeastOne = Annotated[float, Field(ge=1)]


class AimConfig(ConfigModel):
    trading_rate: NonNegative


class HoldingConfig(ConfigModel):
    rolls_per_year: PositiveInt
    half_calendar_spread: NonNegative
    basis_cost: NonNegative


class RelaxationConfig(ConfigModel):
    turnover: AtLeastOne
    style: AtLeastOne
    sector_net: AtLeastOne


class RoundingConfig(ConfigModel):
    min_trade_inr: NonNegative
    min_trade_nav: NonNegative
    passes: PositiveInt
    resolves: PositiveInt


class OptimiserConfig(ConfigModel):
    gamma_risk: Positive
    gamma_trade: NonNegative
    gamma_hold: NonNegative
    style_overrides: dict[str, Positive]
    risk_cap_multiple: AtLeastOne
    participation_max: Annotated[float, Field(gt=0, le=0.10)]
    forced_share: Fraction
    turnover_max: Positive
    cash_buffer: Fraction
    cash_buffer_long_only: Fraction
    shorts_only_via_futures: bool
    aim: AimConfig
    holding: HoldingConfig
    relaxation: RelaxationConfig
    reduce_only_risk_multiple: AtLeastOne
    rounding: RoundingConfig
    solvers: Annotated[tuple[Literal["CLARABEL", "SCS"], ...], Field(min_length=1)]


def load_optimiser(config_dir: Path) -> OptimiserConfig:
    return load_yaml_model(config_dir / "optimiser.yaml", OptimiserConfig)
