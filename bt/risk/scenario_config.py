"""Schema of ``config/scenarios.yaml`` (spec 07 s6.2 to s6.4)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, model_validator

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model

Positive = Annotated[float, Field(gt=0)]
Fall = Annotated[float, Field(ge=-1, lt=0)]


class Window(ConfigModel):
    start: dt.date
    end: dt.date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError("start must not be after end")
        return self


class VarConfig(ConfigModel):
    decay: Annotated[float, Field(gt=0, lt=1)]
    min_observations: Annotated[int, Field(ge=2)]
    window_sessions: PositiveInt
    stressed_windows: tuple[Window, ...]
    min_sessions: PositiveInt
    long_horizon_sessions: PositiveInt
    backtest_sessions: PositiveInt
    amber_above: PositiveInt
    red_above: PositiveInt

    @model_validator(mode="after")
    def _escalating(self) -> Self:
        if self.amber_above >= self.red_above:
            raise ValueError("amber_above must be below red_above")
        return self


class ExitConfig(ConfigModel):
    adv_multiple: Fraction
    spread_multiple: Annotated[float, Field(ge=1)]
    locked_sessions: PositiveInt
    at_band_share: Fraction


class UnlistedConfig(ConfigModel):
    percentile: Annotated[float, Field(gt=0.5, lt=1)]
    min_window_share: Fraction
    size_groups: PositiveInt
    min_names: PositiveInt


class EpisodeConfig(Window):
    id: str
    name: str


class HistoricalConfig(ConfigModel):
    unlisted: UnlistedConfig
    episodes: tuple[EpisodeConfig, ...]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({e.id for e in self.episodes}) != len(self.episodes):
            raise ValueError("episode ids must be unique")
        return self


class GapDownConfig(ConfigModel):
    index_move: Fall
    specific_sd: Positive
    locked_sessions: PositiveInt


class SqueezeConfig(ConfigModel):
    shorts: PositiveInt
    move: Positive


class MarginShockConfig(ConfigModel):
    extra_margin: Fraction
    positions: PositiveInt
    margin_multiple: Annotated[float, Field(ge=1)]
    max_utilisation: Fraction


class DroughtConfig(ConfigModel):
    sessions: PositiveInt


class MacroShockConfig(ConfigModel):
    moves: dict[str, float]
    factor_sd: dict[str, float]


class BlowUpConfig(ConfigModel):
    long_move: Fall
    short_move: Positive


class AuctionConfig(ConfigModel):
    band: Fraction


class ContagionConfig(ConfigModel):
    group_move: Fall
    affiliate_move: Fall


class HypotheticalConfig(ConfigModel):
    gap_down: GapDownConfig
    squeeze: SqueezeConfig
    factor_crash: dict[str, float]
    margin_shock: MarginShockConfig
    drought: DroughtConfig
    macro: MacroShockConfig
    blow_up: BlowUpConfig
    auction: AuctionConfig
    contagion: ContagionConfig


class FitConfig(ConfigModel):
    solves: PositiveInt
    safety: Fraction
    smallest_step: Fraction


class ScenarioConfig(ConfigModel):
    var: VarConfig
    exit: ExitConfig
    historical: HistoricalConfig
    hypothetical: HypotheticalConfig
    fit: FitConfig


def load_scenarios(config_dir: Path) -> ScenarioConfig:
    return load_yaml_model(config_dir / "scenarios.yaml", ScenarioConfig)
