"""Schema for ``config/adjustment.yaml`` (P1-10)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Annotated

from pydantic import Field

from bt.common.config import ConfigModel, PositiveInt, load_yaml_model
from bt.data.corpactions.subject import CaType


class ExchangeCheck(ConfigModel):
    types: Annotated[tuple[CaType, ...], Field(min_length=1)]
    relative_tolerance: Annotated[float, Field(gt=0, lt=0.05)]
    tick_inr: Annotated[float, Field(gt=0)]
    open_band: Annotated[float, Field(ge=0.2, lt=0.5)]
    open_margin: Annotated[float, Field(gt=0, lt=0.2)]
    unknown_dividend: Annotated[float, Field(gt=0, lt=0.5)]

    @property
    def tolerance(self) -> Decimal:
        return Decimal(str(self.relative_tolerance))

    @property
    def tick(self) -> Decimal:
        return Decimal(str(self.tick_inr))


class CumClose(ConfigModel):
    max_age_days: PositiveInt


_Return = Annotated[float, Field(ge=-1, le=0)]


class DelistingConfig(ConfigModel):
    replacement_return: _Return
    sensitivity_return: _Return
    extinguished_return: _Return
    merger_unvalued_return: _Return
    acquirer_price_max_days: PositiveInt
    presumed_after_days: PositiveInt

    def decimal(self, name: str) -> Decimal:
        return Decimal(str(getattr(self, name)))


class AdjustmentConfig(ConfigModel):
    exchange_check: ExchangeCheck
    cum_close: CumClose
    delisting: DelistingConfig
    price_series: dict[str, Annotated[tuple[str, ...], Field(min_length=1)]]
    exchange_priority: Annotated[tuple[str, ...], Field(min_length=1)]


def load_adjustment(config_dir: Path) -> AdjustmentConfig:
    return load_yaml_model(config_dir / "adjustment.yaml", AdjustmentConfig)
