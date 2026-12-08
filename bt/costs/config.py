"""Schema of ``config/costs/costs.yaml`` (ticket P2-02)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from bt.common.config import ConfigModel, PositiveInt, load_yaml_model
from bt.common.rules.models import AmountText, PositiveText, RateText, Segment, Status

ExecStyle = Literal["VWAP_NEXT", "OPEN_NEXT", "CLOSE_NEXT", "LIMIT", "CLOSE_SAME_DIAGNOSTIC"]
EXEC_STYLES: tuple[ExecStyle, ...] = (
    "VWAP_NEXT",
    "OPEN_NEXT",
    "CLOSE_NEXT",
    "LIMIT",
    "CLOSE_SAME_DIAGNOSTIC",
)
OTHER_BUCKET = "OTHER"
COST_EXPONENTS = (1.5, 1.6)  # 1 + participation exponent (spec 07 s2.2)


class BrokerageRow(ConfigModel):
    rate: RateText | None = None
    cap_per_order_inr: PositiveText | None = None
    flat_per_order_inr: PositiveText | None = None
    status: Status
    note: str | None = None

    @model_validator(mode="after")
    def _one_form(self) -> Self:
        if (self.rate is None) == (self.flat_per_order_inr is None):
            raise ValueError("give either rate or flat_per_order_inr")
        if self.flat_per_order_inr is not None and self.cap_per_order_inr is not None:
            raise ValueError("a flat fee has no cap")
        return self

    def amount(self, value: Decimal, orders: int) -> Decimal:
        """Brokerage on ``value`` traded in ``orders`` executed orders of equal size."""
        if self.flat_per_order_inr is not None:
            return self.flat_per_order_inr * orders
        assert self.rate is not None
        amount = self.rate * value
        if self.cap_per_order_inr is not None:
            amount = min(amount, self.cap_per_order_inr * orders)
        return amount


class Brokerage(ConfigModel):
    source: str
    segments: dict[Segment, BrokerageRow]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        missing = [segment.value for segment in Segment if segment not in self.segments]
        if missing:
            raise ValueError(f"no brokerage for {missing}")
        return self


class DpCharge(ConfigModel):
    per_scrip_per_day_inr: AmountText
    taxed: bool
    status: Status
    source: str


class SpreadConfig(ConfigModel):
    estimator: Literal["TWO_DAY", "WINDOW"]
    window_sessions: PositiveInt
    min_pairs: PositiveInt
    min_half_spread_ticks: PositiveText
    status: Status
    source: str

    @model_validator(mode="after")
    def _window(self) -> Self:
        if self.min_pairs > self.window_sessions:
            raise ValueError("min_pairs must not exceed window_sessions")
        return self


class ImpactConfig(ConfigModel):
    cost_exponent: float
    y: dict[str, Annotated[float, Field(gt=0)]]
    style_multiplier: dict[ExecStyle, Annotated[float, Field(gt=0)]]
    permanent_fraction: Annotated[float, Field(ge=0, le=1)]
    status: Status
    source: str
    note: str | None = None

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if self.cost_exponent not in COST_EXPONENTS:
            raise ValueError(f"cost_exponent must be one of {COST_EXPONENTS}")
        if OTHER_BUCKET not in self.y:
            raise ValueError(f"y needs an {OTHER_BUCKET} bucket")
        missing = [style for style in EXEC_STYLES if style not in self.style_multiplier]
        if missing:
            raise ValueError(f"no style_multiplier for {missing}")
        return self


class CostsConfig(ConfigModel):
    sources: dict[str, str]
    brokerage: Brokerage
    dp_charge: DpCharge
    spread: SpreadConfig
    impact: ImpactConfig

    @model_validator(mode="after")
    def _sources(self) -> Self:
        used = {
            "brokerage": self.brokerage.source,
            "dp_charge": self.dp_charge.source,
            "spread": self.spread.source,
            "impact": self.impact.source,
        }
        for section, key in used.items():
            if key not in self.sources:
                raise ValueError(f"{section}: source {key!r} is not in sources")
        return self


def load_costs(config_dir: Path) -> CostsConfig:
    return load_yaml_model(config_dir / "costs" / "costs.yaml", CostsConfig)
