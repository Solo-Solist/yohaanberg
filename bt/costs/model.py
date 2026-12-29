"""One cost model for the optimiser, the backtests, pre-trade estimates and TCA
(spec 07 D8, spec 08 s3.6; ticket P2-02).

Explicit costs: statutory and exchange charges of the trade date from ``MarketRules``,
plus brokerage and depository charges from ``config/costs/costs.yaml``, in exact
decimals. Implicit costs: half-spread plus power-law impact, as fractions of traded
value. Amounts are not rounded the way a contract note rounds them (to the paisa or
rupee per line); the difference is below one rupee per trade.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, fields
from decimal import Decimal
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bt.common.rules import Base, Component, MarketRules, Segment, Side, Status
from bt.common.rules.models import weakest
from bt.costs.config import OTHER_BUCKET, CostsConfig, ExecStyle, load_costs

_ZERO = Decimal(0)
_AMOUNTS = (
    "brokerage",
    "stt",
    "exchange_txn",
    "ipft",
    "sebi_fee",
    "stamp_duty",
    "gst",
    "dp_charges",
)
_FIELD_OF = {
    Component.STT: "stt",
    Component.EXCHANGE_TXN: "exchange_txn",
    Component.IPFT: "ipft",
    Component.SEBI_FEE: "sebi_fee",
    Component.STAMP_DUTY: "stamp_duty",
}


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Explicit cost of a trade in rupees. ``gst`` is the tax on the charges (service
    tax before 2017-07-01). ``status`` is the weakest status among the rules used."""

    brokerage: Decimal = _ZERO
    stt: Decimal = _ZERO
    exchange_txn: Decimal = _ZERO
    ipft: Decimal = _ZERO
    sebi_fee: Decimal = _ZERO
    stamp_duty: Decimal = _ZERO
    gst: Decimal = _ZERO
    dp_charges: Decimal = _ZERO
    rule_ids: tuple[str, ...] = ()
    status: Status = Status.VERIFIED

    @property
    def total(self) -> Decimal:
        return sum((getattr(self, name) for name in _AMOUNTS), _ZERO)

    def __add__(self, other: CostBreakdown) -> CostBreakdown:
        amounts = {name: getattr(self, name) + getattr(other, name) for name in _AMOUNTS}
        ids = tuple(dict.fromkeys((*self.rule_ids, *other.rule_ids)))
        return CostBreakdown(**amounts, rule_ids=ids, status=weakest((self.status, other.status)))


assert {f.name for f in fields(CostBreakdown)} == {*_AMOUNTS, "rule_ids", "status"}


@dataclass(frozen=True, slots=True)
class ImplicitCost:
    """Half-spread and impact as fractions of traded value."""

    half_spread: float
    impact: float

    @property
    def total(self) -> float:
        return self.half_spread + self.impact


@dataclass(frozen=True, slots=True)
class TradeCost:
    value: Decimal
    explicit: CostBreakdown
    implicit: ImplicitCost
    implicit_inr: Decimal

    @property
    def total_inr(self) -> Decimal:
        return self.explicit.total + self.implicit_inr

    @property
    def total_bps(self) -> float:
        return float(self.total_inr / self.value) * 1e4


@dataclass(frozen=True, slots=True)
class ExplicitTerms:
    """Explicit cost of one executed order as a function of its value, in floats.

    The same charges as ``CostModel.explicit`` for one order (``orders=1``, default
    depository debits, no charge on intrinsic value), for arrays of trades in the
    vectorised engine. ``cost`` agrees with ``explicit(...).total`` to float precision.
    """

    rate: float  # charges proportional to value, with the tax on them; no brokerage
    brokerage_rate: float
    brokerage_cap: float  # per order; infinite when there is none
    brokerage_flat: float  # per order
    brokerage_tax: float
    fixed: float  # depository charge of a sale that delivers shares, with tax

    def cost(self, value: ArrayLike) -> NDArray[np.float64]:
        """Rupees of explicit cost for each traded value; zero where nothing trades."""
        v = np.asarray(value, dtype=np.float64)
        if np.any(v < 0):
            raise ValueError("traded values must not be negative")
        brokerage = np.minimum(self.brokerage_rate * v, self.brokerage_cap) + self.brokerage_flat
        cost = self.rate * v + brokerage * (1.0 + self.brokerage_tax) + self.fixed
        return np.where(v > 0, cost, 0.0)


def impact_fraction(
    participation: ArrayLike, sigma: ArrayLike, y: ArrayLike, cost_exponent: float
) -> NDArray[np.float64]:
    """Impact as a fraction of traded value: ``y * sigma * participation ** (cost_exponent - 1)``.

    ``participation`` is quantity over average daily volume, ``sigma`` the daily
    volatility. Works on arrays, for the vectorised engine and the optimiser.
    """
    part = np.asarray(participation, dtype=np.float64)
    if np.any(part < 0) or np.any(np.asarray(sigma, dtype=np.float64) < 0):
        raise ValueError("participation and sigma must not be negative")
    return (
        np.asarray(y, dtype=np.float64)
        * np.asarray(sigma, dtype=np.float64)
        * np.power(part, cost_exponent - 1)
    )


class CostModel:
    def __init__(self, rules: MarketRules, config: CostsConfig) -> None:
        self._rules = rules
        self._config = config

    @classmethod
    def from_config(cls, config_dir: Path, rules: MarketRules | None = None) -> CostModel:
        return cls(rules or MarketRules.from_config(config_dir), load_costs(config_dir))

    @property
    def config(self) -> CostsConfig:
        return self._config

    # ------------------------------------------------------------------------ explicit

    def explicit(
        self,
        day: dt.date,
        exchange: str,
        segment: Segment,
        side: Side,
        value: Decimal,
        *,
        intrinsic_value: Decimal | None = None,
        orders: int = 1,
        dp_debits: int | None = None,
    ) -> CostBreakdown:
        """Explicit cost of one side of a trade.

        ``value`` is price x quantity in the segment's own terms: traded value for
        shares and futures, premium for an option trade, settlement value for an
        exercise or a delivery. ``intrinsic_value`` is needed where exercise is taxed
        on it. ``orders`` is the number of executed orders the value was traded in.
        ``dp_debits`` is the number of depository debits; by default one for a sale
        that delivers shares, so pass 0 for later fills in the same scrip that day.
        """
        if value <= 0:
            raise ValueError("value must be positive")
        if orders < 1:
            raise ValueError("orders must be at least 1")
        schedule = self._rules.charges_schedule(day)
        amounts = dict.fromkeys(_AMOUNTS, _ZERO)
        ids: list[str] = []
        statuses: list[Status] = []
        for line in schedule.lines(exchange, segment, side):
            base = value
            if line.base is Base.INTRINSIC_VALUE:
                if intrinsic_value is None:
                    raise ValueError(f"{line.rule_id} is charged on intrinsic value; pass it")
                base = intrinsic_value
            amounts[_FIELD_OF[line.component]] += line.rate * base
            ids.append(line.rule_id)
            statuses.append(line.status)

        broker = self._config.brokerage.segments[segment]
        amounts["brokerage"] = broker.amount(value, orders)
        statuses.append(broker.status)

        delivers = side is Side.SELL and segment in (Segment.EQ_DELIVERY, Segment.DERIV_PHYSICAL)
        debits = (1 if delivers else 0) if dp_debits is None else dp_debits
        if debits < 0:
            raise ValueError("dp_debits must not be negative")
        dp = self._config.dp_charge
        amounts["dp_charges"] = dp.per_scrip_per_day_inr * debits
        if debits:
            statuses.append(dp.status)

        service_tax = schedule.tax_rate("BROKERAGE")
        amounts["gst"] = (
            service_tax * amounts["brokerage"]
            + schedule.tax_rate(Component.EXCHANGE_TXN) * amounts["exchange_txn"]
            + schedule.tax_rate(Component.IPFT) * amounts["ipft"]
            + schedule.tax_rate(Component.SEBI_FEE) * amounts["sebi_fee"]
            + (service_tax * amounts["dp_charges"] if dp.taxed else _ZERO)
        )
        ids.extend(tax.rule_id for tax in schedule.taxes)
        statuses.extend(tax.status for tax in schedule.taxes)
        return CostBreakdown(**amounts, rule_ids=tuple(ids), status=weakest(statuses))

    def explicit_rate(self, day: dt.date, exchange: str, segment: Segment, side: Side) -> Decimal:
        """Explicit cost per rupee traded, for the optimiser's linear term.

        Charges that are a fraction of value, with the tax on them. Fixed amounts per
        order or per scrip (flat or capped brokerage, depository charge) are left out;
        ``explicit`` has them.
        """
        schedule = self._rules.charges_schedule(day)
        rate = _ZERO
        for line in schedule.lines(exchange, segment, side):
            if line.base is Base.INTRINSIC_VALUE:
                raise ValueError(f"{line.rule_id} is charged on intrinsic value, not on value")
            rate += line.rate * (1 + schedule.tax_rate(line.component))
        broker = self._config.brokerage.segments[segment]
        if broker.rate is not None and broker.cap_per_order_inr is None:
            rate += broker.rate * (1 + schedule.tax_rate("BROKERAGE"))
        return rate

    def explicit_terms(
        self, day: dt.date, exchange: str, segment: Segment, side: Side
    ) -> ExplicitTerms:
        """``explicit`` for one order on ``day`` as a formula in the traded value."""
        schedule = self._rules.charges_schedule(day)
        rate = _ZERO
        for line in schedule.lines(exchange, segment, side):
            if line.base is Base.INTRINSIC_VALUE:
                raise ValueError(f"{line.rule_id} is charged on intrinsic value, not on value")
            rate += line.rate * (1 + schedule.tax_rate(line.component))
        broker = self._config.brokerage.segments[segment]
        service_tax = schedule.tax_rate("BROKERAGE")
        delivers = side is Side.SELL and segment in (Segment.EQ_DELIVERY, Segment.DERIV_PHYSICAL)
        dp = self._config.dp_charge
        fixed = dp.per_scrip_per_day_inr * (1 + service_tax if dp.taxed else 1) if delivers else 0
        return ExplicitTerms(
            rate=float(rate),
            brokerage_rate=float(broker.rate or 0),
            brokerage_cap=float(broker.cap_per_order_inr or "inf"),
            brokerage_flat=float(broker.flat_per_order_inr or 0),
            brokerage_tax=float(service_tax),
            fixed=float(fixed),
        )

    # ------------------------------------------------------------------------ implicit

    def half_spread(self, spread: float, *, price: float, tick: float) -> float:
        """Half of an estimated or quoted spread (a fraction of price), never below
        the configured number of ticks."""
        if not math.isfinite(spread) or spread < 0:
            raise ValueError("no usable spread estimate; pass a quoted or bucket spread")
        if price <= 0 or tick <= 0:
            raise ValueError("price and tick must be positive")
        floor = float(self._config.spread.min_half_spread_ticks) * tick / price
        return max(spread / 2, floor)

    def y(self, bucket: str) -> float:
        table = self._config.impact.y
        return table.get(bucket, table[OTHER_BUCKET])

    def implicit(
        self,
        *,
        participation: float,
        sigma: float,
        half_spread: float,
        bucket: str = OTHER_BUCKET,
        style: ExecStyle = "VWAP_NEXT",
    ) -> ImplicitCost:
        """Half-spread and impact of one order, as fractions of its value."""
        if half_spread < 0:
            raise ValueError("half_spread must not be negative")
        impact = float(
            impact_fraction(participation, sigma, self.y(bucket), self._config.impact.cost_exponent)
        )
        k = self._config.impact.style_multiplier[style]
        return ImplicitCost(half_spread * k, impact * k)

    # --------------------------------------------------------------------------- total

    def trade_cost(
        self,
        day: dt.date,
        exchange: str,
        segment: Segment,
        side: Side,
        *,
        quantity: int,
        price: Decimal,
        adv_quantity: float,
        sigma: float,
        half_spread: float,
        bucket: str = OTHER_BUCKET,
        style: ExecStyle = "VWAP_NEXT",
        orders: int = 1,
        dp_debits: int | None = None,
    ) -> TradeCost:
        """Explicit and implicit cost of trading ``quantity`` at ``price`` on ``day``."""
        if quantity <= 0 or adv_quantity <= 0:
            raise ValueError("quantity and adv_quantity must be positive")
        value = price * quantity
        explicit = self.explicit(
            day, exchange, segment, side, value, orders=orders, dp_debits=dp_debits
        )
        implicit = self.implicit(
            participation=quantity / adv_quantity,
            sigma=sigma,
            half_spread=half_spread,
            bucket=bucket,
            style=style,
        )
        implicit_inr = (value * Decimal(repr(implicit.total))).quantize(Decimal("0.01"))
        return TradeCost(value, explicit, implicit, implicit_inr)
