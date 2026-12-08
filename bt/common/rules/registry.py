"""MarketRules: every market-structure rule, asked as of a date (spec 08 D4; ticket P2-01).

The registry reads ``config/market_rules/*.yaml`` and answers questions such as "what
does a futures sale cost on this date" or "how many days until this trade settles". It
never uses a rule outside the period the rule is written for: a question no row covers
raises ``RuleNotCovered``. Each answer says which row gave it and how well that row was
checked, so a backtest can list the unverified rules its result depends on.

Facts about one security (the date it moved to T+1, its band, its first physically
settled expiry) are passed in by the caller; this package holds market-wide rules only
and reads no market data.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Literal, Protocol

from bt.common.calendars import Cycle, Expiry, ExpiryCalendar
from bt.common.config import load_yaml_model
from bt.common.errors import RuleNotCovered
from bt.common.hashing import hash_object
from bt.common.rules.models import (
    BanRow,
    Base,
    ChargeRow,
    ChargesFile,
    CircuitBreakerRow,
    Component,
    ContractValueRow,
    CycleRow,
    DatedRow,
    DynamicBandRow,
    Entity,
    LimitBasis,
    LimitScope,
    LimitsFile,
    LimitWhen,
    LotsFile,
    MarginsFile,
    MeasureName,
    MeasureRow,
    MeasuresFile,
    MwplRow,
    PriceBandsFile,
    RulesFile,
    Segment,
    SettlementFile,
    SettlementModeRow,
    Side,
    Status,
    TaxRow,
    TickKind,
    TickRegime,
    TicksFile,
    UnderlyingKind,
    weakest,
)

FILES: dict[str, type[RulesFile]] = {
    "charges": ChargesFile,
    "settlement": SettlementFile,
    "ticks": TicksFile,
    "price_bands": PriceBandsFile,
    "lots": LotsFile,
    "margins": MarginsFile,
    "measures": MeasuresFile,
    "limits": LimitsFile,
}

CONTRACT_MASTER = "CONTRACT_MASTER"
EXPIRY_RULES = "expiry_rules"
EXPIRY_RULES_SOURCE = "config/calendars/expiry_rules.yaml"


@dataclass(frozen=True, slots=True)
class Ruling[T]:
    """An answer and where it came from.

    ``approximate`` is set when the true answer depends on a fact about one security
    that the caller did not supply; the value is then the rule before the change.
    """

    value: T
    rule_id: str
    status: Status
    approximate: bool = False


@dataclass(frozen=True, slots=True)
class RuleRef:
    """One rule row, for listings and run manifests."""

    file: str
    rule_id: str
    status: Status
    source: str
    effective_from: dt.date
    effective_to: dt.date | None


@dataclass(frozen=True, slots=True)
class ChargeLine:
    rule_id: str
    component: Component
    base: Base
    rate: Decimal
    status: Status


@dataclass(frozen=True, slots=True)
class ChargesSchedule:
    """Statutory and exchange charges in force on one trade date."""

    day: dt.date
    rows: tuple[ChargeRow, ...]
    taxes: tuple[TaxRow, ...]
    no_charge: frozenset[tuple[Component, Segment]]

    def lines(self, exchange: str, segment: Segment, side: Side) -> tuple[ChargeLine, ...]:
        """Charges on one side of a trade. Raises if a component has no rule that day."""
        out: list[ChargeLine] = []
        for component in Component:
            matching = [
                row
                for row in self.rows
                if row.component is component
                and exchange in row.exchanges
                and segment in row.segments
            ]
            if not matching:
                if (component, segment) in self.no_charge:
                    continue
                raise RuleNotCovered(f"no {component} rule for {exchange} {segment} on {self.day}")
            out.extend(
                ChargeLine(row.rule_id, component, row.base, row.rate, row.status)
                for row in matching
                if side in row.sides
            )
        return tuple(out)

    def rate(self, exchange: str, segment: Segment, side: Side, component: Component) -> Decimal:
        """Rate of one component on one side; zero where that side is not charged."""
        lines = self.lines(exchange, segment, side)
        return sum((line.rate for line in lines if line.component is component), Decimal(0))

    def tax_rate(self, item: Component | Literal["BROKERAGE"]) -> Decimal:
        """GST or service tax as a fraction of ``item``; zero for items not taxed."""
        if not self.taxes:
            raise RuleNotCovered(f"no tax-on-charges rule on {self.day}")
        return sum((tax.rate for tax in self.taxes if str(item) in tax.applies_to), Decimal(0))


class ContractTerms(Protocol):
    """Lot sizes read from the exchange contract master (``ref.fo_contract_lot``)."""

    def lot_size(
        self, exchange: str, underlying: str, expiry: dt.date, day: dt.date
    ) -> int | None: ...


def round_to_tick(price: Decimal, tick: Decimal, mode: Literal["DOWN", "UP", "NEAREST"]) -> Decimal:
    """``price`` moved onto the tick grid."""
    if tick <= 0:
        raise ValueError("tick must be positive")
    rounding = {"DOWN": ROUND_FLOOR, "UP": ROUND_CEILING, "NEAREST": ROUND_HALF_EVEN}[mode]
    steps = (price / tick).to_integral_value(rounding=rounding)
    return (steps * tick).quantize(tick)


class MarketRules:
    def __init__(
        self,
        files: dict[str, RulesFile],
        *,
        expiry_calendar: ExpiryCalendar | None = None,
        contract_terms: ContractTerms | None = None,
    ) -> None:
        missing = set(FILES) - set(files)
        if missing:
            raise ValueError(f"missing rule files: {sorted(missing)}")
        self._files = dict(files)
        self._charges = _typed(files["charges"], ChargesFile)
        self._settlement = _typed(files["settlement"], SettlementFile)
        self._ticks = _typed(files["ticks"], TicksFile)
        self._bands = _typed(files["price_bands"], PriceBandsFile)
        self._lots = _typed(files["lots"], LotsFile)
        self._margins = _typed(files["margins"], MarginsFile)
        self._measures = _typed(files["measures"], MeasuresFile)
        self._limits = _typed(files["limits"], LimitsFile)
        self._expiries = expiry_calendar
        self._contract_terms = contract_terms
        self._no_charge = frozenset(
            (entry.component, segment)
            for entry in self._charges.no_charge
            for segment in entry.segments
        )
        self.config_hash = hash_object(
            {name: file.model_dump(mode="json") for name, file in sorted(files.items())}
        )

    @classmethod
    def from_config(
        cls,
        config_dir: Path,
        *,
        expiry_calendar: ExpiryCalendar | None = None,
        contract_terms: ContractTerms | None = None,
    ) -> MarketRules:
        """Load ``config_dir/market_rules``; expiries come from ``config_dir/calendars``."""
        rules_dir = config_dir / "market_rules"
        files = {
            name: load_yaml_model(rules_dir / f"{name}.yaml", model)
            for name, model in FILES.items()
        }
        calendar = expiry_calendar or ExpiryCalendar.from_seed(config_dir / "calendars")
        return cls(files, expiry_calendar=calendar, contract_terms=contract_terms)

    # ------------------------------------------------------------------------ charges

    def charges_schedule(self, day: dt.date) -> ChargesSchedule:
        rows = tuple(row for row in self._charges.charges if row.covers(day))
        taxes = tuple(row for row in self._charges.tax_on_charges if row.covers(day))
        if not rows:
            raise RuleNotCovered(f"no charge rule covers {day}")
        return ChargesSchedule(day, rows, taxes, self._no_charge)

    # --------------------------------------------------------------------- settlement

    def settlement_cycle(
        self,
        kind: Literal["CASH", "DERIV_CASH", "DERIV_DELIVERY"],
        day: dt.date,
        *,
        t1_from: dt.date | None = None,
    ) -> Ruling[int]:
        """Sessions between a trade (for DERIV_DELIVERY: the expiry) and its settlement.

        ``t1_from`` is the first trade date on which this security settled T+1. It only
        matters during the phase-in (2022-02-25 to 2023-01-26); without it the answer
        there is the old cycle, marked approximate.
        """
        family: Sequence[CycleRow] = {
            "CASH": self._settlement.cash,
            "DERIV_CASH": self._settlement.derivatives_cash,
            "DERIV_DELIVERY": self._settlement.derivatives_delivery,
        }[kind]
        row = _one(family, day, f"{kind} settlement cycle")
        if row.mode == "ALL":
            return Ruling(row.days, row.rule_id, row.status)
        assert row.days_after_migration is not None
        if t1_from is None:
            return Ruling(row.days, row.rule_id, row.status, approximate=True)
        days = row.days_after_migration if day >= t1_from else row.days
        return Ruling(days, row.rule_id, row.status)

    def is_physically_settled(
        self,
        underlying_kind: UnderlyingKind,
        expiry: dt.date,
        *,
        physical_from: dt.date | None = None,
    ) -> Ruling[bool]:
        """Whether a contract expiring on ``expiry`` settles by delivery.

        ``physical_from`` is the first physically settled expiry of this stock. It only
        matters for expiries from 2018-07-26 to 2019-09-30; without it the answer there
        is cash settlement, marked approximate.
        """
        family: Sequence[SettlementModeRow] = (
            self._settlement.index_derivative_settlement
            if underlying_kind == "INDEX"
            else self._settlement.stock_derivative_settlement
        )
        row = _one(family, expiry, f"{underlying_kind} derivative settlement mode")
        if row.mode != "PER_SECURITY":
            return Ruling(row.mode == "PHYSICAL", row.rule_id, row.status)
        if physical_from is None:
            return Ruling(False, row.rule_id, row.status, approximate=True)
        return Ruling(expiry >= physical_from, row.rule_id, row.status)

    # -------------------------------------------------------------------------- ticks

    def tick_regime(self, kind: TickKind, day: dt.date) -> TickRegime:
        rows = [row for row in self._ticks.regimes if kind in row.kinds]
        return _one(rows, day, f"{kind} tick size")

    def tick_size(
        self, kind: TickKind, day: dt.date, reference_price: Decimal | None = None
    ) -> Ruling[Decimal]:
        """Tick on ``day``. Where the regime has price slabs, ``reference_price`` is the
        price named by ``tick_regime(kind, day).reference`` and is required."""
        regime = self.tick_regime(kind, day)
        if regime.reference == "NONE":
            return Ruling(regime.slabs[0].tick, regime.rule_id, regime.status)
        if reference_price is None:
            raise RuleNotCovered(
                f"{kind} tick on {day} depends on price ({regime.reference}); pass reference_price"
            )
        if reference_price <= 0:
            raise ValueError("reference_price must be positive")
        return Ruling(regime.tick_for(reference_price), regime.rule_id, regime.status)

    # -------------------------------------------------------------------- price bands

    def price_band(
        self,
        previous_close: Decimal,
        day: dt.date,
        *,
        has_derivatives: bool,
        band: Decimal | None,
        tick: Decimal,
    ) -> Ruling[tuple[Decimal, Decimal]] | None:
        """(lower, upper) price limits, or None for a share with derivatives (no fixed band).

        ``band`` is the share's band that day from the exchange band file, as a fraction.
        """
        if has_derivatives:
            return None
        row = _one(self._bands.fixed_bands, day, "fixed price band")
        if band is None:
            raise RuleNotCovered(f"the band of a share on {day} comes from the band file")
        if band not in row.allowed:
            raise RuleNotCovered(f"{band} is not a band size in force on {day}")
        if previous_close <= 0:
            raise ValueError("previous_close must be positive")
        lower = round_to_tick(previous_close * (1 - band), tick, "UP")
        upper = round_to_tick(previous_close * (1 + band), tick, "DOWN")
        return Ruling((lower, upper), row.rule_id, row.status)

    def dynamic_band(self, day: dt.date) -> DynamicBandRow:
        """Band rules for shares with derivatives; ``range_after(n)`` gives the band size."""
        return _one(self._bands.dynamic_bands, day, "dynamic price band")

    def circuit_breaker(self, day: dt.date) -> CircuitBreakerRow:
        return _one(self._bands.circuit_breakers, day, "market-wide circuit breaker")

    # --------------------------------------------------------------------------- lots

    def lot_size(
        self, exchange: str, underlying: str, expiry: dt.date, cycle: Cycle, day: dt.date
    ) -> Ruling[int]:
        """Lot of one contract as of ``day``: the contract master if it knows the
        contract, otherwise the projection rows for index contracts."""
        if self._contract_terms is not None:
            observed = self._contract_terms.lot_size(exchange, underlying, expiry, day)
            if observed is not None:
                return Ruling(observed, CONTRACT_MASTER, Status.VERIFIED)
        rows = [
            row
            for row in self._lots.index_lots
            if row.exchange == exchange and row.underlying == underlying and row.cycle is cycle
        ]
        if not rows:
            raise RuleNotCovered(
                f"no lot for {exchange}:{underlying} {cycle}; load the contract master"
            )
        row = _one(rows, expiry, f"{exchange}:{underlying} {cycle} lot for expiry")
        return Ruling(row.lot, row.rule_id, row.status)

    def index_contract_value(self, day: dt.date) -> ContractValueRow:
        return _one(self._lots.index_contract_value, day, "index contract value rule")

    # ------------------------------------------------------------------------ expiries

    def expiry_dates(
        self,
        exchange: str,
        underlying: str,
        start: dt.date,
        end: dt.date,
        cycle: Cycle | None = None,
    ) -> tuple[Expiry, ...]:
        """Expiries in ``start..end``: observed dates first, dated weekday rules otherwise."""
        if self._expiries is None:
            raise RuleNotCovered("no expiry calendar was given to the registry")
        return self._expiries.expiries(exchange, underlying, start, end, cycle)

    # ------------------------------------------------------------------------ measures

    def measure(self, name: MeasureName, day: dt.date) -> MeasureRow | None:
        """The measure if it is in force on ``day``, else None (it did not exist yet)."""
        if day < self._measures.known_from:
            raise RuleNotCovered(f"measures are not known before {self._measures.known_from}")
        rows = [row for row in self._measures.measures if row.name is name and row.covers(day)]
        return rows[0] if rows else None

    def weekly_benchmark(self, exchange: str, day: dt.date) -> Ruling[str] | None:
        """The only index allowed weekly options on ``exchange``, or None before the rule."""
        row = self.measure(MeasureName.ONE_WEEKLY_BENCHMARK, day)
        if row is None:
            return None
        values = row.values or {}
        if exchange not in values:
            raise RuleNotCovered(f"no weekly benchmark listed for {exchange}")
        return Ruling(values[exchange], row.rule_id, row.status)

    # ------------------------------------------------------------------------- margins

    def extreme_loss_rate(
        self,
        underlying_kind: UnderlyingKind,
        day: dt.date,
        *,
        short_option: bool = False,
        otm_fraction: Decimal | None = None,
        months_to_expiry: Decimal | None = None,
        expires_today: bool = False,
    ) -> Ruling[Decimal]:
        """Extreme loss margin as a fraction of notional value.

        For a short option pass how far out of the money the strike is (``otm_fraction``,
        against the previous close) and the residual maturity; the highest applicable
        rate is used. A short index option on its expiry day carries the extra rate of
        ``EXPIRY_DAY_SHORT_OPTION_ELM`` once that measure is in force.
        """
        rows = [row for row in self._margins.extreme_loss if row.underlying_kind == underlying_kind]
        base = _one([r for r in rows if r.condition == "BASE"], day, f"{underlying_kind} ELM")
        chosen = base
        if short_option:
            for row in rows:
                if not row.covers(day) or row.rate <= chosen.rate:
                    continue
                deep = (
                    row.otm_fraction is not None
                    and otm_fraction is not None
                    and otm_fraction > row.otm_fraction
                )
                long_dated = (
                    row.min_months is not None
                    and months_to_expiry is not None
                    and months_to_expiry > row.min_months
                )
                if deep or long_dated:
                    chosen = row
        rate, ids, statuses = chosen.rate, [chosen.rule_id], [chosen.status]
        if short_option and expires_today and underlying_kind == "INDEX":
            extra = self.measure(MeasureName.EXPIRY_DAY_SHORT_OPTION_ELM, day)
            if extra is not None:
                assert extra.rate is not None
                rate += extra.rate
                ids.append(extra.rule_id)
                statuses.append(extra.status)
        return Ruling(rate, "+".join(ids), weakest(statuses))

    def calendar_spread_divisor(
        self, day: dt.date, *, near_leg_expires_today: bool = False
    ) -> Ruling[int | None]:
        """ELM on a futures calendar spread is charged on 1/divisor of the far-month
        value. None = no spread benefit (near leg on its expiry day, once the measure
        ``NO_CALENDAR_SPREAD_ON_EXPIRY_DAY`` is in force)."""
        row = _one(self._margins.calendar_spread, day, "calendar spread margin")
        if near_leg_expires_today:
            stop = self.measure(MeasureName.NO_CALENDAR_SPREAD_ON_EXPIRY_DAY, day)
            if stop is not None:
                return Ruling(None, stop.rule_id, stop.status)
        return Ruling(row.far_leg_divisor, row.rule_id, row.status)

    # -------------------------------------------------------------------------- limits

    def position_limit(
        self,
        scope: LimitScope,
        entity: Entity,
        basis: LimitBasis,
        day: dt.date,
        *,
        when: LimitWhen = LimitWhen.EOD,
        basis_value: Decimal | None = None,
    ) -> Ruling[Decimal]:
        """Limit in the unit of ``basis_value`` (rupees for the future-equivalent limits).

        ``basis_value`` is the futures open interest or the stock's market-wide limit;
        it is required where the rule is a fraction of it.
        """
        rows = [
            row
            for row in self._limits.position_limits
            if row.scope is scope
            and row.basis is basis
            and row.when is when
            and row.applies_to(entity)
        ]
        row = _one(rows, day, f"{scope} {basis} {when} limit for {entity}")
        if row.fraction is None:
            assert row.inr is not None
            return Ruling(Decimal(row.inr), row.rule_id, row.status)
        if basis_value is None:
            raise RuleNotCovered(f"limit {row.rule_id} is a fraction of {basis}; pass basis_value")
        limit = row.fraction * basis_value
        if row.inr is not None:
            limit = max(limit, Decimal(row.inr))
        return Ruling(limit, row.rule_id, row.status)

    def market_wide_limit_rule(self, day: dt.date) -> MwplRow:
        return _one(self._limits.market_wide_limit, day, "market-wide position limit")

    def market_wide_limit(
        self, free_float: Decimal, average_daily_delivery: Decimal, day: dt.date
    ) -> Ruling[Decimal]:
        """Market-wide position limit of a stock; both inputs in the same unit."""
        row = self.market_wide_limit_rule(day)
        limit = max(
            row.floor_free_float_fraction * free_float,
            min(
                row.free_float_fraction * free_float,
                row.delivery_value_multiple * average_daily_delivery,
            ),
        )
        return Ruling(limit, row.rule_id, row.status)

    def ban_rule(self, day: dt.date) -> BanRow:
        return _one(self._limits.ban, day, "ban rule")

    def short_allowed_overnight(self, day: dt.date) -> Ruling[bool]:
        """Whether a short position in a share (cash market) may be carried overnight."""
        row = _one(self._limits.short_selling, day, "short selling rule")
        return Ruling(row.cash_overnight, row.rule_id, row.status)

    # ------------------------------------------------------------------------ listings

    def _refs(self) -> Iterable[RuleRef]:
        for name, file in sorted(self._files.items()):
            for row in file.rows():
                yield RuleRef(
                    name,
                    row.rule_id,
                    row.status,
                    file.sources[row.source],
                    row.effective_from,
                    row.effective_to,
                )
        if self._expiries is not None:
            for rule in self._expiries.rules:
                yield RuleRef(
                    EXPIRY_RULES,
                    rule.id,
                    Status(rule.status),
                    EXPIRY_RULES_SOURCE,
                    rule.valid_from,
                    rule.valid_to,
                )

    def in_force(self, start: dt.date, end: dt.date | None = None) -> tuple[RuleRef, ...]:
        """Every rule in force on some day of ``start..end`` (one day if ``end`` is None).

        Index lot rows and expiry-weekday rules are dated by contract expiry, not by
        trade date; they are listed when an expiry in the period would use them.
        """
        last = start if end is None else end
        if last < start:
            raise ValueError("end must not be before start")
        return tuple(
            ref
            for ref in self._refs()
            if ref.effective_from <= last and start <= (ref.effective_to or dt.date.max)
        )

    def not_verified(self, start: dt.date, end: dt.date) -> tuple[RuleRef, ...]:
        """Rules in force in the period that were not read in a primary document."""
        return tuple(ref for ref in self.in_force(start, end) if ref.status is not Status.VERIFIED)

    def change_dates(self, start: dt.date, end: dt.date) -> tuple[dt.date, ...]:
        """Dates in ``start..end`` on which some rule starts or stops applying."""
        dates: set[dt.date] = set()
        for ref in self._refs():
            dates.add(ref.effective_from)
            if ref.effective_to is not None:
                dates.add(ref.effective_to + dt.timedelta(days=1))
        return tuple(sorted(day for day in dates if start <= day <= end))

    def snapshot_hash(self, day: dt.date) -> str:
        """Hash of the rules in force on ``day``; equal hashes mean equal rules."""
        return hash_object(
            {
                "config": self.config_hash,
                "rules": sorted(f"{ref.file}:{ref.rule_id}" for ref in self.in_force(day)),
            }
        )


def _typed[F: RulesFile](file: RulesFile, model: type[F]) -> F:
    if not isinstance(file, model):
        raise TypeError(f"expected {model.__name__}, got {type(file).__name__}")
    return file


def _one[R: DatedRow](rows: Sequence[R], day: dt.date, what: str) -> R:
    """The row covering ``day``. Validation guarantees there is at most one."""
    for row in rows:
        if row.covers(day):
            return row
    raise RuleNotCovered(f"no {what} rule covers {day}")
