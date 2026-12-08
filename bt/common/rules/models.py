"""Schemas of the dated market-rule files under ``config/market_rules/`` (ticket P2-01).

Every row carries the period it is in force, how well it was checked (``status``) and a
key into the file's ``sources``. Validation fails at load time when two rows that answer
the same question overlap in time, when a source key is missing, or when a row marked
VERIFIED does not point at a document.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, model_validator

from bt.common.calendars import Cycle
from bt.common.config import ConfigModel, PositiveInt

Exchange = Literal["NSE", "BSE"]
EXCHANGES: tuple[Exchange, ...] = ("NSE", "BSE")


def _decimal_text(value: object) -> Decimal:
    """Rates and prices are written as text so that 0.10 is read exactly."""
    if not isinstance(value, str):
        raise ValueError('write the number as text, for example "0.001"')
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{value!r} is not a decimal number") from exc
    if not number.is_finite():
        raise ValueError(f"{value!r} is not a finite number")
    return number


DecimalText = Annotated[Decimal, BeforeValidator(_decimal_text)]
RateText = Annotated[Decimal, BeforeValidator(_decimal_text), Field(ge=0, lt=1)]
PositiveText = Annotated[Decimal, BeforeValidator(_decimal_text), Field(gt=0)]
AmountText = Annotated[Decimal, BeforeValidator(_decimal_text), Field(ge=0)]


class Status(StrEnum):
    """How a value was checked, strongest first."""

    VERIFIED = "VERIFIED"  # read in an exchange, SEBI or government document
    SECONDARY = "SECONDARY"  # broker or professional summary, or only partly primary
    UNVERIFIED = "UNVERIFIED"  # from memory or inference
    ASSUMPTION = "ASSUMPTION"  # a stand-in where the real rule cannot be expressed


_STRENGTH = {status: rank for rank, status in enumerate(Status)}


def weakest(statuses: Iterable[Status]) -> Status:
    """The least reliable of several statuses: an answer is as good as its worst input."""
    return max(statuses, key=_STRENGTH.__getitem__)


class DatedRow(ConfigModel):
    """A rule in force on ``effective_from..effective_to`` inclusive (null = still in force)."""

    effective_from: dt.date
    effective_to: dt.date | None
    status: Status
    source: str
    note: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.effective_to is not None and self.effective_from > self.effective_to:
            raise ValueError("effective_from must not be after effective_to")
        return self

    @property
    def end(self) -> dt.date:
        return self.effective_to or dt.date.max

    def covers(self, day: dt.date) -> bool:
        return self.effective_from <= day <= self.end

    @property
    def rule_id(self) -> str:
        raise NotImplementedError

    def atoms(self) -> tuple[Hashable, ...]:
        """The questions this row answers. Two rows sharing one must not overlap in time."""
        raise NotImplementedError


class IdRow(DatedRow):
    id: Annotated[str, Field(pattern=r"^[A-Z0-9][A-Z0-9-]*$")]

    @property
    def rule_id(self) -> str:
        return self.id


def check_rows(sources: dict[str, str], rows: Sequence[DatedRow]) -> None:
    """Shared file validation: sources, unique ids, no overlap for one question."""
    seen: dict[str, DatedRow] = {}
    for row in rows:
        if row.source not in sources:
            raise ValueError(f"rule {row.rule_id}: source {row.source!r} is not in sources")
        if row.status is Status.VERIFIED and not sources[row.source].startswith("https://"):
            raise ValueError(f"rule {row.rule_id}: a VERIFIED rule needs a document URL")
        if row.rule_id in seen:
            raise ValueError(f"rule id {row.rule_id} appears twice")
        seen[row.rule_id] = row
    by_atom: dict[Hashable, list[DatedRow]] = {}
    for row in rows:
        for atom in row.atoms():
            for other in by_atom.setdefault(atom, []):
                if row.effective_from <= other.end and other.effective_from <= row.end:
                    raise ValueError(
                        f"rules {other.rule_id} and {row.rule_id} overlap in time for {atom}"
                    )
            by_atom[atom].append(row)


class RulesFile(ConfigModel):
    sources: dict[str, str]

    def rows(self) -> tuple[DatedRow, ...]:
        raise NotImplementedError

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_rows(self.sources, self.rows())
        return self


# ------------------------------------------------------------------------------ charges


class Component(StrEnum):
    STT = "STT"
    EXCHANGE_TXN = "EXCHANGE_TXN"
    IPFT = "IPFT"
    SEBI_FEE = "SEBI_FEE"
    STAMP_DUTY = "STAMP_DUTY"


class Segment(StrEnum):
    EQ_DELIVERY = "EQ_DELIVERY"
    EQ_INTRADAY = "EQ_INTRADAY"
    FUT = "FUT"
    OPT = "OPT"  # option trade, on the premium
    OPT_EXERCISE = "OPT_EXERCISE"  # option exercised at expiry
    DERIV_PHYSICAL = "DERIV_PHYSICAL"  # delivery under a stock derivative


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class Base(StrEnum):
    TURNOVER = "TURNOVER"  # price x quantity
    PREMIUM = "PREMIUM"  # option premium x quantity
    INTRINSIC_VALUE = "INTRINSIC_VALUE"  # (settlement price - strike) x quantity, if positive
    SETTLEMENT_VALUE = "SETTLEMENT_VALUE"  # settlement price x quantity


class ChargeRow(DatedRow):
    component: Component
    exchange: Literal["ALL", "NSE", "BSE"]
    segments: Annotated[tuple[Segment, ...], Field(min_length=1)]
    side: Literal["BUY", "SELL", "BOTH"]
    base: Base
    rate: RateText

    @property
    def rule_id(self) -> str:
        segments = "+".join(self.segments)
        return f"{self.component}/{self.exchange}/{segments}/{self.side}/{self.effective_from}"

    @property
    def exchanges(self) -> tuple[str, ...]:
        return EXCHANGES if self.exchange == "ALL" else (self.exchange,)

    @property
    def sides(self) -> tuple[Side, ...]:
        return tuple(Side) if self.side == "BOTH" else (Side(self.side),)

    def atoms(self) -> tuple[Hashable, ...]:
        return tuple(
            (self.component, exchange, segment, side)
            for exchange in self.exchanges
            for segment in self.segments
            for side in self.sides
        )


class NoCharge(ConfigModel):
    """A component that by design has no row for these segments."""

    component: Component
    segments: Annotated[tuple[Segment, ...], Field(min_length=1)]
    status: Status
    note: str | None = None


Taxable = Literal["BROKERAGE", "EXCHANGE_TXN", "IPFT", "SEBI_FEE"]


class TaxRow(DatedRow):
    name: Literal["SERVICE_TAX", "GST"]
    rate: RateText
    applies_to: Annotated[tuple[Taxable, ...], Field(min_length=1)]

    @property
    def rule_id(self) -> str:
        return f"{self.name}/{self.effective_from}"

    def atoms(self) -> tuple[Hashable, ...]:
        return tuple(("TAX", item) for item in self.applies_to)


class ChargesFile(RulesFile):
    charges: tuple[ChargeRow, ...]
    no_charge: tuple[NoCharge, ...]
    tax_on_charges: tuple[TaxRow, ...]

    def rows(self) -> tuple[DatedRow, ...]:
        return (*self.charges, *self.tax_on_charges)

    @model_validator(mode="after")
    def _no_charge_is_empty(self) -> Self:
        for entry in self.no_charge:
            for row in self.charges:
                if row.component is entry.component and set(row.segments) & set(entry.segments):
                    raise ValueError(
                        f"no_charge lists {entry.component} for a segment that has "
                        f"a row ({row.rule_id})"
                    )
        return self


# --------------------------------------------------------------------------- settlement


class CycleRow(IdRow):
    days: Annotated[int, Field(ge=0, le=5)]
    mode: Literal["ALL", "PER_SECURITY"]
    days_after_migration: Annotated[int, Field(ge=0, le=5)] | None = None

    @model_validator(mode="after")
    def _migration(self) -> Self:
        if (self.mode == "PER_SECURITY") != (self.days_after_migration is not None):
            raise ValueError("days_after_migration is set exactly when mode is PER_SECURITY")
        return self

    def atoms(self) -> tuple[Hashable, ...]:
        return ("cycle",)


class SettlementModeRow(IdRow):
    mode: Literal["CASH", "PER_SECURITY", "PHYSICAL"]

    def atoms(self) -> tuple[Hashable, ...]:
        return ("mode",)


def _check_family(sources: dict[str, str], family: Sequence[DatedRow], name: str) -> None:
    try:
        check_rows(sources, family)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc


class SettlementFile(RulesFile):
    cash: tuple[CycleRow, ...]
    derivatives_cash: tuple[CycleRow, ...]
    derivatives_delivery: tuple[CycleRow, ...]
    stock_derivative_settlement: tuple[SettlementModeRow, ...]
    index_derivative_settlement: tuple[SettlementModeRow, ...]

    def rows(self) -> tuple[DatedRow, ...]:
        return (
            *self.cash,
            *self.derivatives_cash,
            *self.derivatives_delivery,
            *self.stock_derivative_settlement,
            *self.index_derivative_settlement,
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        # Rows of different families answer different questions, so overlap is checked
        # per family; ids are unique across the file.
        for name in (
            "cash",
            "derivatives_cash",
            "derivatives_delivery",
            "stock_derivative_settlement",
            "index_derivative_settlement",
        ):
            _check_family(self.sources, getattr(self, name), name)
        ids = [row.rule_id for row in self.rows()]
        if len(ids) != len(set(ids)):
            raise ValueError("rule ids must be unique across the file")
        if any(row.mode == "PER_SECURITY" for row in self.index_derivative_settlement):
            raise ValueError("index_derivative_settlement cannot be PER_SECURITY")
        return self


# -------------------------------------------------------------------------------- ticks


class TickKind(StrEnum):
    CASH = "CASH"
    ETF = "ETF"
    STOCK_FUT = "STOCK_FUT"
    INDEX_FUT = "INDEX_FUT"
    STOCK_OPT = "STOCK_OPT"
    INDEX_OPT = "INDEX_OPT"


class TickSlab(ConfigModel):
    upto: PositiveText | None
    inclusive: bool = False
    tick: PositiveText

    def holds(self, price: Decimal) -> bool:
        if self.upto is None:
            return True
        return price <= self.upto if self.inclusive else price < self.upto


class TickRegime(IdRow):
    kinds: Annotated[tuple[TickKind, ...], Field(min_length=1)]
    reference: Literal["NONE", "PREV_MONTH_LAST_CLOSE"]
    slabs: Annotated[tuple[TickSlab, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _slabs(self) -> Self:
        *bounded, last = self.slabs
        if last.upto is not None or any(slab.upto is None for slab in bounded):
            raise ValueError("exactly the last slab has upto: null")
        limits = [slab.upto for slab in bounded if slab.upto is not None]
        if limits != sorted(set(limits)):
            raise ValueError("slabs must be in rising price order")
        if self.reference == "NONE" and len(self.slabs) != 1:
            raise ValueError("reference NONE needs exactly one slab")
        return self

    def atoms(self) -> tuple[Hashable, ...]:
        return tuple(self.kinds)

    def tick_for(self, price: Decimal) -> Decimal:
        return next(slab.tick for slab in self.slabs if slab.holds(price))


class TicksFile(RulesFile):
    regimes: tuple[TickRegime, ...]

    def rows(self) -> tuple[DatedRow, ...]:
        return self.regimes


# -------------------------------------------------------------------------- price bands


class FixedBandRow(IdRow):
    allowed: Annotated[tuple[RateText, ...], Field(min_length=1)]
    rounding: Literal["INWARD"]

    def atoms(self) -> tuple[Hashable, ...]:
        return ("fixed",)


class DynamicBandRow(IdRow):
    initial: RateText
    steps: tuple[RateText, ...]
    further_step: RateText
    cooling_off_minutes: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    min_trades: PositiveInt
    min_accounts: PositiveInt
    min_members: PositiveInt | None
    sliding: bool

    def atoms(self) -> tuple[Hashable, ...]:
        return ("dynamic",)

    def range_after(self, widenings: int) -> Decimal:
        """Band size after ``widenings`` widenings in one day."""
        if widenings < 0:
            raise ValueError("widenings must not be negative")
        listed = self.steps[:widenings]
        extra = max(0, widenings - len(self.steps))
        return self.initial + sum(listed, Decimal(0)) + extra * self.further_step


def _clock(value: object) -> dt.time | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError('write the time as text, for example "13:00"')
    return dt.time.fromisoformat(value)


ClockText = Annotated[dt.time | None, BeforeValidator(_clock)]


class BreakerWindow(ConfigModel):
    before: ClockText
    halt_minutes: Annotated[int, Field(ge=0)] | None  # None = rest of the day


class BreakerLevel(ConfigModel):
    trigger: RateText
    windows: Annotated[tuple[BreakerWindow, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _windows(self) -> Self:
        *bounded, last = self.windows
        if last.before is not None or any(w.before is None for w in bounded):
            raise ValueError("exactly the last window has before: null")
        times = [w.before for w in bounded if w.before is not None]
        if times != sorted(set(times)):
            raise ValueError("windows must be in rising time order")
        return self


@dataclass(frozen=True, slots=True)
class Halt:
    """What a market-wide circuit breaker does. ``minutes`` None = rest of the day."""

    trigger: Decimal
    minutes: int | None
    pre_open_minutes: int


class CircuitBreakerRow(IdRow):
    pre_open_minutes_after_halt: Annotated[int, Field(ge=0)]
    levels: Annotated[tuple[BreakerLevel, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _levels(self) -> Self:
        triggers = [level.trigger for level in self.levels]
        if triggers != sorted(set(triggers)):
            raise ValueError("levels must be in rising trigger order")
        return self

    def atoms(self) -> tuple[Hashable, ...]:
        return ("breaker",)

    def halt(self, move: Decimal, at: dt.time) -> Halt | None:
        """Halt for an index move of ``move`` (a fraction, sign ignored) seen at ``at`` IST."""
        size = abs(move)
        hit = [level for level in self.levels if size >= level.trigger]
        if not hit:
            return None
        level = hit[-1]
        window = next(w for w in level.windows if w.before is None or at < w.before)
        return Halt(
            trigger=level.trigger,
            minutes=window.halt_minutes,
            pre_open_minutes=self.pre_open_minutes_after_halt,
        )


class PriceBandsFile(RulesFile):
    fixed_bands: tuple[FixedBandRow, ...]
    dynamic_bands: tuple[DynamicBandRow, ...]
    circuit_breakers: tuple[CircuitBreakerRow, ...]

    def rows(self) -> tuple[DatedRow, ...]:
        return (*self.fixed_bands, *self.dynamic_bands, *self.circuit_breakers)


# --------------------------------------------------------------------------------- lots


class IndexLotRow(DatedRow):
    exchange: Exchange
    underlying: Annotated[str, Field(pattern=r"^[A-Z0-9]+$")]
    cycle: Cycle
    lot: PositiveInt

    @property
    def rule_id(self) -> str:
        return f"LOT/{self.exchange}/{self.underlying}/{self.cycle}/{self.effective_from}"

    def atoms(self) -> tuple[Hashable, ...]:
        return ((self.exchange, self.underlying, self.cycle),)


class ContractValueRow(IdRow):
    min_inr: PositiveInt
    max_inr: PositiveInt

    @model_validator(mode="after")
    def _range(self) -> Self:
        if self.min_inr > self.max_inr:
            raise ValueError("min_inr must not exceed max_inr")
        return self

    def atoms(self) -> tuple[Hashable, ...]:
        return ("contract_value",)


class LotsFile(RulesFile):
    index_lots: tuple[IndexLotRow, ...]
    index_contract_value: tuple[ContractValueRow, ...]

    def rows(self) -> tuple[DatedRow, ...]:
        return (*self.index_lots, *self.index_contract_value)


# ------------------------------------------------------------------------------ margins

UnderlyingKind = Literal["INDEX", "STOCK"]


class ElmRow(IdRow):
    underlying_kind: UnderlyingKind
    condition: Literal["BASE", "SHORT_OPTION_DEEP_OTM", "SHORT_OPTION_LONG_DATED"]
    rate: RateText
    otm_fraction: RateText | None = None
    min_months: PositiveInt | None = None

    @model_validator(mode="after")
    def _condition(self) -> Self:
        if (self.condition == "SHORT_OPTION_DEEP_OTM") != (self.otm_fraction is not None):
            raise ValueError("otm_fraction is set exactly for SHORT_OPTION_DEEP_OTM")
        if (self.condition == "SHORT_OPTION_LONG_DATED") != (self.min_months is not None):
            raise ValueError("min_months is set exactly for SHORT_OPTION_LONG_DATED")
        return self

    def atoms(self) -> tuple[Hashable, ...]:
        return ((self.underlying_kind, self.condition),)


class CalendarSpreadRow(IdRow):
    far_leg_divisor: PositiveInt

    def atoms(self) -> tuple[Hashable, ...]:
        return ("calendar_spread",)


class MarginsFile(RulesFile):
    extreme_loss: tuple[ElmRow, ...]
    calendar_spread: tuple[CalendarSpreadRow, ...]

    def rows(self) -> tuple[DatedRow, ...]:
        return (*self.extreme_loss, *self.calendar_spread)


# ----------------------------------------------------------------------------- measures


class MeasureName(StrEnum):
    ONE_WEEKLY_BENCHMARK = "ONE_WEEKLY_BENCHMARK"
    EXPIRY_DAY_SHORT_OPTION_ELM = "EXPIRY_DAY_SHORT_OPTION_ELM"
    NO_CALENDAR_SPREAD_ON_EXPIRY_DAY = "NO_CALENDAR_SPREAD_ON_EXPIRY_DAY"
    UPFRONT_OPTION_PREMIUM = "UPFRONT_OPTION_PREMIUM"
    INTRADAY_POSITION_LIMIT_MONITORING = "INTRADAY_POSITION_LIMIT_MONITORING"
    FUTEQ_MARKET_WIDE_LIMIT = "FUTEQ_MARKET_WIDE_LIMIT"
    FO_PRE_OPEN_SESSION = "FO_PRE_OPEN_SESSION"


class MeasureRow(DatedRow):
    name: MeasureName
    rate: RateText | None = None
    values: dict[str, str] | None = None

    @property
    def rule_id(self) -> str:
        return f"{self.name}/{self.effective_from}"

    def atoms(self) -> tuple[Hashable, ...]:
        return (self.name,)


class MeasuresFile(RulesFile):
    known_from: dt.date
    measures: tuple[MeasureRow, ...]

    def rows(self) -> tuple[DatedRow, ...]:
        return self.measures

    @model_validator(mode="after")
    def _after_known_from(self) -> Self:
        for row in self.measures:
            if row.effective_from < self.known_from:
                raise ValueError(f"measure {row.rule_id} starts before known_from")
        return self


# ------------------------------------------------------------------------------- limits


class LimitScope(StrEnum):
    INDEX_OPTIONS = "INDEX_OPTIONS"
    INDEX_FUTURES = "INDEX_FUTURES"
    SINGLE_STOCK = "SINGLE_STOCK"


class Entity(StrEnum):
    CLIENT = "CLIENT"
    TM_PROP = "TM_PROP"
    TM_ALL = "TM_ALL"
    FPI_CAT1 = "FPI_CAT1"
    MF = "MF"
    FPI_CAT2 = "FPI_CAT2"
    FPI_CAT2_INDIVIDUAL = "FPI_CAT2_INDIVIDUAL"


class LimitBasis(StrEnum):
    NET_FUTEQ = "NET_FUTEQ"
    GROSS_FUTEQ = "GROSS_FUTEQ"
    FUTURES_OI = "FUTURES_OI"
    MWPL = "MWPL"


class LimitWhen(StrEnum):
    EOD = "EOD"
    INTRADAY = "INTRADAY"


class LimitRow(IdRow):
    scope: LimitScope
    entities: Annotated[tuple[Entity | Literal["ANY"], ...], Field(min_length=1)]
    basis: LimitBasis
    when: LimitWhen
    inr: PositiveInt | None = None
    fraction: RateText | None = None

    @model_validator(mode="after")
    def _value(self) -> Self:
        if self.inr is None and self.fraction is None:
            raise ValueError("a limit needs inr, fraction or both")
        if "ANY" in self.entities and len(self.entities) != 1:
            raise ValueError("ANY stands alone")
        return self

    def applies_to(self, entity: Entity) -> bool:
        return "ANY" in self.entities or entity in self.entities

    def atoms(self) -> tuple[Hashable, ...]:
        entities = tuple(Entity) if "ANY" in self.entities else self.entities
        return tuple((self.scope, entity, self.basis, self.when) for entity in entities)


class MwplRow(IdRow):
    free_float_fraction: RateText
    delivery_value_multiple: PositiveInt
    floor_free_float_fraction: RateText
    recalculated_every_months: PositiveInt

    def atoms(self) -> tuple[Hashable, ...]:
        return ("mwpl",)


class BanRow(IdRow):
    enter_fraction: RateText
    exit_fraction: RateText
    basis: Literal["OI", "FUTEQ_OI"]

    @model_validator(mode="after")
    def _ordered_fractions(self) -> Self:
        if self.exit_fraction >= self.enter_fraction:
            raise ValueError("exit_fraction must be below enter_fraction")
        return self

    def atoms(self) -> tuple[Hashable, ...]:
        return ("ban",)


class ShortSellingRow(IdRow):
    cash_overnight: bool

    def atoms(self) -> tuple[Hashable, ...]:
        return ("short",)


class LimitsFile(RulesFile):
    position_limits: tuple[LimitRow, ...]
    market_wide_limit: tuple[MwplRow, ...]
    ban: tuple[BanRow, ...]
    short_selling: tuple[ShortSellingRow, ...]

    def rows(self) -> tuple[DatedRow, ...]:
        return (*self.position_limits, *self.market_wide_limit, *self.ban, *self.short_selling)
