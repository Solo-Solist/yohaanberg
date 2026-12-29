"""Trading calendar and expiry calendar for NSE/BSE.

Trading calendar (spec 02 s5.1 ``ref.trading_calendar``, edge case 12; spec 08 P23):
every date inside the verified coverage window has exactly one ``SessionType``. Dates
outside the window raise ``CalendarRangeError``: the calendar never guesses.

A *trading session* is any day with a bhavcopy: REGULAR, SPECIAL (weekend sessions such
as Budget day) and MUHURAT. Horizons and returns count all of them. A *regular session*
is REGULAR only; expiry shifting and the daily runbook use that.

Expiry calendar (spec 10 s1.1): observed expiries from the contract master win. Dated
weekday rules only project expiries where nothing has been observed.
"""

from __future__ import annotations

import calendar as _cal
import csv
import datetime as dt
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from bt.common.config import ConfigModel, load_yaml_model
from bt.common.errors import (
    CalendarRangeError,
    ConfigError,
    NoExpiryRuleError,
    NotASessionError,
)

_ONE_DAY = dt.timedelta(days=1)


class SessionType(StrEnum):
    REGULAR = "REGULAR"
    MUHURAT = "MUHURAT"
    SPECIAL = "SPECIAL"
    HOLIDAY_NO_TRADE = "HOLIDAY_NO_TRADE"


class Evidence(StrEnum):
    BHAVCOPY_PRESENT = "BHAVCOPY_PRESENT"
    HOLIDAY_MASTER = "HOLIDAY_MASTER"
    CIRCULAR = "CIRCULAR"


TRADING_TYPES: frozenset[SessionType] = frozenset(
    {SessionType.REGULAR, SessionType.MUHURAT, SessionType.SPECIAL}
)


@dataclass(frozen=True, slots=True)
class CalendarDay:
    """One row of ``ref.trading_calendar``."""

    exchange: str
    session_date: dt.date
    session_type: SessionType
    evidence: Evidence

    @property
    def is_session(self) -> bool:
        return self.session_type in TRADING_TYPES


class CalendarSeedConfig(ConfigModel):
    exchange: str
    coverage_start: dt.date
    coverage_end: dt.date
    holidays_file: str
    special_sessions_file: str
    aliases: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.coverage_start > self.coverage_end:
            raise ValueError("coverage_start must not be after coverage_end")
        return self


class TradingCalendar:
    """Immutable day-level trading calendar for one exchange."""

    def __init__(
        self,
        exchange: str,
        coverage_start: dt.date,
        coverage_end: dt.date,
        holidays: Mapping[dt.date, Evidence],
        special_sessions: Mapping[dt.date, SessionType],
    ) -> None:
        if coverage_start > coverage_end:
            raise ValueError("coverage_start must not be after coverage_end")
        for day in holidays:
            if day.weekday() >= 5:
                raise ValueError(f"holiday {day} falls on a weekend; list weekday closures only")
        for day, kind in special_sessions.items():
            if kind not in (SessionType.MUHURAT, SessionType.SPECIAL):
                raise ValueError(f"special session {day} must be MUHURAT or SPECIAL, got {kind}")
            if kind is SessionType.SPECIAL and day.weekday() < 5 and day not in holidays:
                raise ValueError(f"SPECIAL session {day} is an ordinary weekday; remove it")
        for day in (*holidays, *special_sessions):
            if not coverage_start <= day <= coverage_end:
                raise ValueError(f"{day} lies outside coverage {coverage_start}..{coverage_end}")

        self.exchange = exchange
        self.coverage_start = coverage_start
        self.coverage_end = coverage_end
        self._holidays = dict(holidays)
        self._special = dict(special_sessions)

        sessions: list[dt.date] = []
        regular: list[dt.date] = []
        day = coverage_start
        while day <= coverage_end:
            kind = self._classify(day)
            if kind in TRADING_TYPES:
                sessions.append(day)
            if kind is SessionType.REGULAR:
                regular.append(day)
            day += _ONE_DAY
        self._sessions: tuple[dt.date, ...] = tuple(sessions)
        self._regular: tuple[dt.date, ...] = tuple(regular)

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_seed(cls, calendars_dir: Path, exchange: str = "NSE") -> TradingCalendar:
        """Build from ``calendar.yaml`` and the two CSVs next to it."""
        seed = load_yaml_model(calendars_dir / "calendar.yaml", CalendarSeedConfig)
        if exchange != seed.exchange and exchange not in seed.aliases:
            raise ConfigError(f"calendar.yaml: no calendar seed for exchange {exchange!r}")
        holidays = {
            _parse_date(row, "holiday_date", seed.holidays_file): _parse_enum(
                Evidence, row, "evidence", seed.holidays_file
            )
            for row in _read_csv(calendars_dir / seed.holidays_file)
        }
        special = {
            _parse_date(row, "session_date", seed.special_sessions_file): _parse_enum(
                SessionType, row, "session_type", seed.special_sessions_file
            )
            for row in _read_csv(calendars_dir / seed.special_sessions_file)
        }
        try:
            return cls(exchange, seed.coverage_start, seed.coverage_end, holidays, special)
        except ValueError as exc:
            raise ConfigError(f"calendar seed for {exchange}: {exc}") from exc

    # --------------------------------------------------------------------- day level

    def _classify(self, day: dt.date) -> SessionType:
        special = self._special.get(day)
        if special is not None:
            return special
        if day.weekday() >= 5 or day in self._holidays:
            return SessionType.HOLIDAY_NO_TRADE
        return SessionType.REGULAR

    def check_in_coverage(self, day: dt.date) -> None:
        if isinstance(day, dt.datetime):
            raise TypeError("pass a date; convert instants with timeutil.ist_date first")
        if not self.coverage_start <= day <= self.coverage_end:
            raise CalendarRangeError(
                f"{day} is outside {self.exchange} calendar coverage "
                f"{self.coverage_start}..{self.coverage_end}"
            )

    def session_type(self, day: dt.date) -> SessionType:
        self.check_in_coverage(day)
        return self._classify(day)

    def day(self, day: dt.date) -> CalendarDay:
        kind = self.session_type(day)
        if day in self._special:
            evidence = Evidence.CIRCULAR
        else:
            evidence = self._holidays.get(day, Evidence.HOLIDAY_MASTER)
        return CalendarDay(self.exchange, day, kind, evidence)

    def is_session(self, day: dt.date) -> bool:
        """True on any day with trading: REGULAR, SPECIAL or MUHURAT."""
        return self.session_type(day) in TRADING_TYPES

    def is_regular_session(self, day: dt.date) -> bool:
        return self.session_type(day) is SessionType.REGULAR

    def days(self) -> Iterator[CalendarDay]:
        """Every date in coverage, for seeding ``ref.trading_calendar``."""
        day = self.coverage_start
        while day <= self.coverage_end:
            yield self.day(day)
            day += _ONE_DAY

    # ----------------------------------------------------------------- session maths

    def _pool(self, regular_only: bool) -> tuple[dt.date, ...]:
        return self._regular if regular_only else self._sessions

    def sessions_in_range(
        self, start: dt.date, end: dt.date, *, regular_only: bool = False
    ) -> tuple[dt.date, ...]:
        """Sessions with ``start <= d <= end``."""
        self.check_in_coverage(start)
        self.check_in_coverage(end)
        pool = self._pool(regular_only)
        return pool[bisect_left(pool, start) : bisect_right(pool, end)]

    def count_sessions(self, start: dt.date, end: dt.date, *, regular_only: bool = False) -> int:
        return len(self.sessions_in_range(start, end, regular_only=regular_only))

    def session_on_or_before(self, day: dt.date, *, regular_only: bool = False) -> dt.date:
        self.check_in_coverage(day)
        pool = self._pool(regular_only)
        idx = bisect_right(pool, day) - 1
        if idx < 0:
            raise CalendarRangeError(f"no session on or before {day} within coverage")
        return pool[idx]

    def session_on_or_after(self, day: dt.date, *, regular_only: bool = False) -> dt.date:
        self.check_in_coverage(day)
        pool = self._pool(regular_only)
        idx = bisect_left(pool, day)
        if idx >= len(pool):
            raise CalendarRangeError(f"no session on or after {day} within coverage")
        return pool[idx]

    def shift(self, session: dt.date, n: int, *, regular_only: bool = False) -> dt.date:
        """The session ``n`` sessions after (``n`` > 0) or before (``n`` < 0) ``session``.

        ``session`` must itself be a session of the chosen kind: shifting from a holiday
        is ambiguous, so it raises instead of rounding.
        """
        self.check_in_coverage(session)
        pool = self._pool(regular_only)
        idx = bisect_left(pool, session)
        if idx >= len(pool) or pool[idx] != session:
            kind = "regular session" if regular_only else "session"
            raise NotASessionError(f"{session} is not a {kind} on {self.exchange}")
        target = idx + n
        if not 0 <= target < len(pool):
            raise CalendarRangeError(
                f"shifting {session} by {n} sessions leaves coverage "
                f"{self.coverage_start}..{self.coverage_end}"
            )
        return pool[target]

    def next_session(self, day: dt.date, *, regular_only: bool = False) -> dt.date:
        """First session strictly after ``day`` (``day`` need not be a session)."""
        self.check_in_coverage(day)
        pool = self._pool(regular_only)
        idx = bisect_right(pool, day)
        if idx >= len(pool):
            raise CalendarRangeError(f"no session after {day} within coverage")
        return pool[idx]

    def previous_session(self, day: dt.date, *, regular_only: bool = False) -> dt.date:
        """Last session strictly before ``day`` (``day`` need not be a session)."""
        self.check_in_coverage(day)
        pool = self._pool(regular_only)
        idx = bisect_left(pool, day) - 1
        if idx < 0:
            raise CalendarRangeError(f"no session before {day} within coverage")
        return pool[idx]


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except FileNotFoundError as exc:
        raise ConfigError(f"{path.name}: file not found at {path}") from exc


def _parse_date(row: Mapping[str, str], column: str, file: str) -> dt.date:
    try:
        return dt.date.fromisoformat(row[column])
    except (KeyError, ValueError) as exc:
        raise ConfigError(f"{file}: {column}: bad or missing date in row {dict(row)}") from exc


def _parse_enum[E: StrEnum](enum: type[E], row: Mapping[str, str], column: str, file: str) -> E:
    try:
        return enum(row[column])
    except (KeyError, ValueError) as exc:
        raise ConfigError(f"{file}: {column}: bad or missing value in row {dict(row)}") from exc


# ============================================================================ expiries


class Cycle(StrEnum):
    WEEKLY = "WEEKLY"
    MONTHLY = "MONTHLY"


class ExpirySource(StrEnum):
    OBSERVED = "OBSERVED"  # read from the exchange contract master / bhavcopy
    RULE = "RULE"  # projected from a dated weekday rule


_WEEKDAYS: dict[str, int] = {"MON": 0, "TUE": 1, "WED": 2, "THU": 3, "FRI": 4}
STOCK_WILDCARD = "*STOCK"


class ExpiryRule(ConfigModel):
    id: str
    exchange: Literal["NSE", "BSE"]
    underlyings: tuple[str, ...]
    cycle: Cycle
    weekday: Literal["MON", "TUE", "WED", "THU", "FRI"]
    valid_from: dt.date
    valid_to: dt.date | None
    status: Literal["VERIFIED", "SECONDARY", "UNVERIFIED"]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.valid_to is not None and self.valid_from > self.valid_to:
            raise ValueError("valid_from must not be after valid_to")
        if not self.underlyings:
            raise ValueError("underlyings must not be empty")
        return self

    def covers(self, nominal: dt.date) -> bool:
        return self.valid_from <= nominal and (self.valid_to is None or nominal <= self.valid_to)


class ExpiryRulesConfig(ConfigModel):
    index_underlyings: tuple[str, ...]
    rules: tuple[ExpiryRule, ...]

    @model_validator(mode="after")
    def _unique_and_disjoint(self) -> Self:
        ids = [r.id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("rule ids must be unique")
        for i, a in enumerate(self.rules):
            for b in self.rules[i + 1 :]:
                same_key = (
                    a.exchange == b.exchange
                    and a.cycle == b.cycle
                    and set(a.underlyings) & set(b.underlyings)
                )
                a_end = a.valid_to or dt.date.max
                b_end = b.valid_to or dt.date.max
                if same_key and a.valid_from <= b_end and b.valid_from <= a_end:
                    raise ValueError(f"rules {a.id} and {b.id} overlap in time")
        return self


@dataclass(frozen=True, slots=True, order=True)
class Expiry:
    expiry_date: dt.date
    cycle: Cycle
    source: ExpirySource
    nominal_date: dt.date | None = None  # rule date before any holiday shift
    rule_id: str | None = None


@dataclass(frozen=True, slots=True)
class ObservedExpiries:
    """Expiries read from the contract master for one (exchange, underlying).

    Inside ``coverage_start..coverage_end`` they are the only truth; rules are ignored.
    """

    coverage_start: dt.date
    coverage_end: dt.date
    expiries: tuple[tuple[dt.date, Cycle], ...]


class ExpiryCalendar:
    def __init__(
        self,
        trading_calendars: Mapping[str, TradingCalendar],
        rules: ExpiryRulesConfig,
        observed: Mapping[tuple[str, str], ObservedExpiries] | None = None,
    ) -> None:
        self._calendars = dict(trading_calendars)
        self._rules = rules
        self._index = frozenset(rules.index_underlyings)
        self._observed = dict(observed or {})

    @classmethod
    def from_seed(
        cls,
        calendars_dir: Path,
        observed: Mapping[tuple[str, str], ObservedExpiries] | None = None,
    ) -> ExpiryCalendar:
        rules = load_yaml_model(calendars_dir / "expiry_rules.yaml", ExpiryRulesConfig)
        calendars = {ex: TradingCalendar.from_seed(calendars_dir, ex) for ex in ("NSE", "BSE")}
        return cls(calendars, rules, observed)

    @property
    def rules(self) -> tuple[ExpiryRule, ...]:
        """The dated weekday rules, for listings; expiries themselves come from ``expiries``."""
        return self._rules.rules

    def _matching_rules(self, exchange: str, underlying: str, cycle: Cycle) -> list[ExpiryRule]:
        key = underlying if underlying in self._index else STOCK_WILDCARD
        return [
            r
            for r in self._rules.rules
            if r.exchange == exchange and r.cycle is cycle and key in r.underlyings
        ]

    def _adjust(self, exchange: str, nominal: dt.date) -> dt.date:
        cal = self._calendars[exchange]
        return cal.session_on_or_before(nominal, regular_only=True)

    def _from_rules(
        self, exchange: str, underlying: str, cycle: Cycle, start: dt.date, end: dt.date
    ) -> list[Expiry]:
        rules = self._matching_rules(exchange, underlying, cycle)
        out: list[Expiry] = []
        # A shifted expiry can precede its nominal date by a few days, so scan nominal
        # dates slightly past ``end`` and filter on the adjusted date.
        scan_end = min(end + dt.timedelta(days=10), self._calendars[exchange].coverage_end)
        for nominal in _nominal_dates(rules, cycle, start, scan_end):
            rule = next(r for r in rules if r.covers(nominal) and _is_rule_day(r, cycle, nominal))
            adjusted = self._adjust(exchange, nominal)
            if start <= adjusted <= end:
                out.append(Expiry(adjusted, cycle, ExpirySource.RULE, nominal, rule.id))
        return out

    def expiries(
        self,
        exchange: str,
        underlying: str,
        start: dt.date,
        end: dt.date,
        cycle: Cycle | None = None,
    ) -> tuple[Expiry, ...]:
        """Expiries with ``start <= expiry_date <= end``, sorted.

        Raises ``NoExpiryRuleError`` if part of the range is covered neither by observed
        data nor by a dated rule. It never extrapolates a weekday rule backwards.
        With ``cycle=None`` the monthly date appears twice where a weekly series exists,
        once per cycle: the weekly series includes the week of the monthly contract.
        """
        if exchange not in self._calendars:
            raise NoExpiryRuleError(f"unknown exchange {exchange!r}")
        cal = self._calendars[exchange]
        cal.check_in_coverage(start)
        cal.check_in_coverage(end)
        cycles = (cycle,) if cycle is not None else tuple(Cycle)
        obs = self._observed.get((exchange, underlying))
        out: list[Expiry] = []
        for cyc in cycles:
            for seg_start, seg_end, use_observed in _segments(start, end, obs):
                if use_observed:
                    assert obs is not None
                    out.extend(
                        Expiry(d, c, ExpirySource.OBSERVED)
                        for d, c in obs.expiries
                        if c is cyc and seg_start <= d <= seg_end
                    )
                    continue
                optional = cycle is None and cyc is Cycle.WEEKLY
                if self._rules_apply(
                    exchange, underlying, cyc, seg_start, seg_end, optional=optional
                ):
                    out.extend(self._from_rules(exchange, underlying, cyc, seg_start, seg_end))
        return tuple(sorted(out))

    def _rules_apply(
        self,
        exchange: str,
        underlying: str,
        cycle: Cycle,
        start: dt.date,
        end: dt.date,
        *,
        optional: bool,
    ) -> bool:
        """Whether rules may be used for this piece; raise if they must but cannot.

        ``optional`` is set for weeklies when the caller asked for every cycle: most
        underlyings have no weekly contracts, and weeklies start later than monthlies,
        so missing weekly rules are not an error there.
        """
        rules = self._matching_rules(exchange, underlying, cycle)
        if optional:
            return bool(rules)
        if not rules:
            raise NoExpiryRuleError(f"no {cycle} expiry rule for {exchange}:{underlying}")
        first = min(r.valid_from for r in rules)
        last = max((r.valid_to or dt.date.max) for r in rules)
        if start < first or end > last:
            raise NoExpiryRuleError(
                f"{exchange}:{underlying} {cycle} rules cover {first}..{last}, "
                f"requested {start}..{end}; load observed expiries from the contract master"
            )
        return True

    def next_expiry(
        self, exchange: str, underlying: str, on_or_after: dt.date, cycle: Cycle
    ) -> Expiry:
        cal = self._calendars[exchange]
        horizon = min(on_or_after + dt.timedelta(days=45), cal.coverage_end)
        found = self.expiries(exchange, underlying, on_or_after, horizon, cycle)
        if not found:
            raise NoExpiryRuleError(
                f"no {cycle} expiry for {exchange}:{underlying} in {on_or_after}..{horizon}"
            )
        return found[0]


def _segments(
    start: dt.date, end: dt.date, obs: ObservedExpiries | None
) -> list[tuple[dt.date, dt.date, bool]]:
    """Split ``start..end`` into rule-driven and observed-driven pieces."""
    if obs is None or obs.coverage_end < start or obs.coverage_start > end:
        return [(start, end, False)]
    parts: list[tuple[dt.date, dt.date, bool]] = []
    if start < obs.coverage_start:
        parts.append((start, obs.coverage_start - _ONE_DAY, False))
    parts.append((max(start, obs.coverage_start), min(end, obs.coverage_end), True))
    if end > obs.coverage_end:
        parts.append((obs.coverage_end + _ONE_DAY, end, False))
    return parts


def _last_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    day = dt.date(year, month, _cal.monthrange(year, month)[1])
    return day - dt.timedelta(days=(day.weekday() - weekday) % 7)


def _is_rule_day(rule: ExpiryRule, cycle: Cycle, day: dt.date) -> bool:
    weekday = _WEEKDAYS[rule.weekday]
    if day.weekday() != weekday:
        return False
    return cycle is Cycle.WEEKLY or day == _last_weekday_of_month(day.year, day.month, weekday)


def _nominal_dates(
    rules: Sequence[ExpiryRule], cycle: Cycle, start: dt.date, end: dt.date
) -> Iterable[dt.date]:
    day = start
    while day <= end:
        if any(r.covers(day) and _is_rule_day(r, cycle, day) for r in rules):
            yield day
        day += _ONE_DAY
