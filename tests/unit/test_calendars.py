from __future__ import annotations

import csv
import datetime as dt
import shutil
from pathlib import Path

import pytest

from bt.common.calendars import (
    Cycle,
    Evidence,
    ExpiryCalendar,
    ExpiryRulesConfig,
    ExpirySource,
    ObservedExpiries,
    SessionType,
    TradingCalendar,
)
from bt.common.errors import (
    CalendarRangeError,
    ConfigError,
    NoExpiryRuleError,
    NotASessionError,
)
from tests.conftest import CALENDARS_DIR, FIXTURES

D = dt.date


def _known_days() -> list[tuple[dt.date, SessionType, str]]:
    with (FIXTURES / "known_calendar_days.csv").open() as fh:
        return [
            (D.fromisoformat(r["date"]), SessionType(r["expected"]), r["note"])
            for r in csv.DictReader(fh)
        ]


# ------------------------------------------------------------------ trading calendar


@pytest.mark.parametrize(("day", "expected", "note"), _known_days())
def test_known_days_2010_2027(
    nse: TradingCalendar, day: dt.date, expected: SessionType, note: str
) -> None:
    assert nse.session_type(day) is expected, note


def test_fixture_covers_three_full_published_years(nse: TradingCalendar) -> None:
    """Every weekday closure in the seed for 2025 to 2027 is in the published lists."""
    known = {d for d, kind, _ in _known_days() if kind is not SessionType.REGULAR}
    for year in (2025, 2026, 2027):
        day = D(year, 1, 1)
        while day.year == year:
            if day.weekday() < 5 and not nse.is_regular_session(day):
                assert day in known, f"{day} closed in seed but not in the published list"
            day += dt.timedelta(days=1)


def test_weekends_closed_unless_special(nse: TradingCalendar) -> None:
    assert nse.session_type(D(2026, 12, 5)) is SessionType.HOLIDAY_NO_TRADE
    assert nse.session_type(D(2026, 12, 6)) is SessionType.HOLIDAY_NO_TRADE
    assert nse.is_session(D(2026, 2, 1))  # Budget Sunday
    assert not nse.is_regular_session(D(2026, 2, 1))


def test_session_counts_per_year_are_plausible(nse: TradingCalendar) -> None:
    for year in range(2010, 2028):
        n = nse.count_sessions(D(year, 1, 1), D(year, 12, 31))
        assert 242 <= n <= 256, (year, n)


def test_no_silent_extrapolation_outside_coverage(nse: TradingCalendar) -> None:
    for day in (D(2009, 12, 31), D(2028, 1, 1)):
        with pytest.raises(CalendarRangeError):
            nse.session_type(day)
        with pytest.raises(CalendarRangeError):
            nse.is_session(day)
    with pytest.raises(CalendarRangeError):
        nse.next_session(D(2027, 12, 31))
    with pytest.raises(CalendarRangeError):
        nse.previous_session(D(2010, 1, 1))
    with pytest.raises(CalendarRangeError):
        nse.shift(D(2027, 12, 30), 5)
    with pytest.raises(CalendarRangeError):
        nse.shift(D(2010, 1, 4), -1)
    with pytest.raises(CalendarRangeError):
        nse.session_on_or_before(D(2010, 1, 1))  # 1-Jan-2010 itself was a holiday


def test_datetime_is_rejected(nse: TradingCalendar) -> None:
    with pytest.raises(TypeError, match="pass a date"):
        nse.is_session(dt.datetime(2026, 12, 8, tzinfo=dt.UTC))


@pytest.mark.pitfall("P23")
def test_session_arithmetic_around_diwali_2025(nse: TradingCalendar) -> None:
    # Mon 20-Oct regular, Tue 21-Oct Muhurat, Wed 22-Oct holiday, Thu 23-Oct regular.
    assert nse.next_session(D(2025, 10, 20)) == D(2025, 10, 21)
    assert nse.next_session(D(2025, 10, 20), regular_only=True) == D(2025, 10, 23)
    assert nse.previous_session(D(2025, 10, 23)) == D(2025, 10, 21)
    assert nse.previous_session(D(2025, 10, 23), regular_only=True) == D(2025, 10, 20)
    assert nse.shift(D(2025, 10, 20), 2) == D(2025, 10, 23)
    assert nse.shift(D(2025, 10, 20), 1, regular_only=True) == D(2025, 10, 23)
    assert nse.shift(D(2025, 10, 23), -2) == D(2025, 10, 20)
    assert nse.shift(D(2025, 10, 23), 0) == D(2025, 10, 23)
    assert nse.session_on_or_before(D(2025, 10, 22)) == D(2025, 10, 21)
    assert nse.session_on_or_before(D(2025, 10, 22), regular_only=True) == D(2025, 10, 20)
    assert nse.session_on_or_after(D(2025, 10, 22)) == D(2025, 10, 23)
    assert nse.sessions_in_range(D(2025, 10, 18), D(2025, 10, 24)) == (
        D(2025, 10, 20),
        D(2025, 10, 21),
        D(2025, 10, 23),
        D(2025, 10, 24),
    )
    assert nse.count_sessions(D(2025, 10, 18), D(2025, 10, 24), regular_only=True) == 3


@pytest.mark.pitfall("P23", catches=True)
def test_shift_from_non_session_raises(nse: TradingCalendar) -> None:
    with pytest.raises(NotASessionError):
        nse.shift(D(2025, 10, 22), 1)
    with pytest.raises(NotASessionError, match="regular session"):
        nse.shift(D(2025, 10, 21), 1, regular_only=True)


def test_shift_is_invertible(nse: TradingCalendar) -> None:
    start = D(2015, 6, 1)
    for n in (1, 5, 21, 63, 252):
        assert nse.shift(nse.shift(start, n), -n) == start
        assert nse.count_sessions(start, nse.shift(start, n)) == n + 1


def test_day_rows_for_ref_trading_calendar(nse: TradingCalendar) -> None:
    rows = list(nse.days())
    assert len(rows) == (D(2027, 12, 31) - D(2010, 1, 1)).days + 1
    assert rows[0].session_date == D(2010, 1, 1)
    muhurat = nse.day(D(2025, 10, 21))
    assert (muhurat.session_type, muhurat.evidence) == (SessionType.MUHURAT, Evidence.CIRCULAR)
    assert muhurat.is_session
    holiday = nse.day(D(2026, 1, 26))
    assert (holiday.session_type, holiday.evidence, holiday.is_session) == (
        SessionType.HOLIDAY_NO_TRADE,
        Evidence.HOLIDAY_MASTER,
        False,
    )
    assert nse.day(D(2027, 1, 26)).evidence is Evidence.CIRCULAR


def test_bse_alias_and_unknown_exchange() -> None:
    bse = TradingCalendar.from_seed(CALENDARS_DIR, "BSE")
    assert bse.exchange == "BSE"
    assert bse.is_session(D(2026, 12, 8))
    with pytest.raises(ConfigError, match="no calendar seed for exchange 'MCX'"):
        TradingCalendar.from_seed(CALENDARS_DIR, "MCX")


def test_constructor_rejects_inconsistent_seed() -> None:
    lo, hi = D(2026, 1, 1), D(2026, 12, 31)
    with pytest.raises(ValueError, match="weekend"):
        TradingCalendar("NSE", lo, hi, {D(2026, 8, 15): Evidence.HOLIDAY_MASTER}, {})
    with pytest.raises(ValueError, match="outside coverage"):
        TradingCalendar("NSE", lo, hi, {D(2027, 1, 26): Evidence.HOLIDAY_MASTER}, {})
    with pytest.raises(ValueError, match="ordinary weekday"):
        TradingCalendar("NSE", lo, hi, {}, {D(2026, 12, 8): SessionType.SPECIAL})
    with pytest.raises(ValueError, match="MUHURAT or SPECIAL"):
        TradingCalendar("NSE", lo, hi, {}, {D(2026, 12, 5): SessionType.REGULAR})
    with pytest.raises(ValueError, match="coverage_start"):
        TradingCalendar("NSE", hi, lo, {}, {})


def test_bad_seed_files_raise_config_error(tmp_path: Path) -> None:
    shutil.copytree(CALENDARS_DIR, tmp_path / "c")
    seed = tmp_path / "c"
    (seed / "nse_holidays.csv").write_text(
        "holiday_date,evidence,source\n2026-13-01,HOLIDAY_MASTER,x\n"
    )
    with pytest.raises(ConfigError, match=r"nse_holidays\.csv: holiday_date"):
        TradingCalendar.from_seed(seed)
    (seed / "nse_holidays.csv").write_text("holiday_date,evidence,source\n2026-01-26,GUESS,x\n")
    with pytest.raises(ConfigError, match=r"nse_holidays\.csv: evidence"):
        TradingCalendar.from_seed(seed)
    (seed / "nse_holidays.csv").write_text(
        "holiday_date,evidence,source\n2026-08-15,HOLIDAY_MASTER,x\n"
    )
    with pytest.raises(ConfigError, match="weekend"):
        TradingCalendar.from_seed(seed)
    (seed / "nse_holidays.csv").unlink()
    with pytest.raises(ConfigError, match="file not found"):
        TradingCalendar.from_seed(seed)


# -------------------------------------------------------------------- expiry calendar


def _dates(cal: ExpiryCalendar, *args: object, **kw: object) -> list[dt.date]:
    return [e.expiry_date for e in cal.expiries(*args, **kw)]  # type: ignore[arg-type]


def test_nse_thursday_to_tuesday_switch_on_2025_09_01(expiry_calendar: ExpiryCalendar) -> None:
    weekly = _dates(expiry_calendar, "NSE", "NIFTY", D(2025, 8, 1), D(2025, 9, 30), Cycle.WEEKLY)
    assert weekly == [
        D(2025, 8, 7), D(2025, 8, 14), D(2025, 8, 21), D(2025, 8, 28),  # Thursdays
        D(2025, 9, 2), D(2025, 9, 9), D(2025, 9, 16), D(2025, 9, 23), D(2025, 9, 30),  # Tuesdays
    ]  # fmt: skip
    assert all(d.weekday() == 3 for d in weekly[:4])
    assert all(d.weekday() == 1 for d in weekly[4:])
    monthly = _dates(expiry_calendar, "NSE", "NIFTY", D(2025, 7, 1), D(2025, 10, 31), Cycle.MONTHLY)
    assert monthly == [D(2025, 7, 31), D(2025, 8, 28), D(2025, 9, 30), D(2025, 10, 28)]


def test_bse_thursday_from_2025_09_01(expiry_calendar: ExpiryCalendar) -> None:
    weekly = _dates(expiry_calendar, "BSE", "SENSEX", D(2025, 9, 1), D(2025, 9, 30), Cycle.WEEKLY)
    assert weekly == [D(2025, 9, 4), D(2025, 9, 11), D(2025, 9, 18), D(2025, 9, 25)]
    monthly = _dates(expiry_calendar, "BSE", "SENSEX", D(2025, 9, 1), D(2025, 9, 30), Cycle.MONTHLY)
    assert monthly == [D(2025, 9, 25)]
    with pytest.raises(NoExpiryRuleError, match="load observed expiries"):
        expiry_calendar.expiries("BSE", "SENSEX", D(2025, 8, 1), D(2025, 9, 30), Cycle.WEEKLY)


def test_holiday_shifts_expiry_to_previous_regular_session(
    expiry_calendar: ExpiryCalendar,
) -> None:
    # Tue 21-Oct-2025 is Diwali (Muhurat only): weekly expiry moves to Mon 20-Oct.
    oct_weekly = expiry_calendar.expiries(
        "NSE", "NIFTY", D(2025, 10, 15), D(2025, 10, 24), Cycle.WEEKLY
    )
    assert [(e.expiry_date, e.nominal_date) for e in oct_weekly] == [
        (D(2025, 10, 20), D(2025, 10, 21))
    ]
    assert oct_weekly[0].source is ExpirySource.RULE
    assert oct_weekly[0].rule_id == "NSE-NIFTY-W-TUE"
    # 2026 stock monthlies: 31-Mar (Mahavir Jayanti) and 24-Nov (Guru Nanak) shift to Monday.
    stock = _dates(
        expiry_calendar, "NSE", "RELIANCE", D(2026, 1, 1), D(2026, 12, 31), Cycle.MONTHLY
    )
    assert stock == [
        D(2026, 1, 27), D(2026, 2, 24), D(2026, 3, 30), D(2026, 4, 28), D(2026, 5, 26),
        D(2026, 6, 30), D(2026, 7, 28), D(2026, 8, 25), D(2026, 9, 29), D(2026, 10, 27),
        D(2026, 11, 23), D(2026, 12, 29),
    ]  # fmt: skip
    # Thursday era: 29-Jun-2023 (Bakri Id) shifted to Wed 28-Jun.
    assert _dates(
        expiry_calendar, "NSE", "NIFTY", D(2023, 6, 1), D(2023, 6, 30), Cycle.MONTHLY
    ) == [D(2023, 6, 28)]


def test_shifted_expiry_is_found_when_window_ends_before_nominal_date(
    expiry_calendar: ExpiryCalendar,
) -> None:
    assert _dates(
        expiry_calendar, "NSE", "NIFTY", D(2025, 10, 20), D(2025, 10, 20), Cycle.WEEKLY
    ) == [D(2025, 10, 20)]
    assert (
        _dates(expiry_calendar, "NSE", "NIFTY", D(2025, 10, 21), D(2025, 10, 21), Cycle.WEEKLY)
        == []
    )


def test_spec_anchor_dates_nifty_lot_change_2026(expiry_calendar: ExpiryCalendar) -> None:
    """Spec 10 s1.1: first weekly with lot 65 is 2026-01-06, first monthly 2026-01-27."""
    first_weekly = expiry_calendar.next_expiry("NSE", "NIFTY", D(2026, 1, 1), Cycle.WEEKLY)
    first_monthly = expiry_calendar.next_expiry("NSE", "NIFTY", D(2026, 1, 1), Cycle.MONTHLY)
    assert first_weekly.expiry_date == D(2026, 1, 6)
    assert first_monthly.expiry_date == D(2026, 1, 27)


def test_all_cycles_and_products_without_weeklies(expiry_calendar: ExpiryCalendar) -> None:
    both = expiry_calendar.expiries("NSE", "NIFTY", D(2025, 9, 24), D(2025, 9, 30))
    assert [(e.expiry_date, e.cycle) for e in both] == [
        (D(2025, 9, 30), Cycle.MONTHLY),
        (D(2025, 9, 30), Cycle.WEEKLY),
    ]
    # Stocks and Bank Nifty have no weeklies: asking for every cycle returns monthlies only.
    for underlying in ("INFY", "BANKNIFTY"):
        got = expiry_calendar.expiries("NSE", underlying, D(2026, 1, 1), D(2026, 2, 28))
        assert [(e.expiry_date, e.cycle) for e in got] == [
            (D(2026, 1, 27), Cycle.MONTHLY),
            (D(2026, 2, 24), Cycle.MONTHLY),
        ]
    with pytest.raises(NoExpiryRuleError, match="no WEEKLY expiry rule"):
        expiry_calendar.expiries("NSE", "INFY", D(2026, 1, 1), D(2026, 2, 28), Cycle.WEEKLY)


def test_rules_never_extrapolate(expiry_calendar: ExpiryCalendar) -> None:
    # Bank Nifty history before Sep-2025 is not encoded (weekday changed several times).
    with pytest.raises(NoExpiryRuleError, match="load observed expiries"):
        expiry_calendar.expiries("NSE", "BANKNIFTY", D(2024, 1, 1), D(2024, 3, 31), Cycle.MONTHLY)
    with pytest.raises(NoExpiryRuleError, match="unknown exchange"):
        expiry_calendar.expiries("MCX", "GOLD", D(2026, 1, 1), D(2026, 1, 31))
    with pytest.raises(CalendarRangeError):
        expiry_calendar.expiries("NSE", "NIFTY", D(2027, 12, 1), D(2028, 1, 31))
    with pytest.raises(NoExpiryRuleError, match="no MONTHLY expiry"):
        expiry_calendar.next_expiry("NSE", "NIFTY", D(2027, 12, 29), Cycle.MONTHLY)


def test_observed_expiries_override_rules(nse: TradingCalendar) -> None:
    observed = {
        ("NSE", "BANKNIFTY"): ObservedExpiries(
            coverage_start=D(2024, 1, 1),
            coverage_end=D(2025, 9, 15),
            expiries=(
                (D(2024, 1, 25), Cycle.MONTHLY),
                (D(2024, 2, 29), Cycle.MONTHLY),
                (D(2024, 3, 27), Cycle.MONTHLY),  # Wednesday era
                (D(2025, 8, 28), Cycle.MONTHLY),
            ),
        )
    }
    cal = ExpiryCalendar.from_seed(CALENDARS_DIR, observed)
    got = cal.expiries("NSE", "BANKNIFTY", D(2024, 1, 1), D(2024, 3, 31), Cycle.MONTHLY)
    assert [e.expiry_date for e in got] == [D(2024, 1, 25), D(2024, 2, 29), D(2024, 3, 27)]
    assert {e.source for e in got} == {ExpirySource.OBSERVED}
    # Straddling the end of observed coverage: observed first, rules after it.
    mixed = cal.expiries("NSE", "BANKNIFTY", D(2025, 8, 1), D(2025, 10, 31), Cycle.MONTHLY)
    assert [(e.expiry_date, e.source) for e in mixed] == [
        (D(2025, 8, 28), ExpirySource.OBSERVED),
        (D(2025, 9, 30), ExpirySource.RULE),
        (D(2025, 10, 28), ExpirySource.RULE),
    ]
    # Before observed coverage and without a rule: still an error.
    with pytest.raises(NoExpiryRuleError):
        cal.expiries("NSE", "BANKNIFTY", D(2023, 12, 1), D(2024, 1, 31), Cycle.MONTHLY)
    # Observed coverage that does not touch the window leaves rules in charge.
    late = cal.expiries("NSE", "BANKNIFTY", D(2026, 1, 1), D(2026, 1, 31), Cycle.MONTHLY)
    assert [(e.expiry_date, e.source) for e in late] == [(D(2026, 1, 27), ExpirySource.RULE)]


def _rule(**over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "A", "exchange": "NSE", "underlyings": ["NIFTY"], "cycle": "MONTHLY",
        "weekday": "TUE", "valid_from": "2025-09-01", "valid_to": None, "status": "VERIFIED",
    }  # fmt: skip
    return base | over


def test_expiry_rule_validation() -> None:
    def build(*rules: dict[str, object]) -> ExpiryRulesConfig:
        return ExpiryRulesConfig.model_validate_json(
            __import__("json").dumps({"index_underlyings": ["NIFTY"], "rules": list(rules)})
        )

    build(_rule(), _rule(id="B", valid_from="2020-01-01", valid_to="2025-08-31", weekday="THU"))
    with pytest.raises(ValueError, match="overlap in time"):
        build(_rule(), _rule(id="B", valid_from="2026-01-01"))
    with pytest.raises(ValueError, match="rule ids must be unique"):
        build(_rule(), _rule(cycle="WEEKLY"))
    with pytest.raises(ValueError, match="valid_from must not be after valid_to"):
        build(_rule(valid_to="2025-01-01"))
    with pytest.raises(ValueError, match="underlyings must not be empty"):
        build(_rule(underlyings=[]))
