from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from bt.common.calendars import Cycle
from bt.common.config import load_yaml_model
from bt.common.errors import RuleNotCovered
from bt.common.rules import (
    CONTRACT_MASTER,
    Component,
    Entity,
    LimitBasis,
    LimitScope,
    LimitWhen,
    MarketRules,
    MeasureName,
    Segment,
    Side,
    Status,
    TickKind,
    round_to_tick,
)
from bt.common.rules.registry import FILES
from tests.conftest import CONFIG_DIR

D = dt.date
ONE_DAY = dt.timedelta(days=1)
START, END = D(2010, 1, 1), D(2026, 12, 31)


@pytest.fixture(scope="module")
def rules() -> MarketRules:
    return MarketRules.from_config(CONFIG_DIR)


# ----------------------------------------------------------------------------- loading


def test_config_hash_is_reproducible(rules: MarketRules) -> None:
    assert MarketRules.from_config(CONFIG_DIR).config_hash == rules.config_hash
    assert len(rules.config_hash) == 64


def test_a_missing_file_is_refused() -> None:
    files = {
        name: load_yaml_model(CONFIG_DIR / "market_rules" / f"{name}.yaml", model)
        for name, model in FILES.items()
    }
    del files["ticks"]
    with pytest.raises(ValueError, match="ticks"):
        MarketRules(files)
    files["ticks"] = files["lots"]
    with pytest.raises(TypeError, match="TicksFile"):
        MarketRules(files)


# ----------------------------------------------------------------------------- charges


def test_nse_charges_are_complete_on_every_change_date(rules: MarketRules) -> None:
    """No date from 2010 on leaves an NSE trade without a rule for some component."""
    days = {START, END}
    for day in rules.change_dates(START, END):
        days.update({day, day - ONE_DAY})
    traded = (Segment.EQ_DELIVERY, Segment.EQ_INTRADAY, Segment.FUT, Segment.OPT)
    for day in sorted(d for d in days if d >= START):
        schedule = rules.charges_schedule(day)
        for segment in (*traded, Segment.OPT_EXERCISE):
            for side in Side:
                lines = schedule.lines("NSE", segment, side)
                assert all(Decimal(0) <= line.rate < Decimal("0.002") for line in lines)
                if segment in traded:
                    present = {line.component for line in lines}
                    assert {Component.EXCHANGE_TXN, Component.IPFT, Component.SEBI_FEE} <= present
        assert schedule.tax_rate("BROKERAGE") > 0


@pytest.mark.pitfall("P17", catches=True)
def test_a_side_without_a_charge_is_zero_but_a_missing_rule_is_an_error(
    rules: MarketRules,
) -> None:
    schedule = rules.charges_schedule(D(2015, 6, 1))
    assert schedule.rate("NSE", Segment.FUT, Side.BUY, Component.STT) == 0
    assert schedule.rate("NSE", Segment.OPT_EXERCISE, Side.SELL, Component.STT) == 0
    # Exercise carries STT only; the other components are listed as not charged.
    exercise = schedule.lines("NSE", Segment.OPT_EXERCISE, Side.BUY)
    assert [line.component for line in exercise] == [Component.STT]
    # Physical settlement did not exist yet.
    with pytest.raises(RuleNotCovered, match="STT rule for NSE DERIV_PHYSICAL on 2015-06-01"):
        schedule.lines("NSE", Segment.DERIV_PHYSICAL, Side.BUY)
    with pytest.raises(RuleNotCovered, match="no charge rule covers 2009-12-31"):
        rules.charges_schedule(D(2009, 12, 31))


@pytest.mark.pitfall("P15")
def test_exercise_stt_moved_from_settlement_value_to_intrinsic_value(rules: MarketRules) -> None:
    def base(day: dt.date) -> str:
        (line,) = rules.charges_schedule(day).lines("NSE", Segment.OPT_EXERCISE, Side.BUY)
        return line.base

    assert base(D(2019, 8, 31)) == "SETTLEMENT_VALUE"
    assert base(D(2019, 9, 2)) == "INTRINSIC_VALUE"


def test_service_tax_before_gst(rules: MarketRules) -> None:
    assert rules.charges_schedule(D(2017, 6, 30)).tax_rate("BROKERAGE") == Decimal("0.15")
    assert rules.charges_schedule(D(2017, 7, 3)).tax_rate("BROKERAGE") == Decimal("0.18")


def test_physical_delivery_charges(rules: MarketRules) -> None:
    lines = rules.charges_schedule(D(2021, 1, 28)).lines("NSE", Segment.DERIV_PHYSICAL, Side.BUY)
    rates = {line.component: line.rate for line in lines}
    assert rates == {Component.STT: Decimal("0.001"), Component.STAMP_DUTY: Decimal("0.00015")}
    assert {line.base for line in lines} == {"SETTLEMENT_VALUE"}


# -------------------------------------------------------------------------- settlement


@pytest.mark.pitfall("P15")
def test_stock_derivatives_became_physically_settled_in_steps(rules: MarketRules) -> None:
    assert rules.is_physically_settled("STOCK", D(2018, 6, 28)).value is False
    unknown = rules.is_physically_settled("STOCK", D(2019, 1, 31))
    assert (unknown.value, unknown.approximate) == (False, True)
    first = D(2019, 4, 25)
    assert rules.is_physically_settled("STOCK", D(2019, 3, 28), physical_from=first).value is False
    known = rules.is_physically_settled("STOCK", D(2019, 4, 25), physical_from=first)
    assert (known.value, known.approximate) == (True, False)
    everything = rules.is_physically_settled("STOCK", D(2019, 10, 31))
    assert (everything.value, everything.approximate) == (True, False)
    assert rules.is_physically_settled("INDEX", D(2019, 10, 31)).value is False


def test_settlement_before_the_first_rule_is_an_error(rules: MarketRules) -> None:
    with pytest.raises(RuleNotCovered, match="CASH settlement cycle"):
        rules.settlement_cycle("CASH", D(2009, 12, 31))
    with pytest.raises(RuleNotCovered, match="DERIV_DELIVERY"):
        rules.settlement_cycle("DERIV_DELIVERY", D(2018, 7, 25))


# ------------------------------------------------------------------------------- ticks


def test_tick_size_history_of_shares_and_stock_futures(rules: MarketRules) -> None:
    low, high = Decimal("120"), Decimal("900")
    # One tick for every price until 2024-06-09: no reference price needed.
    assert rules.tick_size(TickKind.CASH, D(2024, 6, 7)).value == Decimal("0.05")
    assert rules.tick_regime(TickKind.CASH, D(2024, 6, 7)).reference == "NONE"
    # Shares below Rs 250 from 2024-06-10; their futures a month later.
    assert rules.tick_size(TickKind.CASH, D(2024, 6, 10), low).value == Decimal("0.01")
    assert rules.tick_size(TickKind.CASH, D(2024, 6, 10), high).value == Decimal("0.05")
    assert rules.tick_size(TickKind.STOCK_FUT, D(2024, 7, 5), low).value == Decimal("0.05")
    assert rules.tick_size(TickKind.STOCK_FUT, D(2024, 7, 8), low).value == Decimal("0.01")
    # Price slabs from 2025-04-15.
    assert rules.tick_size(TickKind.CASH, D(2025, 4, 14), Decimal("6000")).value == Decimal("0.05")
    slabs = {
        "249.99": "0.01",
        "250": "0.05",
        "1000": "0.05",
        "1000.01": "0.10",
        "5000": "0.10",
        "5000.01": "0.50",
        "10000": "0.50",
        "10000.01": "1.00",
        "20000": "1.00",
        "20000.01": "5.00",
        "150000": "5.00",
    }
    for price, tick in slabs.items():
        got = rules.tick_size(TickKind.CASH, D(2025, 4, 15), Decimal(price))
        assert got.value == Decimal(tick), price
        assert got.status is Status.VERIFIED
    assert rules.tick_size(TickKind.INDEX_FUT, D(2025, 4, 14)).value == Decimal("0.05")
    index = {"15000": "0.05", "15000.05": "0.10", "30000": "0.10", "30000.05": "0.20"}
    for level, tick in index.items():
        assert rules.tick_size(TickKind.INDEX_FUT, D(2025, 4, 15), Decimal(level)).value == (
            Decimal(tick)
        )
    assert rules.tick_size(TickKind.ETF, D(2020, 1, 1)).value == Decimal("0.01")


def test_tick_that_depends_on_price_needs_the_price(rules: MarketRules) -> None:
    assert rules.tick_regime(TickKind.CASH, D(2025, 6, 2)).reference == "PREV_MONTH_LAST_CLOSE"
    with pytest.raises(RuleNotCovered, match="pass reference_price"):
        rules.tick_size(TickKind.CASH, D(2025, 6, 2))
    with pytest.raises(ValueError, match="positive"):
        rules.tick_size(TickKind.CASH, D(2025, 6, 2), Decimal(0))
    with pytest.raises(RuleNotCovered):
        rules.tick_size(TickKind.CASH, D(2009, 12, 31))


def test_round_to_tick() -> None:
    tick = Decimal("0.05")
    assert round_to_tick(Decimal("101.23"), tick, "DOWN") == Decimal("101.20")
    assert round_to_tick(Decimal("101.23"), tick, "UP") == Decimal("101.25")
    assert round_to_tick(Decimal("101.22"), tick, "NEAREST") == Decimal("101.20")
    assert round_to_tick(Decimal("101.20"), tick, "UP") == Decimal("101.20")
    assert round_to_tick(Decimal("23456.7"), Decimal("5.00"), "DOWN") == Decimal("23455.00")
    with pytest.raises(ValueError, match="positive"):
        round_to_tick(Decimal(1), Decimal(0), "UP")


# ------------------------------------------------------------------------- price bands


def test_fixed_band_prices_stay_inside_the_band(rules: MarketRules) -> None:
    band = rules.price_band(
        Decimal("123.45"),
        D(2021, 3, 1),
        has_derivatives=False,
        band=Decimal("0.05"),
        tick=Decimal("0.05"),
    )
    assert band is not None
    # 123.45 x 0.95 = 117.2775 -> up to 117.30; 123.45 x 1.05 = 129.6225 -> down to 129.60
    assert band.value == (Decimal("117.30"), Decimal("129.60"))
    assert band.status is Status.UNVERIFIED


def test_share_with_derivatives_has_no_fixed_band(rules: MarketRules) -> None:
    kwargs = {"has_derivatives": True, "band": None, "tick": Decimal("0.05")}
    assert rules.price_band(Decimal("500"), D(2021, 3, 1), **kwargs) is None  # type: ignore[arg-type]


def test_band_must_come_from_the_band_file(rules: MarketRules) -> None:
    tick = Decimal("0.05")
    with pytest.raises(RuleNotCovered, match="band file"):
        rules.price_band(Decimal("50"), D(2021, 3, 1), has_derivatives=False, band=None, tick=tick)
    with pytest.raises(RuleNotCovered, match="not a band size"):
        rules.price_band(
            Decimal("50"), D(2021, 3, 1), has_derivatives=False, band=Decimal("0.15"), tick=tick
        )
    with pytest.raises(ValueError, match="positive"):
        rules.price_band(
            Decimal("0"), D(2021, 3, 1), has_derivatives=False, band=Decimal("0.2"), tick=tick
        )


def test_dynamic_band_widening_by_regime(rules: MarketRules) -> None:
    old = rules.dynamic_band(D(2024, 5, 31))
    assert (old.min_trades, old.min_accounts, old.min_members) == (25, 5, None)
    assert [old.range_after(n) for n in range(4)] == [
        Decimal("0.10"),
        Decimal("0.15"),
        Decimal("0.20"),
        Decimal("0.25"),
    ]
    june = rules.dynamic_band(D(2024, 6, 3))
    assert (june.min_trades, june.min_accounts, june.min_members) == (50, 10, 3)
    august = rules.dynamic_band(D(2024, 8, 19))
    assert [str(august.range_after(n)) for n in range(7)] == [
        "0.10",
        "0.15",
        "0.20",
        "0.23",
        "0.26",
        "0.28",
        "0.30",
    ]
    assert august.sliding is False
    assert rules.dynamic_band(D(2024, 10, 21)).sliding is True
    with pytest.raises(ValueError, match="negative"):
        august.range_after(-1)


HALTS = [
    # move, time, (trigger, minutes) or None; minutes None = rest of the day
    ("0.0999", "10:00", None),
    ("0.10", "12:59", ("0.10", 45)),
    ("-0.10", "13:00", ("0.10", 15)),
    ("0.12", "14:29", ("0.10", 15)),
    ("0.10", "14:30", ("0.10", 0)),
    ("0.15", "12:00", ("0.15", 105)),
    ("-0.16", "13:30", ("0.15", 45)),
    ("0.15", "14:00", ("0.15", None)),
    ("0.20", "09:30", ("0.20", None)),
    ("-0.25", "15:00", ("0.20", None)),
]


@pytest.mark.parametrize(("move", "at", "expected"), HALTS)
def test_market_wide_circuit_breaker(
    rules: MarketRules, move: str, at: str, expected: tuple[str, int | None] | None
) -> None:
    halt = rules.circuit_breaker(D(2020, 3, 23)).halt(Decimal(move), dt.time.fromisoformat(at))
    if expected is None:
        assert halt is None
        return
    assert halt is not None
    assert (halt.trigger, halt.minutes) == (Decimal(expected[0]), expected[1])
    assert halt.pre_open_minutes == 15


def test_circuit_breaker_before_its_table_is_an_error(rules: MarketRules) -> None:
    with pytest.raises(RuleNotCovered, match="circuit breaker"):
        rules.circuit_breaker(D(2012, 1, 2))


# -------------------------------------------------------------------------------- lots


class _Master:
    def lot_size(self, exchange: str, underlying: str, expiry: dt.date, day: dt.date) -> int | None:
        if underlying == "RELIANCE":
            return 250 if day < D(2025, 1, 1) else 500
        return None


def test_contract_master_wins_and_projection_fills_in() -> None:
    rules = MarketRules.from_config(CONFIG_DIR, contract_terms=_Master())
    seen = rules.lot_size("NSE", "RELIANCE", D(2025, 1, 30), Cycle.MONTHLY, D(2024, 12, 2))
    assert (seen.value, seen.rule_id, seen.status) == (250, CONTRACT_MASTER, Status.VERIFIED)
    assert rules.lot_size(
        "NSE", "RELIANCE", D(2025, 1, 30), Cycle.MONTHLY, D(2025, 1, 2)
    ).value == (500)
    projected = rules.lot_size("NSE", "NIFTY", D(2026, 6, 30), Cycle.MONTHLY, D(2026, 6, 1))
    assert (projected.value, projected.status) == (65, Status.SECONDARY)


@pytest.mark.pitfall("P14", catches=True)
def test_lot_without_a_rule_is_an_error(rules: MarketRules) -> None:
    with pytest.raises(RuleNotCovered, match="load the contract master"):
        rules.lot_size("NSE", "RELIANCE", D(2026, 6, 30), Cycle.MONTHLY, D(2026, 6, 1))
    with pytest.raises(RuleNotCovered, match="NIFTY MONTHLY lot"):
        rules.lot_size("NSE", "NIFTY", D(2021, 6, 24), Cycle.MONTHLY, D(2021, 6, 1))
    # Bank Nifty between the two listed revisions is not listed.
    with pytest.raises(RuleNotCovered):
        rules.lot_size("NSE", "BANKNIFTY", D(2025, 6, 24), Cycle.MONTHLY, D(2025, 6, 2))


# ---------------------------------------------------------------------------- expiries


def test_expiry_dates_come_from_the_expiry_calendar(rules: MarketRules) -> None:
    thursdays = rules.expiry_dates("NSE", "NIFTY", D(2025, 8, 1), D(2025, 8, 31), Cycle.MONTHLY)
    tuesdays = rules.expiry_dates("NSE", "NIFTY", D(2025, 9, 1), D(2025, 9, 30), Cycle.MONTHLY)
    assert [e.expiry_date for e in thursdays] == [D(2025, 8, 28)]
    assert [e.expiry_date for e in tuesdays] == [D(2025, 9, 30)]
    assert D(2025, 9, 1) in rules.change_dates(D(2025, 1, 1), D(2025, 12, 31))


def test_expiries_without_a_calendar_are_an_error() -> None:
    files = {
        name: load_yaml_model(CONFIG_DIR / "market_rules" / f"{name}.yaml", model)
        for name, model in FILES.items()
    }
    bare = MarketRules(files)
    with pytest.raises(RuleNotCovered, match="expiry calendar"):
        bare.expiry_dates("NSE", "NIFTY", D(2025, 9, 1), D(2025, 9, 30))
    assert all(ref.file != "expiry_rules" for ref in bare.in_force(D(2025, 9, 1)))


# ------------------------------------------------------------- measures, margins, limits


def test_measures_are_not_known_before_the_registry_starts(rules: MarketRules) -> None:
    assert rules.measure(MeasureName.FO_PRE_OPEN_SESSION, D(2010, 1, 1)) is None
    assert rules.measure(MeasureName.FO_PRE_OPEN_SESSION, D(2025, 12, 8)) is not None
    with pytest.raises(RuleNotCovered, match="not known before"):
        rules.measure(MeasureName.FO_PRE_OPEN_SESSION, D(2009, 12, 31))


@pytest.mark.pitfall("P13", catches=True)
def test_margin_rates_before_2020_06_01_are_an_error(rules: MarketRules) -> None:
    assert rules.extreme_loss_rate("INDEX", D(2020, 6, 1)).status is Status.VERIFIED
    with pytest.raises(RuleNotCovered, match="INDEX ELM"):
        rules.extreme_loss_rate("INDEX", D(2020, 5, 29))
    with pytest.raises(RuleNotCovered, match="calendar spread"):
        rules.calendar_spread_divisor(D(2020, 5, 29))


def test_position_limits_before_the_2025_framework_are_an_error(rules: MarketRules) -> None:
    with pytest.raises(RuleNotCovered, match="SINGLE_STOCK MWPL EOD limit for CLIENT"):
        rules.position_limit(
            LimitScope.SINGLE_STOCK,
            Entity.CLIENT,
            LimitBasis.MWPL,
            D(2025, 9, 30),
            basis_value=Decimal(1),
        )
    with pytest.raises(RuleNotCovered, match="pass basis_value"):
        rules.position_limit(
            LimitScope.SINGLE_STOCK, Entity.CLIENT, LimitBasis.MWPL, D(2025, 10, 1)
        )
    with pytest.raises(RuleNotCovered):
        rules.position_limit(
            LimitScope.INDEX_OPTIONS,
            Entity.CLIENT,
            LimitBasis.NET_FUTEQ,
            D(2025, 9, 30),
            when=LimitWhen.INTRADAY,
        )


def test_market_wide_limit_formula(rules: MarketRules) -> None:
    day = D(2025, 10, 1)
    free_float = Decimal(1_000_000)

    def mwpl(delivery: int) -> Decimal:
        return rules.market_wide_limit(free_float, Decimal(delivery), day).value

    assert mwpl(10_000) == 150_000  # 65 x 10,000 = 650,000 is above 15% of free float
    assert mwpl(2_000) == 130_000  # 65 x 2,000 lies between the floor and the cap
    assert mwpl(1_000) == 100_000  # floor: 10% of free float
    with pytest.raises(RuleNotCovered):
        rules.market_wide_limit(free_float, Decimal(1), D(2025, 9, 30))


def test_ban_rule_basis_changes_in_october_2025(rules: MarketRules) -> None:
    assert rules.ban_rule(D(2025, 9, 30)).basis == "OI"
    assert rules.ban_rule(D(2025, 10, 1)).basis == "FUTEQ_OI"


@pytest.mark.pitfall("P18")
def test_no_overnight_short_in_shares(rules: MarketRules) -> None:
    answer = rules.short_allowed_overnight(D(2026, 12, 8))
    assert (answer.value, answer.status) == (False, Status.ASSUMPTION)


def test_weekly_benchmark_for_an_unlisted_exchange_is_an_error(rules: MarketRules) -> None:
    with pytest.raises(RuleNotCovered, match="MSE"):
        rules.weekly_benchmark("MSE", D(2025, 1, 2))


# ---------------------------------------------------------------------------- listings


def test_in_force_lists_rules_with_their_documents(rules: MarketRules) -> None:
    refs = rules.in_force(D(2026, 4, 1))
    by_id = {ref.rule_id: ref for ref in refs}
    stt = by_id["STT/ALL/FUT/SELL/2026-04-01"]
    assert (stt.file, stt.status) == ("charges", Status.VERIFIED)
    assert stt.source == "https://nsearchives.nseindia.com/content/circulars/FATAX73524.pdf"
    assert "STT/ALL/FUT/SELL/2024-10-01" not in by_id
    assert by_id["NSE-NIFTY-W-TUE"].file == "expiry_rules"
    assert len(by_id) == len(refs)  # ids are unique across files
    with pytest.raises(ValueError, match="end must not be before start"):
        rules.in_force(D(2026, 4, 1), D(2026, 3, 1))


def test_not_verified_names_every_rule_a_backtest_leans_on(rules: MarketRules) -> None:
    weak = rules.not_verified(D(2015, 1, 1), D(2016, 12, 31))
    assert weak
    assert all(ref.status is not Status.VERIFIED for ref in weak)
    ids = {ref.rule_id for ref in weak}
    assert "STAMP_DUTY/ALL/EQ_DELIVERY/BOTH/2010-01-01" in ids  # state stamp duty stand-in
    assert "SERVICE_TAX/2015-06-01" in ids
    # A rule that starts after the period is not listed.
    listed = {ref.rule_id for ref in rules.in_force(D(2015, 1, 1), D(2016, 12, 31))}
    assert "STT/ALL/FUT/SELL/2026-04-01" not in listed
    assert "STT/ALL/OPT/SELL/2016-06-01" in listed
