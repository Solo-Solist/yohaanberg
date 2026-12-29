"""P2-01 acceptance: the rules in force on the five dates of the build plan.

Expected values are typed here by hand, in the units the source documents print
(per cent, rupees per lakh, rupees per crore), not copied from the config files.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from bt.common.calendars import Cycle, TradingCalendar
from bt.common.errors import RuleNotCovered
from bt.common.rules import (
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
)
from tests.conftest import CONFIG_DIR

D = dt.date
FIXTURE_DATES = (D(2022, 2, 25), D(2023, 1, 27), D(2024, 10, 1), D(2024, 11, 20), D(2026, 4, 1))
ONE_DAY = dt.timedelta(days=1)


def pct(text: str) -> Decimal:
    return Decimal(text) / 100


def per_lakh(text: str) -> Decimal:
    return Decimal(text) / 100_000


def per_crore(text: str) -> Decimal:
    return Decimal(text) / 10_000_000


def crore(n: int) -> Decimal:
    return Decimal(n) * 10_000_000


@pytest.fixture(scope="module")
def rules() -> MarketRules:
    return MarketRules.from_config(CONFIG_DIR)


def rate(rules: MarketRules, day: dt.date, segment: Segment, side: Side, c: Component) -> Decimal:
    return rules.charges_schedule(day).rate("NSE", segment, side, c)


@pytest.mark.parametrize("day", FIXTURE_DATES)
def test_each_fixture_date_is_a_rule_change(rules: MarketRules, day: dt.date) -> None:
    assert day in rules.change_dates(D(2010, 1, 1), D(2026, 12, 31))
    assert rules.snapshot_hash(day) != rules.snapshot_hash(day - ONE_DAY)
    assert rules.snapshot_hash(day) == rules.snapshot_hash(day)


def test_snapshot_is_stable_between_changes(rules: MarketRules) -> None:
    assert rules.change_dates(D(2023, 5, 1), D(2023, 12, 31)) == ()
    assert rules.snapshot_hash(D(2023, 5, 1)) == rules.snapshot_hash(D(2023, 12, 29))


# ---------------------------------------------------------------- 2022-02-25: T+1 begins


def test_2022_02_25_first_batch_moves_to_t1(rules: MarketRules) -> None:
    before = rules.settlement_cycle("CASH", D(2022, 2, 24))
    assert (before.value, before.approximate) == (2, False)

    # Without the security's own date the answer is the old cycle, flagged.
    unknown = rules.settlement_cycle("CASH", D(2022, 2, 25))
    assert (unknown.value, unknown.approximate) == (2, True)

    first_batch = rules.settlement_cycle("CASH", D(2022, 2, 25), t1_from=D(2022, 2, 25))
    assert (first_batch.value, first_batch.approximate, first_batch.status) == (
        1,
        False,
        Status.VERIFIED,
    )
    later_batch = D(2022, 3, 25)
    assert rules.settlement_cycle("CASH", D(2022, 2, 25), t1_from=later_batch).value == 2
    assert rules.settlement_cycle("CASH", D(2022, 3, 24), t1_from=later_batch).value == 2
    assert rules.settlement_cycle("CASH", D(2022, 3, 25), t1_from=later_batch).value == 1


def test_2022_02_25_charges(rules: MarketRules) -> None:
    day = D(2022, 2, 25)
    assert rate(rules, day, Segment.EQ_DELIVERY, Side.BUY, Component.STT) == pct("0.1")
    assert rate(rules, day, Segment.EQ_DELIVERY, Side.SELL, Component.STT) == pct("0.1")
    assert rate(rules, day, Segment.EQ_INTRADAY, Side.BUY, Component.STT) == 0
    assert rate(rules, day, Segment.EQ_INTRADAY, Side.SELL, Component.STT) == pct("0.025")
    assert rate(rules, day, Segment.EQ_DELIVERY, Side.BUY, Component.EXCHANGE_TXN) == per_lakh(
        "3.45"
    )
    assert rate(rules, day, Segment.EQ_DELIVERY, Side.BUY, Component.STAMP_DUTY) == pct("0.015")
    assert rate(rules, day, Segment.EQ_DELIVERY, Side.SELL, Component.STAMP_DUTY) == 0
    assert rate(rules, day, Segment.EQ_DELIVERY, Side.SELL, Component.SEBI_FEE) == per_crore("10")
    schedule = rules.charges_schedule(day)
    assert schedule.tax_rate("BROKERAGE") == pct("18")
    assert schedule.tax_rate(Component.EXCHANGE_TXN) == pct("18")
    assert schedule.tax_rate(Component.STT) == 0
    assert schedule.tax_rate(Component.STAMP_DUTY) == 0


# ------------------------------------------------------- 2023-01-27: T+1 for everything


@pytest.mark.pitfall("P12")
def test_2023_01_27_everything_settles_t1(rules: MarketRules, nse: TradingCalendar) -> None:
    last_t2 = rules.settlement_cycle("CASH", D(2023, 1, 25))
    assert (last_t2.value, last_t2.approximate) == (2, True)
    assert rules.settlement_cycle("CASH", D(2023, 1, 25), t1_from=D(2022, 2, 25)).value == 1

    first = rules.settlement_cycle("CASH", D(2023, 1, 27))
    assert (first.value, first.approximate, first.status) == (1, False, Status.VERIFIED)
    # The security's own date no longer matters.
    assert rules.settlement_cycle("CASH", D(2023, 1, 27), t1_from=D(2023, 6, 1)).value == 1

    # 2023-01-26 was a holiday: Wednesday's T+2 trades and Friday's T+1 trades both
    # settled on Monday 2023-01-30.
    assert not nse.is_session(D(2023, 1, 26))
    assert nse.shift(D(2023, 1, 25), last_t2.value) == D(2023, 1, 30)
    assert nse.shift(D(2023, 1, 27), first.value) == D(2023, 1, 30)


def test_2023_01_27_derivatives(rules: MarketRules) -> None:
    assert rules.settlement_cycle("DERIV_CASH", D(2023, 1, 27)).value == 1
    assert rules.settlement_cycle("DERIV_DELIVERY", D(2023, 1, 25)).value == 2
    after = rules.settlement_cycle("DERIV_DELIVERY", D(2023, 1, 27))
    assert (after.value, after.status) == (1, Status.UNVERIFIED)
    # STT was still at the pre-April-2023 rates.
    assert rate(rules, D(2023, 1, 27), Segment.FUT, Side.SELL, Component.STT) == pct("0.01")
    assert rate(rules, D(2023, 1, 27), Segment.OPT, Side.SELL, Component.STT) == pct("0.05")


# --------------------------------------------- 2024-10-01: STT and exchange charges move

STT_OCT_2024 = [
    # segment, side, day before, on the day
    (Segment.FUT, Side.SELL, "0.0125", "0.02"),
    (Segment.FUT, Side.BUY, "0", "0"),
    (Segment.OPT, Side.SELL, "0.0625", "0.1"),
    (Segment.OPT, Side.BUY, "0", "0"),
    (Segment.OPT_EXERCISE, Side.BUY, "0.125", "0.125"),
    (Segment.EQ_DELIVERY, Side.BUY, "0.1", "0.1"),
    (Segment.EQ_INTRADAY, Side.SELL, "0.025", "0.025"),
]


@pytest.mark.parametrize(("segment", "side", "before", "after"), STT_OCT_2024)
@pytest.mark.pitfall("P17")
def test_2024_10_01_stt(
    rules: MarketRules, segment: Segment, side: Side, before: str, after: str
) -> None:
    assert rate(rules, D(2024, 9, 30), segment, side, Component.STT) == pct(before)
    assert rate(rules, D(2024, 10, 1), segment, side, Component.STT) == pct(after)


TXN_OCT_2024 = [
    (Segment.EQ_DELIVERY, "3.25", "2.97"),
    (Segment.EQ_INTRADAY, "3.25", "2.97"),
    (Segment.FUT, "1.90", "1.73"),
    (Segment.OPT, "50", "35.03"),
]


@pytest.mark.parametrize(("segment", "before", "after"), TXN_OCT_2024)
def test_2024_10_01_nse_transaction_charges(
    rules: MarketRules, segment: Segment, before: str, after: str
) -> None:
    for side in Side:
        assert rate(rules, D(2024, 9, 30), segment, side, Component.EXCHANGE_TXN) == per_lakh(
            before
        )
        assert rate(rules, D(2024, 10, 1), segment, side, Component.EXCHANGE_TXN) == per_lakh(after)


def test_2024_10_01_other_charges_and_statuses(rules: MarketRules) -> None:
    day = D(2024, 10, 1)
    assert rate(rules, day, Segment.FUT, Side.BUY, Component.IPFT) == per_crore("10")
    assert rate(rules, day, Segment.OPT, Side.BUY, Component.IPFT) == per_crore("50")
    assert rate(rules, day, Segment.FUT, Side.BUY, Component.SEBI_FEE) == per_crore("10")
    assert rate(rules, day, Segment.FUT, Side.BUY, Component.STAMP_DUTY) == pct("0.002")
    assert rate(rules, day, Segment.OPT, Side.BUY, Component.STAMP_DUTY) == pct("0.003")
    assert rate(rules, day, Segment.OPT, Side.SELL, Component.STAMP_DUTY) == 0
    lines = rules.charges_schedule(day).lines("NSE", Segment.FUT, Side.SELL)
    by_component = {line.component: line for line in lines}
    assert by_component[Component.STT].status is Status.VERIFIED
    assert by_component[Component.EXCHANGE_TXN].status is Status.VERIFIED
    assert Component.STAMP_DUTY not in by_component  # buyer only


def test_2024_10_01_bse_schedule_starts(rules: MarketRules) -> None:
    schedule = rules.charges_schedule(D(2024, 10, 1))
    assert schedule.rate("BSE", Segment.EQ_DELIVERY, Side.BUY, Component.EXCHANGE_TXN) == (
        per_lakh("3.75")
    )
    assert schedule.rate("BSE", Segment.OPT, Side.SELL, Component.EXCHANGE_TXN) == per_lakh("32.5")
    assert schedule.rate("BSE", Segment.OPT, Side.SELL, Component.STT) == pct("0.1")
    # Nothing was researched for BSE before this date: an error, not a zero.
    with pytest.raises(RuleNotCovered, match="EXCHANGE_TXN rule for BSE"):
        rules.charges_schedule(D(2024, 9, 30)).lines("BSE", Segment.EQ_DELIVERY, Side.BUY)


def test_2024_10_01_hand_computed_futures_sale(rules: MarketRules) -> None:
    """Sell one Nifty futures lot of 25 at 25,000 on NSE: turnover Rs 6,25,000."""
    turnover = Decimal(25 * 25_000)
    schedule = rules.charges_schedule(D(2024, 10, 1))
    lines = schedule.lines("NSE", Segment.FUT, Side.SELL)
    amounts = {line.component: line.rate * turnover for line in lines}
    assert amounts == {
        Component.STT: Decimal("125"),  # 0.02%
        Component.EXCHANGE_TXN: Decimal("10.8125"),  # Rs 1.73 per lakh
        Component.IPFT: Decimal("0.625"),  # Rs 10 per crore
        Component.SEBI_FEE: Decimal("0.625"),  # Rs 10 per crore
    }
    gst = sum(amount * schedule.tax_rate(component) for component, amount in amounts.items())
    assert gst == Decimal("2.17125")  # 18% of 12.0625
    assert sum(amounts.values()) + gst == Decimal("139.23375")
    # The same sale a day earlier paid 0.0125% STT and Rs 1.90 per lakh.
    earlier = rules.charges_schedule(D(2024, 9, 30)).lines("NSE", Segment.FUT, Side.SELL)
    assert {line.component: line.rate * turnover for line in earlier} == {
        Component.STT: Decimal("78.125"),
        Component.EXCHANGE_TXN: Decimal("11.875"),
        Component.IPFT: Decimal("0.625"),
        Component.SEBI_FEE: Decimal("0.625"),
    }


# ----------------------------------- 2024-11-20: the SEBI index-derivatives package begins


@pytest.mark.pitfall("P23")
def test_2024_11_20_is_a_holiday_and_the_first_session_is_the_21st(nse: TradingCalendar) -> None:
    assert not nse.is_session(D(2024, 11, 20))
    assert nse.session_on_or_after(D(2024, 11, 20)) == D(2024, 11, 21)


def test_2024_11_20_one_weekly_benchmark_per_exchange(rules: MarketRules) -> None:
    assert rules.weekly_benchmark("NSE", D(2024, 11, 19)) is None
    assert rules.weekly_benchmark("BSE", D(2024, 11, 19)) is None
    nse_benchmark = rules.weekly_benchmark("NSE", D(2024, 11, 20))
    bse_benchmark = rules.weekly_benchmark("BSE", D(2024, 11, 20))
    assert nse_benchmark is not None
    assert bse_benchmark is not None
    assert (nse_benchmark.value, bse_benchmark.value) == ("NIFTY", "SENSEX")


@pytest.mark.pitfall("P13")
def test_2024_11_20_expiry_day_margin_on_short_options(rules: MarketRules) -> None:
    def elm(day: dt.date, **kwargs: object) -> Decimal:
        return rules.extreme_loss_rate("INDEX", day, **kwargs).value  # type: ignore[arg-type]

    before, on = D(2024, 11, 19), D(2024, 11, 20)
    assert elm(before) == pct("2")
    assert elm(before, short_option=True, expires_today=True) == pct("2")
    assert elm(on, short_option=True, expires_today=True) == pct("4")
    assert elm(on, short_option=True, expires_today=False) == pct("2")
    assert elm(on, short_option=False, expires_today=True) == pct("2")  # futures: no add-on
    assert elm(on, short_option=True, otm_fraction=Decimal("0.11")) == pct("3")
    assert elm(on, short_option=True, otm_fraction=Decimal("0.10")) == pct("2")
    assert elm(on, short_option=True, otm_fraction=Decimal("0.11"), expires_today=True) == pct("5")
    assert elm(on, short_option=True, months_to_expiry=Decimal("9.5")) == pct("5")
    combined = rules.extreme_loss_rate("INDEX", on, short_option=True, expires_today=True)
    assert combined.rule_id == "ELM-INDEX+EXPIRY_DAY_SHORT_OPTION_ELM/2024-11-20"
    assert combined.status is Status.SECONDARY  # the weaker of the two rows

    stock = rules.extreme_loss_rate("STOCK", on, short_option=True, expires_today=True)
    assert stock.value == pct("3.5")
    assert rules.extreme_loss_rate(
        "STOCK", on, short_option=True, otm_fraction=Decimal("0.31")
    ).value == pct("5.25")


def test_2024_11_20_later_steps_of_the_package(rules: MarketRules) -> None:
    on = D(2024, 11, 20)
    assert rules.measure(MeasureName.UPFRONT_OPTION_PREMIUM, on) is None
    assert rules.measure(MeasureName.UPFRONT_OPTION_PREMIUM, D(2025, 2, 1)) is not None
    assert rules.measure(MeasureName.INTRADAY_POSITION_LIMIT_MONITORING, D(2025, 3, 31)) is None
    assert rules.measure(MeasureName.INTRADAY_POSITION_LIMIT_MONITORING, D(2025, 4, 1)) is not None

    assert rules.calendar_spread_divisor(on).value == 3
    assert rules.calendar_spread_divisor(on, near_leg_expires_today=True).value == 3
    assert rules.calendar_spread_divisor(D(2025, 2, 7), near_leg_expires_today=True).value == 3
    assert rules.calendar_spread_divisor(D(2025, 2, 10), near_leg_expires_today=True).value is None
    assert rules.calendar_spread_divisor(D(2025, 2, 10)).value == 3


@pytest.mark.pitfall("P14")
def test_2024_11_20_index_lots_by_contract(rules: MarketRules) -> None:
    def nifty(expiry: dt.date, cycle: Cycle) -> int:
        return rules.lot_size("NSE", "NIFTY", expiry, cycle, D(2024, 11, 21)).value

    # Contracts already listed kept 25; contracts introduced from 2024-11-21 have 75.
    assert nifty(D(2024, 11, 28), Cycle.WEEKLY) == 25
    assert nifty(D(2024, 12, 19), Cycle.WEEKLY) == 25
    assert nifty(D(2025, 1, 2), Cycle.WEEKLY) == 75
    assert nifty(D(2024, 11, 28), Cycle.MONTHLY) == 25
    assert nifty(D(2025, 1, 30), Cycle.MONTHLY) == 25
    assert nifty(D(2025, 2, 27), Cycle.MONTHLY) == 75
    assert (
        rules.lot_size("BSE", "SENSEX", D(2025, 1, 10), Cycle.WEEKLY, D(2024, 11, 21)).value == 20
    )

    with pytest.raises(RuleNotCovered):
        rules.index_contract_value(D(2024, 11, 20))
    value = rules.index_contract_value(D(2024, 11, 21))
    assert (value.min_inr, value.max_inr) == (15_00_000, 20_00_000)


# --------------------------------------------------------- 2026-04-01: Budget 2026 STT

STT_APR_2026 = [
    (Segment.FUT, Side.SELL, "0.02", "0.05"),
    (Segment.OPT, Side.SELL, "0.1", "0.15"),
    (Segment.OPT_EXERCISE, Side.BUY, "0.125", "0.15"),
    (Segment.EQ_DELIVERY, Side.SELL, "0.1", "0.1"),
    (Segment.EQ_INTRADAY, Side.SELL, "0.025", "0.025"),
    (Segment.DERIV_PHYSICAL, Side.BUY, "0.1", "0.1"),
]


@pytest.mark.parametrize(("segment", "side", "before", "after"), STT_APR_2026)
@pytest.mark.pitfall("P17")
def test_2026_04_01_stt(
    rules: MarketRules, segment: Segment, side: Side, before: str, after: str
) -> None:
    # 2026-03-31 was a holiday; the rule is asked by date, so the day before still answers.
    assert rate(rules, D(2026, 3, 31), segment, side, Component.STT) == pct(before)
    assert rate(rules, D(2026, 4, 1), segment, side, Component.STT) == pct(after)


def test_2026_04_01_everything_else_in_force(rules: MarketRules) -> None:
    day = D(2026, 4, 1)
    # NSE charges and the investor-protection levy changed a month earlier, on 2026-03-01.
    assert rate(rules, day, Segment.EQ_DELIVERY, Side.BUY, Component.EXCHANGE_TXN) == per_lakh(
        "3.0699"
    )
    assert rate(rules, day, Segment.FUT, Side.BUY, Component.EXCHANGE_TXN) == per_lakh("1.8299")
    assert rate(rules, day, Segment.OPT, Side.BUY, Component.EXCHANGE_TXN) == per_lakh("35.5299")
    assert rate(rules, D(2026, 2, 28), Segment.FUT, Side.BUY, Component.EXCHANGE_TXN) == per_lakh(
        "1.73"
    )
    assert rate(rules, day, Segment.FUT, Side.BUY, Component.IPFT) == per_crore("0.01")
    assert rate(rules, D(2026, 2, 28), Segment.FUT, Side.BUY, Component.IPFT) == per_crore("10")

    assert rules.settlement_cycle("CASH", day).value == 1
    assert rules.is_physically_settled("STOCK", D(2026, 4, 28)).value is True
    assert rules.is_physically_settled("INDEX", D(2026, 4, 28)).value is False
    assert rules.lot_size("NSE", "NIFTY", D(2026, 4, 7), Cycle.WEEKLY, day).value == 65
    assert rules.lot_size("NSE", "NIFTY", D(2026, 4, 28), Cycle.MONTHLY, day).value == 65
    assert rules.lot_size("NSE", "BANKNIFTY", D(2026, 4, 28), Cycle.MONTHLY, day).value == 30
    assert rules.lot_size("NSE", "FINNIFTY", D(2026, 4, 28), Cycle.MONTHLY, day).value == 60
    assert rules.lot_size("NSE", "MIDCPNIFTY", D(2026, 4, 28), Cycle.MONTHLY, day).value == 120

    # Expiry day is Tuesday since 2025-09-01; 2026-04-28 is the last Tuesday of April.
    monthly = rules.expiry_dates("NSE", "NIFTY", D(2026, 4, 1), D(2026, 4, 30), Cycle.MONTHLY)
    assert [e.expiry_date for e in monthly] == [D(2026, 4, 28)]
    weekly = rules.expiry_dates("NSE", "NIFTY", D(2026, 4, 1), D(2026, 4, 30), Cycle.WEEKLY)
    # Tuesday 2026-04-14 is a holiday, so that week's expiry is Monday the 13th.
    assert [e.expiry_date for e in weekly] == [
        D(2026, 4, 7),
        D(2026, 4, 13),
        D(2026, 4, 21),
        D(2026, 4, 28),
    ]

    assert rules.tick_size(TickKind.CASH, day, Decimal("249.99")).value == Decimal("0.01")
    assert rules.tick_size(TickKind.CASH, day, Decimal("250")).value == Decimal("0.05")
    assert rules.tick_size(TickKind.STOCK_FUT, day, Decimal("1000.05")).value == Decimal("0.10")
    assert rules.tick_size(TickKind.INDEX_FUT, day, Decimal("24000")).value == Decimal("0.10")
    assert rules.tick_size(TickKind.INDEX_OPT, day).value == Decimal("0.05")


def test_2026_04_01_position_limits(rules: MarketRules) -> None:
    day = D(2026, 4, 1)

    def limit(scope: LimitScope, entity: Entity, basis: LimitBasis, **kwargs: object) -> Decimal:
        return rules.position_limit(scope, entity, basis, day, **kwargs).value  # type: ignore[arg-type]

    options = LimitScope.INDEX_OPTIONS
    assert limit(options, Entity.CLIENT, LimitBasis.NET_FUTEQ) == crore(1_500)
    assert limit(options, Entity.TM_PROP, LimitBasis.GROSS_FUTEQ) == crore(10_000)
    assert limit(options, Entity.CLIENT, LimitBasis.NET_FUTEQ, when=LimitWhen.INTRADAY) == crore(
        5_000
    )

    futures = LimitScope.INDEX_FUTURES
    small_oi, large_oi = crore(2_000), crore(40_000)
    assert limit(futures, Entity.CLIENT, LimitBasis.FUTURES_OI, basis_value=small_oi) == crore(500)
    assert limit(futures, Entity.CLIENT, LimitBasis.FUTURES_OI, basis_value=large_oi) == crore(
        6_000
    )
    assert limit(
        futures, Entity.FPI_CAT2_INDIVIDUAL, LimitBasis.FUTURES_OI, basis_value=large_oi
    ) == crore(2_000)

    stock = LimitScope.SINGLE_STOCK
    mwpl = Decimal(10_000_000)  # shares
    assert limit(stock, Entity.CLIENT, LimitBasis.MWPL, basis_value=mwpl) == 1_000_000
    assert limit(stock, Entity.TM_PROP, LimitBasis.MWPL, basis_value=mwpl) == 2_000_000
    assert limit(stock, Entity.MF, LimitBasis.MWPL, basis_value=mwpl) == 3_000_000

    ban = rules.ban_rule(day)
    assert (ban.enter_fraction, ban.exit_fraction, ban.basis) == (pct("95"), pct("80"), "FUTEQ_OI")
