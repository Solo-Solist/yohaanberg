from __future__ import annotations

import datetime as dt
from dataclasses import replace

import pytest

from bt.data.adjust.engine import Event, Mode, events_used
from bt.data.adjust.factor_fill import check_against_exchange, fill_price_factors
from bt.data.adjust.prices import PriceBook
from bt.data.corpactions import factors
from bt.data.corpactions.store import CaRecord
from bt.data.corpactions.subject import CaType
from tests.unit.adjust.adjust_fixtures import CONFIG, D, end_of_day, eod, record, row
from tests.unit.corpactions.ca_fixtures import MemoryStore

CUM, EX = dt.date(2024, 3, 4), dt.date(2024, 3, 5)
SID = 7


def book(*rows: dict[str, object]) -> PriceBook:
    return PriceBook.from_table(eod(list(rows)), series=CONFIG.price_series)


def two_days(cum_close: str, ex_prev_close: str, ex_close: str | None = None) -> PriceBook:
    return book(row(CUM, SID, cum_close), row(EX, SID, ex_close or ex_prev_close, ex_prev_close))


def opened(at: str, cum_close: str = "200.00", close: str = "") -> PriceBook:
    """As NSE has it: the previous close on the ex-date is the last close."""
    return book(row(CUM, SID, cum_close), row(EX, SID, close or at, cum_close, opened=at))


def bonus(new: int, old: int, status: str = "auto", ex_date: dt.date = EX) -> CaRecord:
    computed = factors.bonus_factors(D(new), D(old))
    return record(
        SID,
        CaType.BONUS,
        ex_date,
        status,
        ratio_new=D(new),
        ratio_old=D(old),
        price_factor=computed.price,
        share_factor=computed.share,
        factor_method=computed.method,
    )


# --- factors that need the last cum close ------------------------------------------------


def test_dividend_factor_comes_from_the_last_cum_close() -> None:
    store = MemoryStore()
    store.insert(record(SID, CaType.DIVIDEND, EX, cash_per_share=D(10), factor_method="DIV_CLOSE"))
    report = fill_price_factors(store, two_days("500.00", "500.00", "492.00"), CONFIG)

    (filled,) = report.filled
    assert filled.version == 2
    assert filled.record.price_factor == D("0.98")
    assert filled.record.share_factor == D(1)
    assert filled.record.factor_status == "auto"
    assert filled.record.note == "cum close 500.0000 on 2024-03-04 (NSE)"
    # A second run finds nothing left to do.
    again = fill_price_factors(store, two_days("500.00", "500.00"), CONFIG)
    assert (again.filled, again.failed, again.no_price) == ([], [], [])
    assert len(store.history(filled.ca_id)) == 2


def test_rights_factor_is_the_theoretical_ex_rights_price_over_the_cum_close() -> None:
    store = MemoryStore()
    terms = {"ratio_new": D(1), "ratio_old": D(4), "rights_price": D(100)}
    store.insert(record(SID, CaType.RIGHTS, EX, factor_method="TERP", **terms))
    (filled,) = fill_price_factors(store, two_days("200.00", "200.00"), CONFIG).filled
    assert (filled.record.price_factor, filled.record.factor_method) == (D("0.9"), "TERP")


def test_a_dividend_not_below_the_price_goes_to_review() -> None:
    store = MemoryStore()
    store.insert(record(SID, CaType.DIVIDEND, EX, cash_per_share=D(600), note="Dividend Rs 600"))
    report = fill_price_factors(store, two_days("500.00", "500.00"), CONFIG)
    (failed,) = report.failed
    assert failed.record.factor_status == "pending_review"
    assert failed.record.price_factor is None
    assert "is not below the close" in (failed.record.note or "")
    assert (failed.record.note or "").startswith("Dividend Rs 600; ")


def test_no_price_or_an_old_price_leaves_the_action_unfilled() -> None:
    store = MemoryStore()
    never_traded = record(8, CaType.DIVIDEND, EX, cash_per_share=D(1))
    suspended = record(SID, CaType.DIVIDEND, EX, cash_per_share=D(1))
    store.insert(never_traded)
    store.insert(suspended)
    old = EX - dt.timedelta(days=CONFIG.cum_close.max_age_days + 1)
    report = fill_price_factors(store, book(row(old, SID, "50.00")), CONFIG)
    assert [s.record.security_id for s in report.no_price] == [8]
    assert [s.record.security_id for s in report.stale_price] == [SID]
    assert all(s.version == 1 for s in store.current())


def test_fill_leaves_everything_else_alone() -> None:
    store = MemoryStore()
    untouched = [
        record(SID, CaType.DIVIDEND, EX, "manual_override", cash_per_share=D(5)),
        record(SID, CaType.SPECIAL_DIVIDEND, EX, "pending_review", cash_per_share=D(5)),
        record(8, CaType.DIVIDEND, EX),  # no amount
        record(8, CaType.RIGHTS, EX, ratio_new=D(1), ratio_old=D(4)),  # no price
        bonus(1, 1),
    ]
    for item in untouched:
        store.insert(item)
    prices = book(row(CUM, SID, "100.00"), row(CUM, 8, "100.00"))
    report = fill_price_factors(store, prices, CONFIG)
    assert (report.filled, report.failed, report.no_price, report.stale_price) == ([], [], [], [])


def test_fill_can_be_limited_to_an_ex_date_range() -> None:
    store = MemoryStore()
    store.insert(record(SID, CaType.DIVIDEND, EX, cash_per_share=D(10)))
    later = EX + dt.timedelta(days=30)
    assert (
        fill_price_factors(store, two_days("500.00", "500.00"), CONFIG, ex_from=later).filled == []
    )


# --- the check against an exchange that adjusts its previous close -----------------------


def test_at04_bonus_matches_the_exchanges_adjusted_previous_close() -> None:
    store = MemoryStore()
    store.insert(bonus(2, 1))
    # 2000 / 3 = 666.67, which the exchange publishes rounded to the tick.
    report = check_against_exchange(store, two_days("2000.00", "666.65", "670.00"), CONFIG)

    (confirmed,) = report.confirmed
    assert confirmed.record.factor_status == "verified"
    assert confirmed.record.price_factor == factors.bonus_factors(D(2), D(1)).price
    assert confirmed.record.note == (
        "exchange check ok: previous close 666.6500 on 2024-03-05 over close 2000.0000 "
        "on 2024-03-04 (NSE) = 0.333325, expected 0.333333"
    )
    assert report.checked == 1
    # Re-running writes no new version.
    again = check_against_exchange(store, two_days("2000.00", "666.65"), CONFIG)
    assert (again.confirmed, again.failed, again.unchanged) == ([], [], 1)
    assert len(store.history(confirmed.ca_id)) == 2


def test_tick_rounding_on_a_low_priced_share_is_not_a_failure() -> None:
    store = MemoryStore()
    store.insert(bonus(2, 1))
    # 10.00 / 3 = 3.33; published 3.35. That is 0.5% off, and one tick.
    report = check_against_exchange(store, two_days("10.00", "3.35"), CONFIG)
    assert len(report.confirmed) == 1
    assert abs(D("3.35") / D("10.00") / (D(1) / D(3)) - 1) > CONFIG.exchange_check.tolerance


def test_a_factor_the_exchange_did_not_apply_goes_to_review_and_stops_adjusting() -> None:
    store = MemoryStore()
    store.insert(bonus(2, 1))
    # The exchange halved the price: the bonus was 1:1, not 2:1.
    report = check_against_exchange(store, two_days("2000.00", "1000.00"), CONFIG)

    (failed,) = report.failed
    assert failed.record.factor_status == "pending_review"
    assert (failed.record.note or "").startswith("exchange check failed: previous close 1000.0000")
    assert "= 0.500000, expected 0.333333" in (failed.record.note or "")
    used = events_used(
        [Event.from_stored(failed)], as_of=EX, knowledge_ts=end_of_day(EX), mode=Mode.SPLIT_ONLY
    )
    assert used == []
    # It is not judged again until someone decides.
    again = check_against_exchange(store, two_days("2000.00", "1000.00"), CONFIG)
    assert (again.checked, again.unchecked) == (0, [])


def test_a_miss_just_outside_the_tolerance_fails() -> None:
    store = MemoryStore()
    store.insert(bonus(1, 1))
    # Expected 1000.00; 1001.50 is 0.15% and 30 ticks away.
    report = check_against_exchange(store, two_days("2000.00", "1001.50"), CONFIG)
    assert len(report.failed) == 1
    store2 = MemoryStore()
    store2.insert(bonus(1, 1))
    # 1000.90 is 0.09% away.
    assert (
        len(check_against_exchange(store2, two_days("2000.00", "1000.90"), CONFIG).confirmed) == 1
    )


def test_split_and_bonus_on_one_ex_date_are_checked_as_a_product() -> None:
    store = MemoryStore()
    split = factors.split_factors(D(10), D(2))
    store.insert(bonus(1, 1))
    store.insert(
        record(
            SID,
            CaType.SPLIT,
            EX,
            fv_old=D(10),
            fv_new=D(2),
            price_factor=split.price,
            share_factor=split.share,
            factor_method=split.method,
        )
    )
    report = check_against_exchange(store, two_days("3000.00", "300.00"), CONFIG)
    assert sorted(s.record.ca_type for s in report.confirmed) == [CaType.BONUS, CaType.SPLIT]
    assert all("expected 0.100000" in (s.record.note or "") for s in report.confirmed)


def test_an_analysts_factor_counts_in_the_product_and_is_never_changed() -> None:
    store = MemoryStore()
    split = factors.split_factors(D(10), D(2))
    held = store.insert(
        record(
            SID,
            CaType.SPLIT,
            EX,
            "manual_override",
            price_factor=split.price,
            share_factor=split.share,
            note="override by analyst: x",
        )
    )
    store.insert(bonus(1, 1))
    report = check_against_exchange(store, two_days("3000.00", "300.00"), CONFIG)
    assert [s.record.ca_type for s in report.confirmed] == [CaType.BONUS]
    assert store.history(held.ca_id)[-1] == held

    # Wrong product: only the feed's action is sent to review.
    store2 = MemoryStore()
    held2 = store2.insert(replace(held.record))
    store2.insert(bonus(1, 1))
    failed = check_against_exchange(store2, two_days("3000.00", "600.00"), CONFIG).failed
    assert [s.record.ca_type for s in failed] == [CaType.BONUS]
    assert store2.history(held2.ca_id)[-1].record.factor_status == "manual_override"


def test_an_overridden_action_alone_is_not_judged() -> None:
    store = MemoryStore()
    store.insert(bonus(2, 1, "manual_override"))
    report = check_against_exchange(store, two_days("2000.00", "1000.00"), CONFIG)
    assert (report.checked, report.unchecked) == (0, [])


@pytest.mark.parametrize(
    ("other", "status"),
    [
        (CaType.DEMERGER, "pending_review"),
        (CaType.RIGHTS, "auto"),  # rights with no factor yet
        (CaType.BONUS, "pending_review"),
    ],
)
def test_another_price_moving_action_without_a_factor_makes_the_ratio_unreadable(
    other: CaType, status: str
) -> None:
    store = MemoryStore()
    split = factors.split_factors(D(10), D(2))
    store.insert(record(SID, CaType.SPLIT, EX, price_factor=split.price, share_factor=split.share))
    store.insert(record(SID, other, EX, status))
    report = check_against_exchange(store, two_days("1000.00", "150.00"), CONFIG)
    ((unchecked, reason),) = report.unchecked
    assert unchecked.record.ca_type is CaType.SPLIT
    assert reason == f"same ex-date as {other.value} without a usable factor"
    assert unchecked.record.factor_status == "auto"


def test_a_rejected_action_on_the_ex_date_does_not_block_the_check() -> None:
    store = MemoryStore()
    store.insert(bonus(1, 1))
    store.insert(record(SID, CaType.DEMERGER, EX, "rejected"))
    assert len(check_against_exchange(store, two_days("200.00", "100.00"), CONFIG).confirmed) == 1


@pytest.mark.parametrize("ex_prev_close", ["100.00", "99.00"])
def test_a_same_day_dividend_is_accepted_either_way(ex_prev_close: str) -> None:
    store = MemoryStore()
    store.insert(bonus(1, 1))
    store.insert(record(SID, CaType.DIVIDEND, EX, cash_per_share=D(2)))
    # 200 halves to 100; with Rs 2 taken out first it is 99.
    (confirmed,) = check_against_exchange(
        store, two_days("200.00", ex_prev_close), CONFIG
    ).confirmed
    with_dividend = "with the dividend" in (confirmed.record.note or "")
    assert with_dividend == (ex_prev_close == "99.00")


def test_what_cannot_be_checked_is_reported_with_the_reason() -> None:
    store = MemoryStore()
    old = EX - dt.timedelta(days=CONFIG.cum_close.max_age_days + 1)
    for security_id in (SID, 8, 9):
        store.insert(replace(bonus(1, 1), security_id=security_id))
    prices = book(
        row(CUM, SID, "200.00"),  # no bar on the ex-date
        row(old, 9, "200.00"),
        row(EX, 9, "100.00", "100.00"),
    )
    report = check_against_exchange(store, prices, CONFIG)
    assert {s.record.security_id: reason for s, reason in report.unchecked} == {
        SID: "did not trade on the ex-date",
        8: "no price before the ex-date",
        9: f"last close before the ex-date is {(EX - old).days} days old",
    }
    assert report.checked == 0


def test_bse_prices_are_used_when_the_security_does_not_trade_on_nse() -> None:
    store = MemoryStore()
    store.insert(bonus(1, 1))
    prices = book(
        row(CUM, SID, "200.00", exchange="BSE", series="B"),
        row(EX, SID, "101.00", "100.00", exchange="BSE", series="B"),
    )
    (confirmed,) = check_against_exchange(store, prices, CONFIG).confirmed
    assert "(BSE)" in (confirmed.record.note or "")


def test_types_outside_the_config_are_not_judged() -> None:
    store = MemoryStore()
    store.insert(record(SID, CaType.DEMERGER, EX, price_factor=D("0.5"), share_factor=D(1)))
    store.insert(record(8, CaType.DIVIDEND, EX, cash_per_share=D(1), price_factor=D("0.99")))
    report = check_against_exchange(store, opened("200.00"), CONFIG)
    assert (report.checked, report.unchecked) == (0, [])
    assert CaType.DEMERGER not in CONFIG.exchange_check.types


# --- the check by the first price: NSE does not adjust its previous close ----------------


@pytest.mark.parametrize("at", ["80.00", "101.00", "120.95"])
def test_a_bonus_shows_in_the_first_price(at: str) -> None:
    """1:1 halves it. The day can end anywhere."""
    store = MemoryStore()
    store.insert(bonus(1, 1))
    (confirmed,) = check_against_exchange(store, opened(at, close="60.00"), CONFIG).confirmed
    assert confirmed.record.factor_status == "verified"
    assert confirmed.record.note == (
        f"exchange check ok: opened at {at}00 on 2024-03-05 after a close 200.0000 on "
        f"2024-03-04 (NSE): {float(at) / 200:.6f}, expected 0.500000"
    )
    again = check_against_exchange(store, opened(at, close="60.00"), CONFIG)
    assert (again.checked, again.unchanged) == (1, 1)


@pytest.mark.parametrize(
    ("new", "old", "at"),
    [
        (1, 1, "200.00"),  # nothing happened
        (1, 1, "150.00"),  # neither
        (1, 1, "122.00"),  # just outside of the widest band
        (1, 1, "66.70"),  # it was 2:1
        (1, 5, "200.00"),  # 166.67 is within a band of it, and yet
    ],
)
def test_a_factor_that_the_first_price_does_not_show_goes_to_review(
    new: int, old: int, at: str
) -> None:
    store = MemoryStore()
    store.insert(bonus(new, old))
    (failed,) = check_against_exchange(store, opened(at), CONFIG).failed
    assert failed.record.factor_status == "pending_review"
    assert (failed.record.note or "").startswith(f"exchange check failed: opened at {at}00")


@pytest.mark.parametrize(
    ("old", "at", "clear"),
    [
        (5, "167.00", True),
        (5, "182.00", False),  # as far from one as from the other
        (20, "190.50", False),  # an action this small never shows
        (20, "200.00", False),
    ],
)
def test_a_small_factor_stays_as_it_was_when_a_night_can_hide_it(
    old: int, at: str, clear: bool
) -> None:
    store = MemoryStore()
    store.insert(bonus(1, old))
    report = check_against_exchange(store, opened(at), CONFIG)
    assert (len(report.confirmed), len(report.unchecked)) == (clear, not clear)
    assert not report.failed
    if not clear:
        ((unchecked, reason),) = report.unchecked
        assert unchecked.record.factor_status == "auto"
        assert reason.startswith(f"the prices do not tell: opened at {at}00")


def test_a_close_that_was_corrected_is_not_taken_for_an_adjusted_one() -> None:
    store = MemoryStore()
    store.insert(bonus(1, 1))
    prices = book(row(CUM, SID, "200.00"), row(EX, SID, "101.00", "201.00"))
    assert len(check_against_exchange(store, prices, CONFIG).confirmed) == 1


def test_the_first_price_of_a_share_worth_paise_moves_in_ticks() -> None:
    """Two ticks from 0.30 to 0.20 are a third."""
    for at, fits in (("0.20", True), ("0.10", False)):
        store = MemoryStore()
        store.insert(bonus(1, 1))
        report = check_against_exchange(store, opened(at, "0.60"), CONFIG)
        assert (len(report.confirmed), len(report.failed)) == (fits, not fits)


def test_rights_and_a_dividend_of_the_same_day_count_in_the_first_price() -> None:
    store = MemoryStore()
    store.insert(record(SID, CaType.RIGHTS, EX, price_factor=D("0.60"), share_factor=D(1)))
    store.insert(record(SID, CaType.DIVIDEND, EX, cash_per_share=D(40)))
    # 200 x 0.6 = 120, less a fifth of it.
    (confirmed,) = check_against_exchange(store, opened("96.00"), CONFIG).confirmed
    assert confirmed.record.ca_type is CaType.RIGHTS
    assert "0.480000, expected 0.480000" in (confirmed.record.note or "")


def test_a_demerger_somebody_decided_on_counts_in_the_product() -> None:
    store = MemoryStore()
    store.insert(record(SID, CaType.DEMERGER, EX, "manual_override", price_factor=D("0.5")))
    store.insert(bonus(1, 1))
    (confirmed,) = check_against_exchange(store, opened("50.00"), CONFIG).confirmed
    assert confirmed.record.ca_type is CaType.BONUS


@pytest.mark.parametrize(("at", "matters"), [("185.00", False), ("175.00", True), ("20.00", True)])
def test_a_dividend_without_an_amount_goes_to_review_when_the_share_opens_far_lower(
    at: str, matters: bool
) -> None:
    store = MemoryStore()
    store.insert(record(SID, CaType.DIVIDEND, EX))
    report = check_against_exchange(store, opened(at), CONFIG)
    assert (len(report.failed), report.unchecked) == (matters, [])
    (kept,) = store.current()
    assert kept.record.factor_status == ("pending_review" if matters else "auto")
    if matters:
        assert (kept.record.note or "").startswith(
            f"a dividend without an amount, and opened at {at}"
        )


def test_what_else_happened_that_day_does_not_count_against_such_a_dividend() -> None:
    store = MemoryStore()
    store.insert(record(SID, CaType.DIVIDEND, EX))
    store.insert(bonus(1, 1))
    report = check_against_exchange(store, opened("99.00"), CONFIG)
    assert ([s.record.ca_type for s in report.confirmed], report.failed) == ([CaType.BONUS], [])


@pytest.mark.parametrize(("status", "cash"), [("pending_review", 40), ("manual_override", 200)])
def test_a_dividend_that_is_left_out_of_what_is_expected(status: str, cash: int) -> None:
    """One that waits for somebody, and one that is not below the price."""
    store = MemoryStore()
    store.insert(record(SID, CaType.DIVIDEND, EX, status, cash_per_share=D(cash)))
    store.insert(bonus(1, 1))
    assert len(check_against_exchange(store, opened("100.00"), CONFIG).confirmed) == 1
