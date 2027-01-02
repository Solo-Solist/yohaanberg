"""Q01 to Q09: a clean session passes, one injected bad row trips exactly its rule."""

from __future__ import annotations

import datetime as dt

import pytest

from bt.common.calendars import TradingCalendar
from bt.data.quality import eq_checks as q
from bt.data.quality.result import CheckResult, Severity
from tests.unit.quality.dq_fixtures import (
    CONFIG,
    DAY,
    PREV,
    D,
    clean_day,
    clean_previous,
    eq_row,
    eq_table,
)

EQ = CONFIG.eq_eod


def session(*extra: dict, drop: int | None = None) -> tuple:
    rows = clean_day()
    if drop is not None:
        del rows[drop]
    return eq_table([*rows, *extra]), eq_table(clean_previous())


def all_row_checks(eq, previous, ca: set[int] = frozenset()) -> dict[str, CheckResult]:
    results = [
        q.q01_ohlc(eq, DAY, EQ),
        q.q02_unique(eq, DAY),
        q.q05_prev_close(eq, previous, DAY, ca),
        q.q06_jump(eq, previous, DAY, ca, EQ),
        q.q07_delivery(eq, DAY),
        q.q09_cross_exchange(eq, DAY, EQ),
    ]
    return {r.check_id: r for r in results}


def failed(results: dict[str, CheckResult]) -> list[str]:
    return [check_id for check_id, r in results.items() if r.failed]


def test_a_clean_session_passes_every_row_check() -> None:
    results = all_row_checks(*session())
    assert failed(results) == []
    assert {k: r.n_checked for k, r in results.items()} == {
        "Q01": 4,
        "Q02": 4,
        "Q05": 3,  # the BSE row has no earlier close
        "Q06": 3,
        "Q07": 2,  # rows with delivery data
        "Q09": 1,  # one security on both exchanges
    }
    assert all(r.dataset == "eq_eod" and r.business_date == DAY for r in results.values())


@pytest.mark.parametrize(
    "bad",
    [
        {"low": D("0")},
        {"low": D("-1")},
        {"high": D("60.00")},  # below the close
        {"low": D("61.50")},  # above the open
        {"open": D("70.00")},  # above the high
    ],
)
def test_q01_a_row_that_breaks_the_price_order(bad: dict) -> None:
    eq, previous = session(eq_row(DAY, 9, "61.00", **bad))
    results = all_row_checks(eq, previous)
    assert failed(results) == ["Q01"]
    assert results["Q01"].n_fail == 1
    assert results["Q01"].sample[0]["symbol"] == "S9"
    # 1 of 5 rows is far above 0.1% of the day: the session is blocked
    assert results["Q01"].severity is Severity.BLOCK


def test_q01_warns_below_the_block_share_and_blocks_above_it() -> None:
    many = [eq_row(DAY, 100 + i, "10.00") for i in range(2000)]
    one_bad = eq_table([*many, eq_row(DAY, 9, "61.00", low=D("0"))])
    assert q.q01_ohlc(one_bad, DAY, EQ).severity is Severity.WARN  # 1 in 2001
    three_bad = eq_table([*many, *(eq_row(DAY, 9 + i, "61.00", low=D("0")) for i in range(3))])
    blocked = q.q01_ohlc(three_bad, DAY, EQ)
    assert (blocked.severity, blocked.n_fail, blocked.blocks) == (Severity.BLOCK, 3, True)
    assert not q.q01_ohlc(one_bad, DAY, EQ).blocks


def test_q02_two_rows_for_one_security_and_series() -> None:
    twin = eq_row(DAY, 3, "50.50", "50.00")
    twin["symbol"] = "S3NEW"  # a second ticker attached to the same security
    results = all_row_checks(*session(twin))
    assert failed(results) == ["Q02"]
    duplicate = results["Q02"].sample[0]
    assert (duplicate["security_id"], duplicate["n"], duplicate["symbols"]) == (
        3,
        2,
        ["S3", "S3NEW"],
    )
    assert results["Q02"].blocks


def test_q03_row_count_against_the_trailing_median() -> None:
    history = [2500] * 19 + [2600]
    assert not q.q03_row_count(DAY, 2100, history, EQ).failed
    assert not q.q03_row_count(DAY, 3000, history, EQ).failed  # exactly +20%
    low = q.q03_row_count(DAY, 1900, history, EQ)
    assert (low.failed, low.severity, low.sample[0]["median"]) == (True, Severity.WARN, 2500)
    assert q.q03_row_count(DAY, 3100, history, EQ).failed
    # only the last 20 sessions count
    assert not q.q03_row_count(DAY, 2500, [10] * 50 + [2500] * 20, EQ).failed


def test_q03_is_not_judged_without_enough_history() -> None:
    result = q.q03_row_count(DAY, 5, [2500] * 4, EQ)
    assert (result.failed, result.judged, result.n_checked) == (False, False, 0)
    assert result.note == "4 earlier sessions, 5 needed"


def test_q04_a_missing_session_and_data_on_a_holiday(nse: TradingCalendar) -> None:
    start, end = dt.date(2024, 3, 4), dt.date(2024, 3, 12)
    sessions = list(nse.sessions_in_range(start, end))
    assert dt.date(2024, 3, 8) not in sessions  # Mahashivratri
    assert not q.q04_calendar(nse, "NSE", sessions, start, end).failed
    outside = [*sessions, dt.date(2024, 2, 1), dt.date(2024, 4, 1)]  # outside the range
    assert not q.q04_calendar(nse, "NSE", outside, start, end).failed

    missing = [d for d in sessions if d != dt.date(2024, 3, 6)]
    gap = q.q04_calendar(nse, "NSE", missing, start, end)
    assert gap.blocks
    assert [(r["date"], r["problem"]) for r in gap.sample] == [
        (dt.date(2024, 3, 6), "session without data")
    ]
    extra = q.q04_calendar(
        nse, "NSE", [*sessions, dt.date(2024, 3, 8), dt.date(2024, 3, 9)], start, end
    )
    assert [(r["date"], r["problem"]) for r in extra.sample] == [
        (dt.date(2024, 3, 8), "data on a non-session"),
        (dt.date(2024, 3, 9), "data on a non-session"),
    ]
    assert extra.business_date == end


def test_q05_a_previous_close_that_does_not_carry_over_is_a_candidate_action() -> None:
    # security 2 closed at 200.00; today's file says the previous close was 100.00 (a 1:1 bonus)
    eq, previous = session(eq_row(DAY, 2, "99.00", "100.00"), drop=1)
    results = all_row_checks(eq, previous)
    assert failed(results) == ["Q05", "Q06"]  # and the raw move is -50%
    candidate = results["Q05"].sample[0]
    assert (candidate["security_id"], candidate["last_close"], candidate["prev_close"]) == (
        2,
        D("200.00"),
        D("100.00"),
    )
    assert candidate["ratio"] == pytest.approx(0.5)
    assert candidate["last_date"] == PREV
    assert results["Q05"].severity is Severity.WARN
    # with the action known, neither rule fires
    assert failed(all_row_checks(eq, previous, {2})) == []


def test_q05_uses_the_last_close_before_the_session_however_old() -> None:
    older = eq_row(dt.date(2024, 2, 20), 7, "30.00")
    previous = eq_table([*clean_previous(), older])
    eq = eq_table([*clean_day(), eq_row(DAY, 7, "30.50", "31.00")])
    result = q.q05_prev_close(eq, previous, DAY, set())
    assert (result.n_fail, result.n_checked) == (1, 4)
    assert result.sample[0]["last_date"] == dt.date(2024, 2, 20)
    # rows of the session itself in `previous` are not a previous close
    assert not q.q05_prev_close(eq, eq, DAY, set()).judged


@pytest.mark.pitfall("P9", catches=True)
def test_q06_a_move_above_30_percent_goes_to_review() -> None:
    calm = {"open": D("55.00"), "low": D("54.00")}
    eq, previous = session(eq_row(DAY, 3, "66.00", "50.00", **calm), drop=2)
    results = all_row_checks(eq, previous)
    assert failed(results) == ["Q06"]
    assert results["Q06"].sample[0]["ret"] == pytest.approx(0.32)
    assert results["Q06"].severity is Severity.WARN
    # exactly 30% is not above the threshold
    eq, previous = session(eq_row(DAY, 3, "65.00", "50.00", **calm), drop=2)
    assert failed(all_row_checks(eq, previous)) == []


@pytest.mark.parametrize(
    ("opened", "found"), [("39.49", True), ("39.50", False), ("60.50", False), ("60.51", True)]
)
def test_q06_no_price_band_lets_a_share_open_that_far_away(opened: str, found: bool) -> None:
    row = eq_row(DAY, 3, "50.00", "50.00", open=D(opened), high=D("61.00"), low=D("39.00"))
    assert failed(all_row_checks(*session(row, drop=2))) == ["Q06"] * found
    explained = q.q06_jump(*session(row, drop=2), DAY, {3}, EQ)
    assert not explained.failed


def test_q06_judges_only_the_configured_series_and_skips_listings() -> None:
    previous = eq_table([*clean_previous(), eq_row(PREV, 8, "10.00", series="BE")])
    eq = eq_table(
        [
            *clean_day(),
            eq_row(DAY, 8, "20.00", "10.00", series="BE"),  # trade-for-trade: not judged
            eq_row(DAY, 9, "500.00", "100.00"),  # listed today: no earlier close
        ]
    )
    result = q.q06_jump(eq, previous, DAY, set(), EQ)
    assert (result.n_fail, result.n_checked) == (0, 3)


@pytest.mark.parametrize(
    "bad",
    [
        {"deliv_qty": 1001},  # above the volume of 1000
        {"deliv_qty": -1},
        {"deliv_pct": 100.5},
        {"deliv_pct": -0.1},
    ],
)
def test_q07_delivery_out_of_range(bad: dict) -> None:
    results = all_row_checks(*session(eq_row(DAY, 9, "61.00", **bad)))
    assert failed(results) == ["Q07"]
    assert results["Q07"].blocks


def test_q08_unmapped_rows_warn_when_few_and_block_when_many() -> None:
    none = q.q08_unmapped(DAY, 2500, [], EQ)
    assert (none.failed, none.n_checked) == (False, 2500)
    one = q.q08_unmapped(DAY, 2499, [{"symbol": "NEWCO", "series": "EQ", "miss": "NO_ISIN"}], EQ)
    assert (one.failed, one.severity, one.blocks) == (True, Severity.WARN, False)  # 0.04%
    assert one.sample[0]["symbol"] == "NEWCO"
    two = q.q08_unmapped(DAY, 2498, [{"symbol": "A"}, {"symbol": "B"}], EQ)
    assert two.blocks  # 0.08%
    assert not q.q08_unmapped(DAY, 0, [], EQ).judged


def test_q09_closes_on_the_two_exchanges_too_far_apart() -> None:
    eq, previous = session(eq_row(DAY, 2, "203.00", "200.00", exchange="BSE", series="A"))
    results = all_row_checks(eq, previous)
    assert failed(results) == ["Q09"]  # 198.00 on NSE against 203.00 on BSE
    assert results["Q09"].n_checked == 2
    gap = results["Q09"].sample[0]
    assert (gap["security_id"], gap["left_close"], gap["right_close"]) == (
        2,
        D("198.00"),
        D("203.00"),
    )
    assert gap["gap"] == pytest.approx(198 / 203 - 1)
    # within 2% passes; an NSE series outside the list is not compared
    eq, previous = session(eq_row(DAY, 2, "201.00", "200.00", exchange="BSE", series="A"))
    assert failed(all_row_checks(eq, previous)) == []
    eq = eq_table(
        [
            eq_row(DAY, 5, "10.00", series="BE"),
            eq_row(DAY, 5, "20.00", exchange="BSE", series="T"),
        ]
    )
    assert not q.q09_cross_exchange(eq, DAY, EQ).judged
