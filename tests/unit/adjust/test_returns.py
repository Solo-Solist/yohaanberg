from __future__ import annotations

import datetime as dt

import pytest

from bt.data.adjust.prices import PriceBook
from bt.data.adjust.returns import TOTAL_RETURN_SCHEMA, total_return_table, total_returns
from bt.data.corpactions import factors
from bt.data.corpactions.subject import CaType
from tests.unit.adjust.adjust_fixtures import (
    RIL,
    RIL_CUM_CLOSE,
    RIL_DISCOVERED,
    RIL_EX,
    D,
    closes,
    eod,
    event,
    row,
)

START = dt.date(2024, 3, 4)  # a Monday
EX = dt.date(2024, 3, 5)


def book(rows: list[dict[str, object]]) -> PriceBook:
    return PriceBook.from_table(eod(rows))


def test_plain_returns_and_the_index_start_at_one() -> None:
    rows = total_returns(book(closes(7, START, ["100.00", "110.00", "99.00"])), []).rows
    assert [r.ret for r in rows] == [None, pytest.approx(0.10), pytest.approx(-0.10)]
    assert [r.tri for r in rows] == pytest.approx([1.0, 1.10, 0.99])
    assert rows[0].ret_ex_dividend is None
    assert rows[1].stale_days is None  # no calendar given


def test_a_split_is_not_a_loss() -> None:
    split = factors.split_factors(D(10), D(2))
    rows = total_returns(
        book(closes(7, START, ["1000.00", "202.00"])),
        [event(7, CaType.SPLIT, EX, r=split.price, m=split.share)],
    ).rows
    assert rows[1].ret == pytest.approx(0.01)
    assert rows[1].share_multiplier == D(5)


def test_a_dividend_is_part_of_the_return() -> None:
    rows = total_returns(
        book(closes(7, START, ["500.00", "492.00"])),
        [event(7, CaType.DIVIDEND, EX, cash="10")],  # no factor needed
    ).rows
    assert rows[1].ret == pytest.approx((492 + 10) / 500 - 1)
    assert rows[1].ret_ex_dividend == pytest.approx(492 / 500 - 1)
    assert rows[1].cash == D(10)


def test_dividends_on_one_day_add_up_and_a_factor_stands_in_for_a_missing_amount() -> None:
    rows = total_returns(
        book(closes(7, START, ["500.00", "480.00"])),
        [
            event(7, CaType.DIVIDEND, EX, cash="8"),
            event(7, CaType.SPECIAL_DIVIDEND, EX, r="0.98"),  # 2% of 500
        ],
    ).rows
    assert rows[1].cash == D("18.00")
    assert rows[1].ret == pytest.approx((480 + 18) / 500 - 1)


def test_ril_holder_keeps_the_value_of_the_demerged_business() -> None:
    computed = factors.demerger_factors_preopen(RIL_DISCOVERED, RIL_CUM_CLOSE)
    demerger = event(
        RIL, CaType.DEMERGER, RIL_EX, r=computed.price, m=computed.share, status="manual_override"
    )
    prices = closes(RIL, dt.date(2023, 7, 19), [str(RIL_CUM_CLOSE), "2619.80"])
    rows = total_returns(book(prices), [demerger]).rows
    assert float(rows[1].carved_value) == pytest.approx(261.85, abs=0.001)  # implied JFS value
    assert rows[1].ret == pytest.approx((2619.80 + 261.85) / 2841.85 - 1, abs=1e-9)
    naive = 2619.80 / 2841.85 - 1
    assert naive < -0.07 < 0 < rows[1].ret  # the raw price alone shows a loss that never was


def test_rights_follow_the_price_factor() -> None:
    rights = factors.rights_factors(D(1), D(4), D(100), D(200))  # TERP 180, r = 0.9
    rows = total_returns(
        book(closes(7, START, ["200.00", "181.80"])),
        [event(7, CaType.RIGHTS, EX, r=rights.price, m=rights.share)],
    ).rows
    assert rows[1].ret == pytest.approx(181.80 / 180 - 1)
    assert rows[1].rights_factor == D("0.9")


def test_split_and_dividend_on_one_day() -> None:
    rows = total_returns(
        book(closes(7, START, ["1000.00", "198.00"])),
        [
            event(7, CaType.SPLIT, EX, r="0.2", m="5"),
            event(7, CaType.DIVIDEND, EX, cash="10"),  # per pre-event share
        ],
    ).rows
    assert rows[1].ret == pytest.approx((198 * 5 + 10) / 1000 - 1)


def test_a_gap_in_trading_spans_the_ex_date_and_is_flagged() -> None:
    sessions = [START + dt.timedelta(days=i) for i in range(5)]  # Monday to Friday
    prices = [row(sessions[0], 7, "100.00"), row(sessions[4], 7, "51.00")]
    result = total_returns(
        book(prices),
        [event(7, CaType.BONUS, sessions[2], r="0.5", m="2")],  # ex-date on a missed session
        sessions={"NSE": sessions},
    )
    assert result.rows[0].stale_days == 0
    assert result.rows[1].stale_days == 3
    assert result.rows[1].ret == pytest.approx(0.02)


def test_actions_that_cannot_enter_a_return_are_reported() -> None:
    no_amount = event(7, CaType.DIVIDEND, EX)
    no_factor = event(7, CaType.RIGHTS, EX)
    pending = event(7, CaType.BONUS, EX, r="0.5", m="2", status="pending_review")
    before_series = event(7, CaType.BONUS, START, r="0.5", m="2")
    result = total_returns(
        book(closes(7, START, ["100.00", "101.00"])),
        [no_amount, no_factor, pending, before_series],
    )
    assert result.rows[1].ret == pytest.approx(0.01)
    assert {e.ca_type for e in result.skipped} == {CaType.DIVIDEND, CaType.RIGHTS}


def test_each_exchange_gets_its_own_series() -> None:
    prices = closes(7, START, ["100.00", "110.00"]) + closes(
        7, START, ["100.10", "109.90"], exchange="BSE", series="A"
    )
    rows = total_returns(book(prices), [event(7, CaType.DIVIDEND, EX, cash="1")]).rows
    assert [(r.exchange, r.trade_date) for r in rows] == [
        ("BSE", START),
        ("BSE", EX),
        ("NSE", START),
        ("NSE", EX),
    ]
    assert rows[1].ret == pytest.approx((109.90 + 1) / 100.10 - 1)
    assert rows[3].ret == pytest.approx(0.11)


def test_table_has_the_derived_schema_sorted_by_series_and_date() -> None:
    result = total_returns(
        book(closes(8, START, ["10.00", "11.00"]) + closes(7, START, ["100.00", "110.00"])), []
    )
    table = total_return_table(result.rows[::-1])
    assert table.schema.equals(TOTAL_RETURN_SCHEMA)
    assert table.column("security_id").to_pylist() == [7, 7, 8, 8]
    assert table.column("ret").to_pylist() == [None, pytest.approx(0.1), None, pytest.approx(0.1)]
    assert table.column("close").to_pylist()[0] == D("100.0000")
