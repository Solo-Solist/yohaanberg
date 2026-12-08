"""Q10 to Q13: a clean F&O session passes, one injected bad row trips exactly its rule."""

from __future__ import annotations

import datetime as dt

import pyarrow as pa
import pytest

from bt.data.quality import fo_checks as q
from bt.data.quality.result import CheckResult, Severity
from tests.unit.quality.dq_fixtures import (
    CONFIG,
    DAY,
    PREV,
    clean_fo_day,
    clean_fo_previous,
    fo_row,
    fo_table,
)

FO = CONFIG.fo_eod


def checks(day_rows: list[dict], previous_rows: list[dict] | None = None) -> dict[str, CheckResult]:
    fo = fo_table(day_rows)
    previous = fo_table(clean_fo_previous() if previous_rows is None else previous_rows)
    results = [
        q.q10_contract_terms(fo, DAY),
        q.q11_open_interest(fo, previous, DAY),
        q.q12_basis(fo, DAY, FO),
        q.q13_parity(fo, DAY, FO),
    ]
    return {r.check_id: r for r in results}


def failed(results: dict[str, CheckResult]) -> list[str]:
    return [check_id for check_id, r in results.items() if r.failed]


def test_a_clean_session_passes() -> None:
    results = checks(clean_fo_day())
    assert failed(results) == []
    assert {k: r.n_checked for k, r in results.items()} == {
        "Q10": 6,
        "Q11": 2,  # contracts present on both sessions
        "Q12": 2,  # the two futures
        "Q13": 1,  # one underlying with a future and an option pair
    }
    assert [r.severity for r in results.values()] == [
        Severity.BLOCK,
        Severity.WARN,
        Severity.WARN,
        Severity.INFO,
    ]


@pytest.mark.parametrize(
    "bad",
    [
        fo_row(9, "FUTIDX", "22000.00", expiry=PREV),  # traded after it expired
        fo_row(9, "OPTIDX", "10.00", strike="0", option_type="CE"),
        fo_row(9, "OPTIDX", "10.00", strike=None, option_type="CE"),
        fo_row(9, "OPTIDX", "10.00", strike="22000", option_type=None),
        fo_row(9, "FUTIDX", "22000.00", strike="22000"),
        fo_row(9, "FUTIDX", "22000.00", option_type="CE"),
    ],
)
def test_q10_bad_contract_terms(bad: dict) -> None:
    bad["underlying_symbol"] = "BANKNIFTY"  # keep the Nifty parity pair as it is
    results = checks([*clean_fo_day(), bad])
    assert failed(results) == ["Q10"]
    assert results["Q10"].blocks
    assert results["Q10"].sample[0]["contract_id"] == 9


def test_q10_a_contract_may_trade_on_its_expiry_day() -> None:
    last_day = fo_row(9, "FUTSTK", "500.00", underlying="TCS", expiry=DAY, underlying_price="500")
    assert failed(checks([*clean_fo_day(), last_day])) == []


def test_q11_open_interest_change_that_does_not_add_up() -> None:
    rows = clean_fo_day()
    rows[0] = fo_row(1, "FUTIDX", "22100.00", oi=1000, oi_change=150)  # 900 -> 1000 is +100
    results = checks(rows)
    assert failed(results) == ["Q11"]
    bad = results["Q11"].sample[0]
    assert (bad["contract_id"], bad["previous_oi"], bad["oi_change"], bad["observed_change"]) == (
        1,
        900,
        150,
        100,
    )
    assert results["Q11"].severity is Severity.WARN


def test_q11_is_not_judged_when_no_contract_was_there_the_day_before() -> None:
    result = q.q11_open_interest(fo_table(clean_fo_day()), fo_table([]), DAY)
    assert (result.failed, result.judged) == (False, False)


def test_q12_futures_too_far_from_the_underlying() -> None:
    rows = clean_fo_day()
    rows[5] = fo_row(6, "FUTSTK", "1101.00", underlying="INFY", underlying_price="1000.00")
    results = checks(rows)
    assert failed(results) == ["Q12"]
    assert results["Q12"].sample[0]["basis"] == pytest.approx(0.101)
    # a stock future may be 10% away, an index future only 5%
    rows[5] = fo_row(6, "FUTSTK", "1090.00", underlying="INFY", underlying_price="1000.00")
    assert failed(checks(rows)) == []
    index = [fo_row(1, "FUTIDX", "23320.00", underlying_price="22000.00")]  # +6%
    assert q.q12_basis(fo_table(index), DAY, FO).n_fail == 1


def test_q12_takes_the_underlying_close_from_outside_when_the_file_has_none() -> None:
    rows = [
        fo_row(1, "FUTIDX", "22100.00", underlying_price=None),
        fo_row(2, "FUTSTK", "1200.00", underlying="INFY", underlying_price=None),
        fo_row(3, "FUTSTK", "300.00", underlying="NEWCO", underlying_price=None),
    ]
    alone = q.q12_basis(fo_table(rows), DAY, FO)
    assert (alone.failed, alone.judged, alone.note) == (
        False,
        False,
        "3 futures without an underlying close",
    )
    closes = pa.table({"underlying_symbol": ["NIFTY", "INFY"], "close": [22000.0, 1000.0]})
    helped = q.q12_basis(fo_table(rows), DAY, FO, underlying_closes=closes)
    assert (helped.n_fail, helped.n_checked) == (1, 2)
    assert helped.sample[0]["underlying_symbol"] == "INFY"
    assert helped.note == "1 futures without an underlying close"


def test_q13_put_call_parity_at_the_money() -> None:
    rows = clean_fo_day()
    rows[2] = fo_row(3, "OPTIDX", "30.00", strike="22100", option_type="PE")  # C - P = 300, F = K
    results = checks(rows)
    assert failed(results) == ["Q13"]
    bad = results["Q13"].sample[0]
    assert (bad["underlying_symbol"], bad["strike"], bad["future"]) == ("NIFTY", 22100.0, 22100.0)
    assert bad["gap"] == pytest.approx(300 / 22100)
    assert results["Q13"].severity is Severity.INFO
    assert not results["Q13"].blocks


def test_q13_picks_the_nearest_future_and_the_strike_nearest_to_it() -> None:
    far = dt.date(2024, 4, 25)
    rows = [
        *clean_fo_day(),
        # next month: a pair that breaks parity badly, but it is not the near month
        fo_row(20, "FUTIDX", "22300.00", expiry=far),
        fo_row(21, "OPTIDX", "900.00", expiry=far, strike="22300", option_type="CE"),
        fo_row(22, "OPTIDX", "10.00", expiry=far, strike="22300", option_type="PE"),
    ]
    result = q.q13_parity(fo_table(rows), DAY, FO)
    assert (result.n_fail, result.n_checked) == (0, 1)
    # the 21500 pair is in the money by 600: C - P = 590 against (F - K) * DF, within 1%
    only_itm = [r for r in clean_fo_day() if r["contract_id"] not in (2, 3)]
    itm = q.q13_parity(fo_table(only_itm), DAY, FO)
    assert (itm.n_fail, itm.n_checked) == (0, 1)


def test_q13_ignores_options_that_did_not_trade_and_american_ones() -> None:
    rows = clean_fo_day()
    rows[2] = fo_row(3, "OPTIDX", "30.00", strike="22100", option_type="PE", contracts=0)
    # the stale put is left out, so the pair at 21500 is the one judged
    result = q.q13_parity(fo_table(rows), DAY, FO)
    assert (result.n_fail, result.n_checked) == (0, 1)
    american = [
        fo_row(1, "FUTSTK", "100.00", underlying="OLDCO"),
        fo_row(2, "OPTSTK", "50.00", underlying="OLDCO", strike="100", option_type="CA"),
        fo_row(3, "OPTSTK", "1.00", underlying="OLDCO", strike="100", option_type="PA"),
    ]
    assert not q.q13_parity(fo_table(american), DAY, FO).judged
