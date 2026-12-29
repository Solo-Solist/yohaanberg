"""P1-09: factor arithmetic of spec 02 s6.3, with the spec's worked examples."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.data.corpactions import factors as f

D = Decimal


def test_split_ten_to_two() -> None:
    result = f.split_factors(D(10), D(2))
    assert (result.price, result.share, result.method) == (D("0.2"), D(5), "FV_RATIO")


def test_kotak_split_five_to_one() -> None:
    # AT-05: KOTAKBANK Rs 5 -> Re 1 from 2026-01-14 gives r = 0.2.
    assert f.split_factors(D(5), D(1)).price == D("0.2")


def test_consolidation_one_to_ten() -> None:
    result = f.split_factors(D(1), D(10))
    assert (result.price, result.share) == (D(10), D("0.1"))


def test_gensol_bonus_two_for_one() -> None:
    # AT-04: "Bonus 2:1" gives r = 0.333333 and m = 3.
    result = f.bonus_factors(D(2), D(1))
    assert round(result.price, 6) == D("0.333333")
    assert (result.share, result.method) == (D(3), "BONUS_RATIO")


def test_rights_terp() -> None:
    # 1:4 at 80 against a cum close of 100: TERP = (4*100 + 80) / 5 = 96.
    result = f.rights_factors(D(1), D(4), D(80), D(100))
    assert (result.price, result.share, result.method) == (D("0.96"), D(1), "TERP")
    # A rights price at or above the market has no value: no adjustment.
    assert f.rights_factors(D(1), D(4), D(100), D(100)).price == 1


def test_dividend() -> None:
    result = f.dividend_factors(D(10), D(500))
    assert (result.price, result.method) == (D("0.98"), "DIV_CLOSE")
    with pytest.raises(f.FactorError, match="not below the close"):
        f.dividend_factors(D(500), D(500))


def test_ril_jfs_demerger_from_the_special_pre_open_session() -> None:
    # AT-03: previous close 2841.85, discovered 2580.00 on 2023-07-20.
    # https://www.businesstoday.in/markets/company-stock/story/ril-share-price-settles-at-rs-2580-in-special-pre-open-session-jio-financial-at-rs-26185-390530-2023-07-20
    result = f.demerger_factors_preopen(D("2580.00"), D("2841.85"))
    assert round(result.price, 6) == D("0.907859")
    assert result.method == "SPECIAL_PREOPEN"
    assert round(D("2841.85") * result.price, 2) == D("2580.00")
    assert D("2841.85") - D("2580.00") == D("261.85")  # implied JFS value per RIL share


def test_demerger_from_the_childs_first_close() -> None:
    result = f.demerger_factors_child_close(D(1000), D(150), D("0.5"))
    assert (result.price, result.method) == (D("0.925"), "CHILD_FIRST_CLOSE")
    with pytest.raises(f.FactorError):
        f.demerger_factors_child_close(D(100), D(150), D(1))


@pytest.mark.parametrize(
    "call",
    [
        lambda: f.split_factors(D(0), D(1)),
        lambda: f.bonus_factors(D(1), D(-1)),
        lambda: f.rights_factors(D(1), D(1), D(0), D(10)),
        lambda: f.dividend_factors(D(0), D(10)),
        lambda: f.demerger_factors_preopen(D(10), D(0)),
    ],
)
def test_non_positive_terms_are_refused(call: object) -> None:
    with pytest.raises(f.FactorError):
        call()  # type: ignore[operator]


def test_price_gap_confirmation() -> None:
    expected = f.bonus_factors(D(2), D(1)).price
    # The exchange's adjusted previous close on the ex-date over the last cum close.
    assert f.confirms(expected, f.observed_ratio(D("700.05"), D("2100.00")))
    assert not f.confirms(expected, f.observed_ratio(D("1050.00"), D("2100.00")))  # was 1:1
    assert f.confirms(D("0.2"), D("0.2009"))
    assert not f.confirms(D("0.2"), D("0.2011"))


def test_plausibility_rule() -> None:
    assert f.plausible(D("0.2"))
    assert not f.plausible(D(10))  # above 1 without being a consolidation
    assert f.plausible(D(10), consolidation=True)
    assert not f.plausible(D(51), consolidation=True)
    assert not f.plausible(D(0))


@given(st.integers(1, 50), st.integers(1, 50))
def test_bonus_price_and_share_factors_are_reciprocal(new: int, old: int) -> None:
    result = f.bonus_factors(D(new), D(old))
    assert abs(result.price * result.share - 1) < D("1E-12")
    assert 0 < result.price < 1


@given(st.integers(1, 1000), st.integers(1, 1000))
def test_split_factors_are_reciprocal(old: int, new: int) -> None:
    result = f.split_factors(D(old), D(new))
    assert abs(result.price * result.share - 1) < D("1E-10")
