"""P1-07: legacy and UDiFF F&O bhavcopy parsers."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal

import pytest

from bt.data.connectors.config import load_sources
from bt.data.parsers.common import BhavcopyFormatError, Reason, WrongTradeDateError
from bt.data.parsers.fo_bhavcopy import (
    LEGACY_COLUMNS,
    UDIFF_COLUMNS,
    FoFormat,
    FoParseResult,
    parse_fo_legacy,
    parse_fo_udiff,
    route_fo_format,
)
from tests.conftest import CONFIG_DIR
from tests.unit.data.bhavcopy_fixtures import zipped
from tests.unit.data.fo_fixtures import (
    BEFORE_REVISION,
    FIRST_NEW_SESSION,
    FO_LEGACY_HEADER,
    FO_UDIFF_HEADER,
    INSTRUMENT_TYPES,
    MONTHLY_DEC,
    MONTHLY_FEB,
    MONTHLY_JAN,
    MONTHLY_NOV,
    NEW_LOT,
    OLD_LOT,
    QUARTERLY_MAR,
    REVISION_DAY,
    WEEKLY_NEW,
    WEEKLY_OLD,
    FoTruth,
    fo_legacy_csv,
    fo_legacy_line,
    fo_udiff_csv,
    fo_udiff_line,
    future,
    nifty_day,
    option,
)

LEGACY_DAY = dt.date(2024, 7, 5)
UDIFF_DAY = dt.date(2024, 7, 8)
JUL = dt.date(2024, 7, 25)
AUG = dt.date(2024, 8, 29)
TRUTHS = [
    future("NIFTY", JUL, 25, token=35001),
    future("NIFTY", AUG, 25, token=35002),
    option("NIFTY", JUL, "24000", "CE", 25, token=40001),
    option("NIFTY", JUL, "24000", "PE", 25, token=40002),
    future("SYNSTK", JUL, 550, token=50001, price="812.40"),
    option("SYNSTK", JUL, "820", "CE", 550, token=50002, price="14.05"),
    option("SYNSTK", JUL, "817.5", "PE", 550, token=50003, price="9.95"),
]


def udiff(text: str, day: dt.date = UDIFF_DAY, volume_unit: str = "quantity") -> FoParseResult:
    assert volume_unit in ("quantity", "contracts")
    return parse_fo_udiff(
        text.encode(),
        day,
        instrument_types=INSTRUMENT_TYPES,
        volume_unit=volume_unit,  # type: ignore[arg-type]
    )


def legacy(text: str, day: dt.date = LEGACY_DAY) -> FoParseResult:
    return parse_fo_legacy(text.encode(), day)


def _check(result: FoParseResult, truths: list[FoTruth], *, has_lot: bool) -> None:
    assert result.reconciles
    assert not result.quarantined
    rows = result.by_key()
    assert set(rows) == {t.key for t in truths}
    for t in truths:
        row = rows[t.key]
        assert (row.open, row.high, row.low, row.close) == (t.open, t.high, t.low, t.close)
        assert row.settle_price == t.settle
        assert (row.oi, row.oi_change) == (t.oi, t.oi_change)
        assert row.contracts == t.contracts
        assert row.exchange == "NSE"
        if has_lot:
            assert row.lot_size == t.lot
            assert row.quantity == t.contracts * t.lot
            assert row.turnover_inr == t.turnover
            assert row.underlying_price == t.underlying
            assert row.exch_token == t.token
        else:
            assert row.lot_size is None
            assert row.quantity is None
            assert row.exch_token is None
            # VAL_INLAKH carries two decimals: Rs 1,000 resolution.
            assert abs(row.turnover_inr - t.turnover) <= 500


# --- legacy ----------------------------------------------------------------------------


def test_legacy_header_is_the_documented_one() -> None:
    assert tuple(FO_LEGACY_HEADER.rstrip(",").split(",")) == LEGACY_COLUMNS


def test_parses_a_legacy_file_from_a_zip() -> None:
    payload = zipped("fo05JUL2024bhav.csv", fo_legacy_csv(LEGACY_DAY, TRUTHS))
    result = parse_fo_legacy(payload, LEGACY_DAY)
    assert result.source_format is FoFormat.LEGACY
    _check(result, TRUTHS, has_lot=False)
    assert result.stats["instrument_types"] == {
        "FUTIDX": 2, "FUTSTK": 1, "OPTIDX": 2, "OPTSTK": 2,
    }  # fmt: skip
    assert result.stats["underlyings"] == 2


def test_legacy_turnover_is_converted_from_lakhs() -> None:
    row = legacy(fo_legacy_csv(LEGACY_DAY, TRUTHS[:1])).rows[0]
    lakhs = (TRUTHS[0].turnover / 100000).quantize(Decimal("0.01"))
    assert row.turnover_inr == lakhs * 100000


def test_futures_have_no_strike_and_options_need_one() -> None:
    rows = legacy(fo_legacy_csv(LEGACY_DAY, TRUTHS)).rows
    futures = [r for r in rows if not r.is_option]
    assert futures
    assert all(r.strike is None and r.option_type is None for r in futures)
    options = [r for r in rows if r.is_option]
    assert options
    assert all(r.strike is not None and r.option_type in {"CE", "PE"} for r in options)
    assert {r.strike for r in options} == {
        Decimal("24000.0000"), Decimal("820.0000"), Decimal("817.5000"),
    }  # fmt: skip


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (("FUTIDX,NIFTY", "FUTXXX,NIFTY"), Reason.UNKNOWN_INSTRUMENT),
        ((",0,XX,", ",24000,XX,"), Reason.BAD_CONTRACT),  # a future with a strike
        ((",0,XX,", ",0,CE,"), Reason.BAD_CONTRACT),  # a future with an option type
        (("25-JUL-2024", "25-JLY-2024"), Reason.BAD_DATE),
    ],
)
def test_legacy_bad_rows_are_quarantined(change: tuple[str, str], reason: Reason) -> None:
    good = fo_legacy_line(LEGACY_DAY, TRUTHS[0])
    bad = good.replace(*change, 1)
    assert bad != good
    other = fo_legacy_line(LEGACY_DAY, TRUTHS[1])
    result = legacy("\n".join([FO_LEGACY_HEADER, bad, other]) + "\n")
    assert result.reconciles
    assert [q.reason for q in result.quarantined] == [reason]
    assert len(result.rows) == 1


@pytest.mark.parametrize("terms", [",24000,XX,", ",0,CE,", ",24000,ZZ,", ",-5,CE,"])
def test_legacy_option_with_bad_terms_is_quarantined(terms: str) -> None:
    good = fo_legacy_line(LEGACY_DAY, TRUTHS[2])
    bad = good.replace(",24000,CE,", terms, 1)
    assert bad != good
    other = fo_legacy_line(LEGACY_DAY, TRUTHS[0])
    result = legacy("\n".join([FO_LEGACY_HEADER, bad, other]) + "\n")
    assert [q.reason for q in result.quarantined] in ([Reason.BAD_CONTRACT], [Reason.BAD_NUMBER])
    assert result.reconciles


def test_legacy_negative_change_in_oi_is_kept() -> None:
    row = legacy(fo_legacy_csv(LEGACY_DAY, TRUTHS[:1])).rows[0]
    assert row.oi_change == TRUTHS[0].oi_change < 0


def test_legacy_american_option_types_are_accepted() -> None:
    american = replace(TRUTHS[5], option="CA")
    result = legacy(fo_legacy_csv(LEGACY_DAY, [american]))
    assert result.rows[0].option_type == "CA"


def test_legacy_unknown_column_is_a_file_error() -> None:
    text = fo_legacy_csv(LEGACY_DAY, TRUTHS).replace("SETTLE_PR", "SETTLEMENT")
    with pytest.raises(BhavcopyFormatError, match="SETTLE"):
        legacy(text)


def test_legacy_file_for_another_day_is_rejected() -> None:
    with pytest.raises(WrongTradeDateError):
        legacy(fo_legacy_csv(dt.date(2024, 7, 4), TRUTHS))


# --- UDiFF -----------------------------------------------------------------------------


def test_udiff_header_is_the_34_documented_columns() -> None:
    names = FO_UDIFF_HEADER.split(",")
    assert tuple(names[:30]) == UDIFF_COLUMNS
    assert names[30:] == ["Rsvd1", "Rsvd2", "Rsvd3", "Rsvd4"]


def test_parses_a_udiff_file_from_a_zip() -> None:
    payload = zipped("BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv", fo_udiff_csv(UDIFF_DAY, TRUTHS))
    result = parse_fo_udiff(
        payload, UDIFF_DAY, instrument_types=INSTRUMENT_TYPES, volume_unit="quantity"
    )
    assert result.source_format is FoFormat.UDIFF
    _check(result, TRUTHS, has_lot=True)
    assert result.stats["fin_instrm_tp"] == {"IDF": 2, "IDO": 2, "STF": 1, "STO": 2}
    assert result.stats["volume_not_multiple_of_lot"] == 0
    assert result.stats["expiry_shifted"] == 0


def test_udiff_volume_as_contracts_gives_the_same_rows() -> None:
    as_quantity = udiff(fo_udiff_csv(UDIFF_DAY, TRUTHS))
    as_contracts = udiff(
        fo_udiff_csv(UDIFF_DAY, TRUTHS, volume_unit="contracts"), volume_unit="contracts"
    )
    assert [r.content() for r in as_contracts.rows] == [r.content() for r in as_quantity.rows]


def test_udiff_wrong_volume_unit_shows_in_the_stats() -> None:
    # A file whose volume is a contract count, read as a quantity: most volumes are not
    # a whole number of lots, which is the evidence that the configured unit is wrong.
    result = udiff(fo_udiff_csv(UDIFF_DAY, TRUTHS, volume_unit="contracts"))
    assert result.reconciles
    assert result.stats["volume_not_multiple_of_lot"] == sum(
        1 for t in TRUTHS if t.contracts % t.lot
    )
    assert any(row.contracts is None for row in result.rows)


def test_udiff_actual_expiry_wins_over_the_nominal_one() -> None:
    nominal, actual = dt.date(2024, 7, 25), dt.date(2024, 7, 24)
    line = fo_udiff_line(UDIFF_DAY, TRUTHS[0], actual_expiry=actual)
    result = udiff("\n".join([FO_UDIFF_HEADER, line]) + "\n")
    assert TRUTHS[0].expiry == nominal
    assert result.rows[0].expiry_date == actual
    assert result.stats["expiry_shifted"] == 1


def test_udiff_unknown_instrument_code_is_quarantined_and_counted() -> None:
    good = fo_udiff_line(UDIFF_DAY, TRUTHS[0])
    bad = fo_udiff_line(UDIFF_DAY, TRUTHS[1]).replace(",IDF,", ",IDX,", 1)
    result = udiff("\n".join([FO_UDIFF_HEADER, good, bad]) + "\n")
    assert [q.reason for q in result.quarantined] == [Reason.UNKNOWN_INSTRUMENT]
    assert result.stats["fin_instrm_tp"] == {"IDF": 1, "IDX": 1}
    assert result.reconciles


def test_udiff_rows_of_another_segment_are_quarantined() -> None:
    good = fo_udiff_line(UDIFF_DAY, TRUTHS[0])
    bad = fo_udiff_line(UDIFF_DAY, TRUTHS[1], segment="CM")
    result = udiff("\n".join([FO_UDIFF_HEADER, good, bad]) + "\n")
    assert [q.reason for q in result.quarantined] == [Reason.WRONG_SEGMENT]


def test_udiff_zero_lot_is_quarantined() -> None:
    good = fo_udiff_line(UDIFF_DAY, TRUTHS[0])
    bad = fo_udiff_line(UDIFF_DAY, replace(TRUTHS[1], lot=0))
    result = udiff("\n".join([FO_UDIFF_HEADER, good, bad]) + "\n")
    assert [q.reason for q in result.quarantined] == [Reason.BAD_NUMBER]


def test_udiff_same_contract_twice_with_different_numbers_is_quarantined() -> None:
    first = fo_udiff_line(UDIFF_DAY, TRUTHS[0])
    second = fo_udiff_line(UDIFF_DAY, replace(TRUTHS[0], oi=1))
    other = fo_udiff_line(UDIFF_DAY, TRUTHS[1])
    result = udiff("\n".join([FO_UDIFF_HEADER, first, second, other]) + "\n")
    assert [q.reason for q in result.quarantined] == [Reason.DUPLICATE_CONFLICT] * 2
    assert len(result.rows) == 1
    assert result.reconciles


def test_udiff_exact_duplicate_is_dropped_once() -> None:
    line = fo_udiff_line(UDIFF_DAY, TRUTHS[0])
    result = udiff("\n".join([FO_UDIFF_HEADER, line, line]) + "\n")
    assert len(result.rows) == 1
    assert result.duplicates_dropped == 1
    assert result.reconciles


def test_udiff_wrong_column_count_is_a_file_error() -> None:
    text = fo_udiff_csv(UDIFF_DAY, TRUTHS).replace(",Rsvd4", "")
    with pytest.raises(BhavcopyFormatError):
        udiff(text)


def test_expired_contracts_are_counted_not_dropped() -> None:
    stale = future("NIFTY", dt.date(2024, 6, 27), 25, token=1)
    result = udiff(fo_udiff_csv(UDIFF_DAY, [stale, TRUTHS[0]]))
    assert len(result.rows) == 2
    assert result.stats["expired_contracts"] == 1


# --- legacy and UDiFF describe the same contracts --------------------------------------


def test_both_formats_give_the_same_contract_keys_and_prices() -> None:
    a = legacy(fo_legacy_csv(LEGACY_DAY, TRUTHS)).by_key()
    b = udiff(fo_udiff_csv(LEGACY_DAY, TRUTHS), day=LEGACY_DAY).by_key()
    assert set(a) == set(b)
    for key, row in a.items():
        other = b[key]
        assert (row.open, row.high, row.low, row.close, row.settle_price) == (
            other.open, other.high, other.low, other.close, other.settle_price,
        )  # fmt: skip
        assert (row.oi, row.oi_change, row.contracts) == (
            other.oi,
            other.oi_change,
            other.contracts,
        )


# --- lot sizes and expiries around the November 2024 revision (P1-07 acceptance) -------


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (
            BEFORE_REVISION,
            {MONTHLY_NOV: 25, WEEKLY_OLD: 25, MONTHLY_DEC: 25, MONTHLY_JAN: 25, QUARTERLY_MAR: 25},
        ),
        (
            FIRST_NEW_SESSION,
            {
                MONTHLY_NOV: 25, WEEKLY_OLD: 25, MONTHLY_DEC: 25, WEEKLY_NEW: 75,
                MONTHLY_JAN: 25, MONTHLY_FEB: 75, QUARTERLY_MAR: 25,
            },
        ),
        (
            REVISION_DAY,
            {MONTHLY_DEC: 25, WEEKLY_NEW: 75, MONTHLY_JAN: 25, MONTHLY_FEB: 75, QUARTERLY_MAR: 25},
        ),
        (
            dt.date(2024, 12, 27),
            {WEEKLY_NEW: 75, MONTHLY_JAN: 25, MONTHLY_FEB: 75, QUARTERLY_MAR: 75},
        ),
    ],
)  # fmt: skip
def test_nifty_lots_and_expiries_match_the_published_revision(
    day: dt.date, expected: dict[dt.date, int]
) -> None:
    result = udiff(fo_udiff_csv(day, nifty_day(day)), day=day)
    assert result.reconciles
    assert not result.quarantined
    assert result.lot_sizes("NIFTY") == expected
    assert result.expiries("NIFTY") == sorted(expected)
    assert set(expected.values()) <= {OLD_LOT, NEW_LOT}


def test_two_lot_sizes_for_one_expiry_is_an_error() -> None:
    day = FIRST_NEW_SESSION
    truths = nifty_day(day)
    truths[0] = replace(truths[0], lot=50)
    result = udiff(fo_udiff_csv(day, truths), day=day)
    with pytest.raises(BhavcopyFormatError, match="several lot sizes"):
        result.lot_sizes("NIFTY")


# --- routing and configuration ---------------------------------------------------------


def test_router_switches_on_the_configured_date() -> None:
    config = load_sources(CONFIG_DIR)
    switch = config.routing.fo_udiff_switch_date
    assert switch == dt.date(2024, 7, 8)
    assert route_fo_format(dt.date(2024, 7, 5), switch) is FoFormat.LEGACY
    assert route_fo_format(switch, switch) is FoFormat.UDIFF


def test_configured_sources_and_codes() -> None:
    config = load_sources(CONFIG_DIR)
    _, legacy_path = config.url_for(FoFormat.LEGACY.value, dt.date(2024, 7, 5))
    assert legacy_path == "/content/historical/DERIVATIVES/2024/JUL/fo05JUL2024bhav.csv.zip"
    _, udiff_path = config.url_for(FoFormat.UDIFF.value, UDIFF_DAY)
    assert udiff_path == "/content/fo/BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip"
    assert not config.sources[FoFormat.LEGACY.value].covers(UDIFF_DAY)
    assert not config.sources[FoFormat.UDIFF.value].covers(dt.date(2024, 7, 5))
    fmt = config.formats.fo_udiff
    assert dict(fmt.instrument_types) == INSTRUMENT_TYPES
    assert fmt.volume_unit == "quantity"


@pytest.mark.parametrize("value", ["abc", "1.5", "NaN"])
def test_change_in_oi_must_be_a_whole_number(value: str) -> None:
    good = fo_legacy_line(LEGACY_DAY, TRUTHS[1])
    fields = fo_legacy_line(LEGACY_DAY, TRUTHS[0]).split(",")
    fields[13] = value  # CHG_IN_OI
    result = legacy("\n".join([FO_LEGACY_HEADER, ",".join(fields), good]) + "\n")
    assert [q.reason for q in result.quarantined] == [Reason.BAD_NUMBER]
    assert result.reconciles
