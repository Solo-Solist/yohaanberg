"""P4-03: the small daily files of NSE next to the bhavcopy."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from bt.data.connectors.config import load_sources
from bt.data.parsers import common
from bt.data.parsers.common import BhavcopyFormatError, Reason, WrongTradeDateError
from bt.data.parsers.nse_daily import (
    ActionRow,
    BandHit,
    IndexRow,
    SizeRow,
    parse_actions,
    parse_band_hits,
    parse_fo_ban,
    parse_index_closes,
    parse_index_levels,
    parse_index_members,
    parse_market_cap,
    parse_price_bands,
    parse_surveillance,
)
from tests.conftest import CONFIG_DIR
from tests.unit.data.nse_fixtures import (
    HITS_HEADER,
    SURVEILLANCE_HEADER,
    Action,
    Share,
    actions_csv,
    band_hits_csv,
    bands_csv,
    bundle,
    fo_ban_csv,
    index_closes_csv,
    levels_of,
    market_cap_csv,
    members_csv,
    pr_bundle,
    prices_csv,
    surveillance_csv,
)

DAY = dt.date(2026, 6, 1)
SHARES = [
    Share("AAA", "EQ", Decimal("120.55"), 250_000_000, "2"),
    Share("BBB", "BE", Decimal("9.30"), 1_000_000),
]


# ------------------------------------------------------------------------- the PR bundle


def test_market_cap_comes_out_of_the_bundle() -> None:
    """Without the three lines of totals at the end."""
    result = parse_market_cap(pr_bundle(DAY, SHARES), DAY)
    assert result.reconciles
    assert result.source_rows == 2
    assert result.rows == (
        SizeRow(
            DAY, "AAA", "EQ", "AAA Limited", Decimal(2), 250_000_000, Decimal("120.55"),
            Decimal("30137500000.00"), 2,
        ),
        SizeRow(
            DAY, "BBB", "BE", "BBB Limited", Decimal(10), 1_000_000, Decimal("9.3"),
            Decimal("9300000.00"), 3,
        ),
    )  # fmt: skip


@pytest.mark.parametrize(
    "stamp", ["01 Jun 2026", "01-JUN-2026", "01-06-2026", "1/6/2026", "2026-06-01"]
)
def test_dates_are_read_in_every_form_the_exchange_uses(stamp: str) -> None:
    text = market_cap_csv(DAY, SHARES).replace("01 Jun 2026", stamp)
    assert len(parse_market_cap(bundle({"mcap01062026.csv": text}), DAY).rows) == 2


def test_an_older_bundle_has_two_digits_for_the_year_and_may_have_a_folder() -> None:
    text = market_cap_csv(DAY, SHARES)
    assert len(parse_market_cap(bundle({"PR010626/MCAP010626.CSV": text}), DAY).rows) == 2


@pytest.mark.parametrize(
    ("files", "why"),
    [
        ({"mcap02062026.csv": "x"}, "0 files like mcap"),  # of another day
        ({"bh01062026.csv": "x"}, "0 files like mcap"),
        ({"mcap01062026.csv": "x", "old/mcap010626.csv": "x"}, "2 files like mcap"),
        ({"xmcap01062026.csv": "x"}, "0 files like mcap"),
    ],
)
def test_the_bundle_must_hold_the_file_of_the_day(files: dict[str, str], why: str) -> None:
    with pytest.raises(BhavcopyFormatError, match=why):
        parse_market_cap(bundle(files), DAY)


def test_a_file_that_is_not_a_zip_or_too_large_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(BhavcopyFormatError, match="corrupt zip"):
        parse_market_cap(b"PK not really", DAY)
    monkeypatch.setattr(common, "MAX_UNCOMPRESSED_BYTES", 50)
    with pytest.raises(BhavcopyFormatError, match="size limit"):
        parse_market_cap(pr_bundle(DAY, SHARES), DAY)


def test_only_a_total_may_be_without_a_series() -> None:
    others = [Share("CCC", "", Decimal(5)), Share("TOTAL", "EQ", Decimal(6))]
    text = market_cap_csv(DAY, [*SHARES, *others])
    result = parse_market_cap(bundle({"mcap01062026.csv": text}), DAY)
    assert [(q.line, q.reason) for q in result.quarantined] == [(4, Reason.MISSING_FIELD)]
    assert [row.symbol for row in result.rows if row.line == 5] == ["TOTAL"]
    assert result.reconciles


def test_market_cap_of_another_day_inside_the_right_name() -> None:
    text = market_cap_csv(DAY - dt.timedelta(days=3), SHARES)
    with pytest.raises(WrongTradeDateError):
        parse_market_cap(bundle({"mcap01062026.csv": text}), DAY)


def test_market_cap_rows_that_cannot_be_read_are_kept_apart() -> None:
    good, *_ = SHARES
    text = market_cap_csv(
        DAY, [good, Share("CCC", "EQ", Decimal(5)), Share("DDD", "EQ", Decimal(6))]
    )
    text = text.replace(
        "CCC Limited,Listed,01 Jun 2026,10,100000000", "CCC Limited,Listed,01 Jun 2026,10,"
    )
    text = text.replace("01 Jun 2026,DDD", "31-02-2026,DDD")
    result = parse_market_cap(bundle({"mcap01062026.csv": text}), DAY)
    assert [row.symbol for row in result.rows] == ["AAA"]
    assert [q.reason for q in result.quarantined] == [Reason.MISSING_FIELD, Reason.BAD_DATE]
    assert result.reconciles


def test_a_changed_header_stops_the_file() -> None:
    text = market_cap_csv(DAY, SHARES).replace("Issue Size", "Paid Up Shares")
    with pytest.raises(BhavcopyFormatError, match="missing columns"):
        parse_market_cap(bundle({"mcap01062026.csv": text}), DAY)


def test_band_hits() -> None:
    hits = [("AAA", "EQ", "H"), ("AAA", "EQ", "L"), ("BBB", "BE", "low"), ("CCC", "EQ", "?")]
    result = parse_band_hits(pr_bundle(DAY, SHARES, hits), DAY)
    assert result.rows == (
        BandHit(DAY, "AAA", "EQ", "HIGH", 2),
        BandHit(DAY, "AAA", "EQ", "LOW", 3),  # both on one day are two facts
        BandHit(DAY, "BBB", "BE", "LOW", 4),
    )
    assert [q.line for q in result.quarantined] == [5]


@pytest.mark.parametrize(
    ("header", "more"),
    [
        ("SYMBOL,SR,SECURITY,HIGH/LOW,INDEX FLAG", ",Y"),  # in 2011
        ("SYMBOL,SERIES,SECURITY,HIGH/LOW,INDEX FLAG", ""),  # 2012 to 2025: a name, no value
    ],
)
def test_band_hits_in_the_older_layouts(header: str, more: str) -> None:
    text = band_hits_csv([("AAA", "EQ", "H"), ("BBB", "BE", "L")])
    text = text.replace(HITS_HEADER, header).replace(",H\n", f",H{more}\n")
    result = parse_band_hits(bundle({"bh010626.csv": text}), DAY)
    assert [(row.symbol, row.side) for row in result.rows] == [("AAA", "HIGH"), ("BBB", "LOW")]
    assert not result.quarantined


def test_no_other_field_may_be_missing_in_a_line() -> None:
    text = band_hits_csv([("AAA", "EQ", "H"), ("BBB", "BE", "L")])
    result = parse_band_hits(bundle({"bh010626.csv": text.replace(",AAA Limited", "")}), DAY)
    assert [q.reason for q in result.quarantined] == [Reason.FIELD_COUNT]


def test_band_hits_need_one_column_for_the_side() -> None:
    text = band_hits_csv([("AAA", "EQ", "H")]).replace("SECURITY", "HIGH")
    with pytest.raises(BhavcopyFormatError, match="2 columns look like side"):
        parse_band_hits(bundle({"bh01062026.csv": text}), DAY)


SPLIT = Action("AAA", "FVSPLT FRM RS 10 TO RE 1", dt.date(2026, 6, 8), ("EQ", "BE"))
OPEN = Action("BBB", "BONUS 1:1", None, record_date=dt.date(2026, 6, 9))  # no ex-date yet


def test_corporate_actions_once_for_each_series() -> None:
    result = parse_actions(pr_bundle(DAY, SHARES, actions=[SPLIT, OPEN]), DAY)
    assert result.rows == (
        ActionRow(
            DAY, "AAA", "BE", "AAA Limited", "FVSPLT FRM RS 10 TO RE 1", dt.date(2026, 6, 8),
            None, 4,
        ),
        ActionRow(
            DAY, "AAA", "EQ", "AAA Limited", "FVSPLT FRM RS 10 TO RE 1", dt.date(2026, 6, 8),
            None, 3,
        ),
        ActionRow(DAY, "BBB", "EQ", "BBB Limited", "BONUS 1:1", None, dt.date(2026, 6, 9), 5),
        ActionRow(DAY, "BOND", "N1", "BOND Limited", "INTEREST PAYMENT", DAY, None, 2),
    )  # fmt: skip


def test_two_actions_with_one_ex_date_are_two_rows_and_a_repeat_is_one() -> None:
    dividend = SPLIT._replace(purpose="DIV-RS 5", series=["EQ"])
    bundled = pr_bundle(DAY, SHARES, actions=[SPLIT._replace(series=["EQ"]), dividend, dividend])
    result = parse_actions(bundled, DAY)
    assert [row.purpose for row in result.rows if row.symbol == "AAA"] == [
        "DIV-RS 5",
        "FVSPLT FRM RS 10 TO RE 1",
    ]
    assert (result.duplicates_dropped, len(result.quarantined)) == (1, 0)


def test_dates_of_actions_in_a_file_of_2025_begin_with_the_day() -> None:
    day = dt.date(2025, 6, 3)
    text = actions_csv(day, [SPLIT._replace(ex_date=dt.date(2025, 6, 11))])
    assert ",11/06/2025," in text
    result = parse_actions(bundle({"bc030625.csv": text}), day)
    assert {row.ex_date for row in result.rows} == {day, dt.date(2025, 6, 11)}


def test_a_date_that_does_not_exist_is_kept_apart() -> None:
    text = actions_csv(DAY, [SPLIT]).replace("2026-06-08", "2026-06-31")
    result = parse_actions(bundle({"bc01062026.csv": text}), DAY)
    assert [q.reason for q in result.quarantined] == [Reason.BAD_DATE] * 2


# ------------------------------------------------------------------------------- indices


def test_index_levels_are_among_the_prices_of_the_bundle() -> None:
    """The first share is in the Nifty 50, which its line says as well."""
    levels = {"Nifty 50": 25_000.5, "India VIX": 13.25}
    result = parse_index_levels(pr_bundle(DAY, SHARES, levels=levels), DAY)
    nothing = (None,) * 5  # turnover and ratios
    assert result.rows == (
        IndexRow(
            DAY, "India VIX", Decimal("13.24"), Decimal("13.38"), Decimal("12.98"),
            Decimal("13.25"), *nothing, 5,
        ),
        IndexRow(
            DAY, "Nifty 50", Decimal("24975.5"), Decimal("25250.51"), Decimal("24500.49"),
            Decimal("25000.5"), *nothing, 4,
        ),
    )  # fmt: skip
    assert (result.source_rows, result.quarantined) == (2, ())


def test_an_index_of_the_bundle_needs_its_close_only() -> None:
    text = prices_csv(SHARES, {"Nifty 50": 25_000, "Nifty 500": 23_000})
    text = text.replace(levels_of(25_000), ",,,25000.00").replace(levels_of(23_000), ",,,")
    result = parse_index_levels(bundle({"pd010626.csv": text}), DAY)
    assert [(row.name, row.open, row.close) for row in result.rows] == [
        ("Nifty 50", None, Decimal(25_000))
    ]
    assert [q.reason for q in result.quarantined] == [Reason.MISSING_FIELD]


@pytest.mark.parametrize("market", ["Y,EQ,AAA", "N,,"])
def test_an_index_is_in_a_market_of_its_own_and_has_no_symbol(market: str) -> None:
    text = prices_csv(SHARES, {"Nifty 50": 25_000, "Nifty 500": 23_000})
    text = text.replace("Y,,,Nifty 50,", f"{market},Nifty 50,")
    result = parse_index_levels(bundle({"pd010626.csv": text}), DAY)
    assert [row.name for row in result.rows] == ["Nifty 500"]
    assert result.reconciles


def test_prices_without_an_index_have_none() -> None:
    with pytest.raises(BhavcopyFormatError, match="no row at all"):
        parse_index_levels(pr_bundle(DAY, SHARES), DAY)


def test_index_closes_in_rupees_with_gaps_as_nothing() -> None:
    text = index_closes_csv(DAY, {"Nifty 50": 25_000.5, "India VIX": 13.25})
    result = parse_index_closes(text.encode(), DAY)
    vix, nifty = result.rows
    assert (nifty.name, nifty.trade_date) == ("Nifty 50", DAY)
    assert (nifty.open, nifty.high, nifty.low, nifty.close) == (
        Decimal("24975.5"), Decimal("25250.51"), Decimal("24500.49"), Decimal("25000.5"),
    )  # fmt: skip
    assert nifty.volume == 250_000_000
    assert nifty.turnover_inr == Decimal("187502500000")  # 18,750.25 crore
    assert (nifty.price_earnings, nifty.price_book, nifty.dividend_yield) == (
        Decimal("22.5"), Decimal("3.61"), Decimal("1.21"),
    )  # fmt: skip
    assert vix.close == Decimal("13.25")
    assert vix[6:-1] == (None,) * 5


def test_an_index_needs_its_close_and_the_right_day() -> None:
    text = index_closes_csv(DAY, {"Nifty 50": 25_000.5, "Nifty 500": 23_000}).replace(
        "23000.00,10,", "-,10,"
    )
    result = parse_index_closes(text.encode(), DAY)
    assert [row.name for row in result.rows] == ["Nifty 50"]
    assert [q.reason for q in result.quarantined] == [Reason.BAD_NUMBER]
    with pytest.raises(WrongTradeDateError):
        parse_index_closes(text.encode(), DAY + dt.timedelta(days=1))


def test_index_members_with_a_comma_in_the_name() -> None:
    text = members_csv([("AAA", "Capital Goods", "INE000A01015"), ("BBB", "Power", "SHORT")])
    result = parse_index_members(text.encode(), DAY)
    (row,) = result.rows
    assert row[:-1] == (DAY, "AAA Works, Limited", "Capital Goods", "AAA", "EQ", "INE000A01015")
    assert [q.reason for q in result.quarantined] == [Reason.BAD_ISIN]


# --------------------------------------------------------------------- bands and flags


def test_price_bands_as_a_share_of_the_close() -> None:
    rows = [("AAA", "EQ", "20"), ("BBB", "BE", "5"), ("CCC", "EQ", "No Band"), ("DDD", "EQ", "-")]
    result = parse_price_bands(bands_csv(rows).encode(), DAY)
    assert [(row.symbol, row.series, row.band) for row in result.rows] == [
        ("AAA", "EQ", Decimal("0.2")),
        ("BBB", "BE", Decimal("0.05")),
        ("CCC", "EQ", None),
    ]
    assert [q.line for q in result.quarantined] == [5]
    assert {row.trade_date for row in result.rows} == {DAY}


STAGES = {"AAA": {"gsm": 0}, "BBB": {"asm_long": 4}, "CCC": {"asm_short": 1, "esm": 2}}


def test_stage_zero_is_a_stage_and_100_is_none() -> None:
    rows = [("AAA", "EQ"), ("BBB", "BE"), ("CCC", "EQ"), ("DDD", "EQ")]
    result = parse_surveillance(surveillance_csv(rows, STAGES).encode(), DAY)
    assert [row[1:-1] for row in result.rows] == [
        ("AAA", "EQ", "A", 0, None, None, None),  # GSM, long-term and short-term ASM, ESM
        ("BBB", "BE", "A", None, 4, None, None),
        ("CCC", "EQ", "A", None, None, 1, 2),
        ("DDD", "EQ", "A", None, None, None, None),
    ]


def test_the_short_names_of_the_columns_work_too_and_esm_may_be_missing() -> None:
    short = SURVEILLANCE_HEADER.replace("ESM", "Filler9")
    for term in ("Long", "Short"):
        long = f"{term}_Term_Additional_Surveillance_Measure ({term} Term ASM)"
        assert long in short
        short = short.replace(long, f"{term} Term ASM")
    text = surveillance_csv([("CCC", "EQ")], STAGES).replace(SURVEILLANCE_HEADER, short)
    (row,) = parse_surveillance(text.encode(), DAY).rows
    assert (row.asm_short, row.esm) == (1, None)


@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("GSM", "Filler1", "0 columns look like gsm"),
        ("Unsolicited_SMS", "Long Term Surveillance", "2 columns look like asm_long"),
        ("Loss making", "ESM stage", "2 columns look like esm"),
    ],
)
def test_surveillance_columns_are_never_guessed(old: str, new: str, why: str) -> None:
    text = surveillance_csv([("AAA", "EQ")]).replace(old, new, 1)
    with pytest.raises(BhavcopyFormatError, match=why):
        parse_surveillance(text.encode(), DAY)


def test_an_empty_stage_is_none() -> None:
    text = surveillance_csv([("AAA", "EQ")]).replace(",100,", ",,")
    (row,) = parse_surveillance(text.encode(), DAY).rows
    assert row[4:-1] == (None,) * 4


def test_a_stage_that_is_not_a_number_is_kept_apart() -> None:
    text = surveillance_csv([("AAA", "EQ"), ("BBB", "EQ")], STAGES).replace(",0,", ",stage I,")
    result = parse_surveillance(text.encode(), DAY)
    assert [row.symbol for row in result.rows] == ["BBB"]
    assert [q.reason for q in result.quarantined] == [Reason.BAD_NUMBER]


def test_fo_ban() -> None:
    names = ("ABCAPITAL", "BANDHANBNK", "GNFC", "HINDCOPPER", "M&MFIN", "RBLBANK")
    assert parse_fo_ban(fo_ban_csv(DAY, names[::-1]).encode(), DAY) == names
    old = "Securities in Ban For Trade Date 01-June-2026:\n1,RBLBANK"  # until 2013
    assert parse_fo_ban(old.encode(), DAY) == ("RBLBANK",)
    title = "Securities in Ban For Trade Date 01-JUN-2026"
    for empty in (f"{title}: NIL", f"{title}:\n", f"{title}:\nNIL\n", f"{title}:\n1,NIL,\n"):
        assert parse_fo_ban(empty.encode(), DAY) == ()


@pytest.mark.parametrize(
    "text",
    ["", "1,RBLBANK\n", "Ban for 01-XYZ-2026\n1,RBLBANK", "Ban for 01-JUN-2026\nRBLBANK\n"],
)
def test_a_file_that_is_not_the_ban_list_is_refused(text: str) -> None:
    with pytest.raises(BhavcopyFormatError):
        parse_fo_ban(text.encode(), DAY)


def test_the_ban_list_of_another_session_is_refused() -> None:
    with pytest.raises(WrongTradeDateError):
        parse_fo_ban(fo_ban_csv(DAY, ["RBLBANK"]).encode(), DAY + dt.timedelta(days=1))


# ------------------------------------------------------------------------------- sources


@pytest.mark.parametrize(
    ("source", "path"),
    [
        ("NSE_PR_BUNDLE", "/archives/equities/bhavcopy/pr/PR010626.zip"),
        ("NSE_INDEX_CLOSE", "/content/indices/ind_close_all_01062026.csv"),
        ("NSE_PRICE_BANDS", "/content/equities/sec_list_01062026.csv"),
        ("NSE_SURVEILLANCE", "/content/cm/REG1_IND010626.csv"),
        ("NSE_FO_BAN", "/archives/fo/sec_ban/fo_secban_01062026.csv"),
        ("NSE_MEMBERS_500", "/content/indices/ind_nifty500list.csv"),
        ("NSE_MEMBERS_ALL", "/content/indices/ind_niftytotalmarket_list.csv"),
    ],
)
def test_where_the_files_are(source: str, path: str) -> None:
    config = load_sources(CONFIG_DIR)
    assert config.url_for(source, DAY) == ("nse_archives", path)


@pytest.mark.parametrize(
    ("source", "last_without"),
    [
        ("NSE_INDEX_CLOSE", dt.date(2012, 1, 31)),
        ("NSE_SEC_BHAVDATA", dt.date(2019, 7, 19)),
        ("NSE_PRICE_BANDS", dt.date(2019, 7, 19)),
        ("NSE_SURVEILLANCE", dt.date(2024, 7, 8)),
    ],
)
def test_the_history_asks_for_a_file_from_its_first_possible_day_on(
    source: str, last_without: dt.date
) -> None:
    found = load_sources(CONFIG_DIR).sources[source]
    assert not found.covers(last_without)
    assert found.covers(last_without + dt.timedelta(days=1))
