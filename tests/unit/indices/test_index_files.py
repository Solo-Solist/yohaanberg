from __future__ import annotations

import datetime as dt

import pytest

from bt.common.timeutil import IST, UTC
from bt.data.master.identifiers import IdentifierIndex
from bt.data.master.index_membership import count_breaks, rebuild
from bt.data.master.timeline import AttrRow, Period
from bt.data.parsers.index_changes import (
    CHANGE_COLUMNS,
    IndexFileError,
    RawChange,
    parse_change_file,
    parse_constituent_list,
    resolve_changes,
    resolve_seed,
)
from tests.unit.data.bhavcopy_fixtures import make_isin
from tests.unit.indices.index_fixtures import (
    CHANGE_FILE,
    CHANGES,
    CONFIG,
    HORIZON,
    JIOFIN,
    NIFTY,
    SEED,
    SEED_DATE,
    identifier_index,
)

TIME = CONFIG.default_announcement_time_ist
HEADER = ",".join(CHANGE_COLUMNS)


def parse(text: str) -> list[RawChange]:
    return parse_change_file(text.encode(), default_time=TIME)


def test_change_file_gives_the_same_changes_as_the_fixture() -> None:
    raw = parse_change_file(CHANGE_FILE.encode(), default_time=TIME)
    assert [(c.index_code, c.effective_date, len(c.entries)) for c in raw] == [
        (NIFTY, dt.date(2023, 7, 20), 1),
        (NIFTY, dt.date(2023, 9, 7), 1),
        (NIFTY, dt.date(2025, 9, 30), 4),
    ]
    assert raw[2].announced_at == dt.datetime(2025, 8, 22, 17, 0, tzinfo=IST)  # date only
    assert raw[2].source_url == "https://niftyindices.com/Press_Release/ind_prs22082025.pdf"
    assert raw[0].source_url is None

    resolved = resolve_changes(raw, identifier_index())
    assert resolved.unresolved == []
    assert resolved.changes == list(CHANGES)
    intervals = rebuild(NIFTY, SEED_DATE, SEED, resolved.changes, horizon=HORIZON)
    assert count_breaks(intervals, [dt.date(2023, 7, 19), dt.date(2025, 9, 30)], 50) == []


def test_a_dummy_without_a_symbol_yet_needs_resolve_on() -> None:
    without = CHANGE_FILE.replace("true,2023-08-21,", "true,,")
    resolved = resolve_changes(
        parse_change_file(without.encode(), default_time=TIME), identifier_index()
    )
    (missing,) = resolved.unresolved
    assert (missing.symbol, missing.looked_up_on, missing.line) == (
        "JIOFIN",
        dt.date(2023, 7, 6),
        2,
    )
    # The whole change is held back, and the rebuild then refuses the exit it cannot place.
    assert all(JIOFIN not in c.included for c in resolved.changes)
    assert len(resolved.changes) == 2


def test_a_symbol_is_resolved_on_its_announcement_date_not_todays() -> None:
    rows = [
        HEADER,
        "TESTIDX,2025-02-21,18:30,2025-03-28,INCLUDE,zomato,Zomato Ltd.,,,",
        "TESTIDX,2025-08-22,,2025-09-30,EXCLUDE,ETERNAL,Eternal Ltd.,,,",
        "TESTIDX,2025-08-22,,2025-09-30,INCLUDE,ZOMATO,Zomato Ltd.,,,",  # no longer a symbol
    ]
    raw = parse_change_file("\n".join(rows).encode(), default_time=TIME)
    assert raw[0].announced_at == dt.datetime(2025, 2, 21, 18, 30, tzinfo=IST)
    resolved = resolve_changes(raw, identifier_index(), source="MANUAL", source_doc_id=7)
    (change,) = resolved.changes
    assert (change.included, change.source, change.source_doc_id) == ((300,), "MANUAL", 7)
    assert [(u.symbol, u.looked_up_on) for u in resolved.unresolved] == [
        ("ZOMATO", dt.date(2025, 8, 22))
    ]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("NIFTY50,2025-08-22,,2025-09-30,ADD,INDIGO,x,,,", "line 2: action 'ADD'"),
        ("NIFTY50,22-08-2025,,2025-09-30,INCLUDE,INDIGO,x,,,", "line 2: announced_on '22-08-2025'"),
        ("NIFTY50,2025-08-22,,30 Sep 2025,INCLUDE,INDIGO,x,,,", "line 2: effective_date"),
        ("NIFTY50,2025-08-22,5pm,2025-09-30,INCLUDE,INDIGO,x,,,", "line 2: announced_time '5pm'"),
        ("NIFTY50,2025-08-22,,2025-08-01,INCLUDE,INDIGO,x,,,", "is before the announcement"),
        ("NIFTY50,2025-08-22,,2025-09-30,INCLUDE,,x,,,", "line 2: symbol is empty"),
        (",2025-08-22,,2025-09-30,INCLUDE,INDIGO,x,,,", "line 2: index_code is empty"),
        ("NIFTY50,2025-08-22,,2025-09-30,INCLUDE,INDIGO,x,maybe,,", "line 2: is_dummy 'maybe'"),
        ("NIFTY50,2025-08-22,,2025-09-30,EXCLUDE,INDIGO,x,true,,", "belongs on the INCLUDE row"),
        ("NIFTY50,2025-08-22,,2025-09-30,INCLUDE,INDIGO,x,,soon,", "line 2: resolve_on 'soon'"),
        ("NIFTY50,2025-08-22,,2025-09-30,INCLUDE,INDIGO,x,,,,extra", "more fields than columns"),
    ],
)
def test_a_bad_row_fails_the_file_with_its_line(row: str, message: str) -> None:
    with pytest.raises(IndexFileError, match=message):
        parse(f"{HEADER}\n{row}\n")


def test_file_level_errors() -> None:
    with pytest.raises(IndexFileError, match="missing columns"):
        parse("index_code,symbol\nNIFTY50,INDIGO\n")
    with pytest.raises(IndexFileError, match=r"unknown columns \['weight'\]"):
        parse(f"{HEADER},weight\n")
    with pytest.raises(IndexFileError, match="not UTF-8"):
        parse_change_file(b"\xff\xfe\x00", default_time=TIME)
    twice = "NIFTY50,2025-08-22,,2025-09-30,INCLUDE,INDIGO,x,,,"
    with pytest.raises(IndexFileError, match="line 3: INDIGO already appears on line 2"):
        parse(f"{HEADER}\n{twice}\n{twice}\n")
    assert parse(f"{HEADER}\n,,,,,,,,,\n") == []  # blank rows are skipped


def test_constituent_list_is_read_by_column_name_and_resolved_by_isin() -> None:
    reliance, indigo, unknown = "INE002A01018", make_isin("INE646L0102"), make_isin("INE0ZZZ0101")
    text = (
        "Company Name,Industry,Symbol,Series,ISIN Code\n"
        f"Reliance Industries Ltd.,Oil Gas & Consumable Fuels,RELIANCE,EQ,{reliance}\n"
        f"InterGlobe Aviation Ltd.,Services,INDIGO,EQ,{indigo}\n"
        f"Nowhere Ltd.,Services,NOWHERE,EQ,{unknown}\n"
        "\n"
    )
    rows = parse_constituent_list(text.encode("utf-8-sig"))
    assert [(r.symbol, r.series, r.isin, r.line) for r in rows] == [
        ("RELIANCE", "EQ", reliance, 2),
        ("INDIGO", "EQ", indigo, 3),
        ("NOWHERE", "EQ", unknown, 4),
    ]
    assert rows[0].industry == "Oil Gas & Consumable Fuels"

    listed = dt.datetime(2010, 1, 1, tzinfo=UTC)
    index = IdentifierIndex(
        [
            AttrRow(103, "ISIN", reliance, Period(dt.date(2010, 1, 1)), listed),
            AttrRow(203, "ISIN", indigo, Period(dt.date(2015, 11, 10)), listed),
        ]
    )
    found, missing = resolve_seed(rows, index, SEED_DATE)
    assert found == [103, 203]
    assert [r.symbol for r in missing] == ["NOWHERE"]
    found, missing = resolve_seed(rows, index, dt.date(2012, 1, 2))  # before IndiGo listed
    assert (found, [r.symbol for r in missing]) == ([103], ["INDIGO", "NOWHERE"])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Company Name,Symbol\nx,Y\n", "missing columns"),
        ("Company Name,Industry,Symbol,Series,ISIN Code\n", "no rows"),
        (
            "Company Name,Industry,Symbol,Series,ISIN Code\nx,y,,EQ,INE002A01018\n",
            "Symbol is empty",
        ),
        (
            "Company Name,Industry,Symbol,Series,ISIN Code\nx,y,Z,EQ,INE002A01019\n",
            "not a valid ISIN",
        ),
        (
            "Company Name,Industry,Symbol,Series,ISIN Code\n"
            "x,y,A,EQ,INE002A01018\nx,y,B,EQ,INE002A01018\n",
            "already appears on line 2",
        ),
    ],
)
def test_bad_constituent_lists_are_refused(text: str, message: str) -> None:
    with pytest.raises(IndexFileError, match=message):
        parse_constituent_list(text.encode())
