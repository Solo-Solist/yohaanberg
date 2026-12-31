"""P1-09: corporate-action ingest rules, against the in-memory store."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from bt.common.timeutil import IST, UTC
from bt.data.corpactions.ingest import (
    IngestReport,
    ingest_announcements,
    published,
    with_face_value,
)
from bt.data.corpactions.store import CaRecord
from bt.data.corpactions.subject import CaType
from bt.data.master.identifiers import IdentifierIndex
from bt.data.master.timeline import AttrRow, Period
from bt.data.parsers.corporate_actions import (
    CaAnnouncement,
    parse_bse_corporate_actions,
    parse_nse_corporate_actions,
)
from tests.unit.corpactions.ca_fixtures import (
    GENSOL,
    GENSOL_EX,
    KOTAK_EX,
    KOTAK_NEW_ISIN,
    KOTAK_OLD_ISIN,
    KOTAK_SPLIT,
    LISTED,
    RIL_EX,
    RIL_ISIN,
    SID_GENSOL,
    SID_INFY,
    SID_KOTAK,
    SID_RIL,
    MemoryStore,
    bse_record,
    doc,
    master_index,
    nse_record,
)
from tests.unit.data.bhavcopy_fixtures import make_isin

D = Decimal
INDEX = master_index()
BACKFILL = dt.datetime(2026, 12, 8, 6, 0, tzinfo=UTC)  # fetched long after the ex-dates
INFY_ISIN = "INE009A01021"
DIV_EX = dt.date(2023, 10, 25)
RIGHTS_EX = dt.date(2013, 5, 2)


def nse(
    store: MemoryStore,
    records: list[Any],
    *,
    seen: dt.datetime = BACKFILL,
    window: tuple[dt.date, dt.date] | None = None,
) -> IngestReport:
    feed = parse_nse_corporate_actions(doc(records))
    assert not feed.quarantined
    return ingest_announcements(
        store, INDEX, feed.announcements, exchange="NSE", first_seen_at=seen, window=window
    )


def bse(store: MemoryStore, records: list[Any], *, seen: dt.datetime = BACKFILL) -> IngestReport:
    feed = parse_bse_corporate_actions(doc(records))
    assert not feed.quarantined
    return ingest_announcements(
        store, INDEX, feed.announcements, exchange="BSE", first_seen_at=seen
    )


def only(store: MemoryStore) -> CaRecord:
    (ca,) = store.current()
    return ca.record


# --- the three acceptance fixtures -----------------------------------------------------


def test_gensol_bonus_two_for_one() -> None:
    store = MemoryStore()
    report = nse(store, [GENSOL])
    assert len(report.inserted) == 1
    record = only(store)
    assert (record.security_id, record.ca_type, record.ex_date) == (
        SID_GENSOL,
        CaType.BONUS,
        GENSOL_EX,
    )
    assert record.record_date == GENSOL_EX
    assert (record.ratio_new, record.ratio_old) == (D(2), D(1))
    assert round(record.price_factor or D(0), 6) == D("0.333333")  # AT-04
    assert record.share_factor == D(3)
    assert (record.factor_method, record.factor_status) == ("BONUS_RATIO", "auto")
    assert (record.raw_subject, record.exchange) == ("Bonus 2:1", "NSE")


@pytest.mark.parametrize("isin", [KOTAK_NEW_ISIN, KOTAK_OLD_ISIN])
def test_kotak_split_attaches_under_either_isin(isin: str) -> None:
    # AT-05: the feed may quote the ISIN of the last cum day or the new one.
    store = MemoryStore()
    report = nse(store, [nse_record("KOTAKBANK", isin, KOTAK_SPLIT, KOTAK_EX, face_value="5")])
    assert not report.unattached
    record = only(store)
    assert (record.security_id, record.ca_type, record.ex_date) == (
        SID_KOTAK,
        CaType.SPLIT,
        KOTAK_EX,
    )
    assert (record.fv_old, record.fv_new) == (D(5), D(1))
    assert (record.price_factor, record.share_factor) == (D("0.2"), D(5))
    assert (record.factor_method, record.factor_status) == ("FV_RATIO", "auto")


@pytest.mark.parametrize(
    ("symbol", "isin", "attached"),
    [
        ("INFY", make_isin("INE009A0103"), True),  # the ISIN that the split will bring
        ("INFY", make_isin("INE009A0701"), False),  # a bond of the company
        ("INFY", make_isin("INE999Z0103"), False),  # a share of another one
        ("NEWCO", make_isin("INE009A0103"), False),
    ],
)
def test_a_split_announced_with_its_new_isin_finds_the_share_by_name(
    symbol: str, isin: str, attached: bool
) -> None:
    store = MemoryStore()
    split = "Face Value Split (Sub-Division) - From Rs 5/- Per Share To Re 1/- Per Share"
    report = nse(store, [nse_record(symbol, isin, split, DIV_EX, face_value="5")])
    assert [ca.record.security_id for ca in store.current()] == [SID_INFY] * attached
    assert len(report.unattached) == (not attached)


def test_ril_demerger_is_stored_for_review_with_the_right_dates() -> None:
    store = MemoryStore()
    report = nse(store, [nse_record("RELIANCE", RIL_ISIN, "Demerger", RIL_EX)])
    record = only(store)
    assert (record.security_id, record.ca_type) == (SID_RIL, CaType.DEMERGER)
    assert (record.ex_date, record.record_date) == (RIL_EX, RIL_EX)
    # Never auto-factored (spec 02 s6.2): an analyst supplies the special pre-open price.
    assert record.factor_status == "pending_review"
    assert record.price_factor is None
    assert report.pending_review == 1


# --- publication time ------------------------------------------------------------------


def test_backfilled_action_is_dated_at_the_open_of_its_ex_date() -> None:
    store = MemoryStore()
    nse(store, [GENSOL], seen=BACKFILL)
    record = only(store)
    assert record.published_basis == "EX_DATE_OPEN"
    assert record.published_at == dt.datetime(2023, 10, 17, 9, 0, tzinfo=IST)


def test_action_seen_before_its_ex_date_is_dated_when_seen() -> None:
    store = MemoryStore()
    seen = dt.datetime(2023, 10, 5, 12, 30, tzinfo=UTC)
    nse(store, [GENSOL], seen=seen)
    record = only(store)
    assert (record.published_at, record.published_basis) == (seen, "FIRST_SEEN")


def test_broadcast_time_wins_when_the_feed_has_it() -> None:
    record = nse_record(
        "KOTAKBANK", KOTAK_NEW_ISIN, KOTAK_SPLIT, KOTAK_EX, broadcast="08-Jan-2026 18:05:00"
    )
    (announcement,) = parse_nse_corporate_actions(doc([record])).announcements
    at, basis = published(announcement, BACKFILL)
    assert (at, basis) == (dt.datetime(2026, 1, 8, 18, 5, tzinfo=IST), "BROADCAST")


# --- what gets stored ------------------------------------------------------------------


def test_dividend_keeps_cash_and_leaves_the_factor_to_the_adjustment_engine() -> None:
    store = MemoryStore()
    nse(store, [nse_record("INFY", INFY_ISIN, "Interim Dividend - Rs 18 Per Share", DIV_EX)])
    record = only(store)
    assert (record.ca_type, record.cash_per_share) == (CaType.DIVIDEND, D(18))
    assert (record.factor_method, record.price_factor, record.factor_status) == (
        "DIV_CLOSE",
        None,
        "auto",
    )


def test_rights_with_premium_uses_the_records_face_value() -> None:
    store = MemoryStore()
    record = nse_record("INFY", INFY_ISIN, "Rights 1:10 @ Premium Rs 190/-", DIV_EX, face_value="5")
    nse(store, [record])
    stored = only(store)
    assert (stored.ca_type, stored.rights_price) == (CaType.RIGHTS, D(195))
    assert (stored.factor_method, stored.factor_status) == ("TERP", "auto")


def of_infy(ca_type: CaType, ex_date: dt.date, **more: Any) -> CaRecord:
    return CaRecord(
        SID_INFY, ca_type, ex_date, "pending_review", "NSE", BACKFILL, "EX_DATE_OPEN", **more
    )


def resized(year: int, old: str, new: str, kind: CaType = CaType.SPLIT) -> CaRecord:
    return of_infy(kind, dt.date(year, 6, 1), fv_old=D(old), fv_new=D(new))


@pytest.mark.parametrize(
    ("face_value", "others", "price"),
    [
        ("10", [], 200),
        ("5", [], 195),
        ("2", [resized(2015, "10", "2")], 200),
        ("1", [resized(2015, "10", "2"), resized(2019, "2", "1")], 200),
        ("1", [resized(2019, "2", "1"), resized(2015, "10", "2")], 200),
        ("10", [resized(2015, "2", "10", CaType.CONSOLIDATION)], 192),
        ("2", [resized(2012, "10", "2")], 192),  # before the rights issue
        ("2", [of_infy(CaType.SPLIT, RIGHTS_EX, fv_old=D(10), fv_new=D(2))], 192),  # with it
        ("2", [resized(2025, "2", "1")], 192),  # after the day of the face value
        ("2", [of_infy(CaType.BONUS, dt.date(2015, 6, 1))], 192),
        ("1", [resized(2015, "10", "2")], None),  # one in between is missing
        ("2", [of_infy(CaType.SPLIT, dt.date(2015, 6, 1), fv_new=D(2))], None),
    ],
)
def test_a_later_face_value_leads_back_to_the_price_of_a_rights_issue(
    face_value: str, others: list[CaRecord], price: int | None
) -> None:
    waits = of_infy(
        CaType.RIGHTS,
        RIGHTS_EX,
        raw_subject="RIGHTS 1:10@PRM RS 190/-",
        ratio_new=D(1),
        ratio_old=D(10),
        note="no face value",
    )
    done = with_face_value(waits, D(face_value), dt.date(2024, 7, 8), [waits, *others])
    if price is None:
        assert done is None
    else:
        note = f"with a face value of {price - 190}, from later files"
        assert done == replace(
            waits, rights_price=D(price), factor_method="TERP", factor_status="auto", note=note
        )


@pytest.mark.parametrize(
    "subject",
    [None, "RIGHTS 1:10", "RIGHTS @PRM RS 190/-", "RIGHTS 1:10 @PRM RS 190/-"],  # maybe cut off
)
def test_a_face_value_does_not_help_a_rights_issue_without_terms(subject: str | None) -> None:
    waits = of_infy(CaType.RIGHTS, dt.date(2013, 5, 2), raw_subject=subject)
    assert with_face_value(waits, D(10), dt.date(2024, 7, 8), [waits]) is None


def test_meetings_are_ignored_and_unknown_text_goes_to_review() -> None:
    store = MemoryStore()
    report = nse(
        store,
        [
            nse_record("INFY", INFY_ISIN, "Annual General Meeting", DIV_EX),
            nse_record("RELIANCE", RIL_ISIN, "Conversion Of Warrants", DIV_EX),
        ],
    )
    assert report.ignored == 1
    record = only(store)
    assert (record.ca_type, record.factor_status) == (CaType.OTHER, "pending_review")


def test_unknown_security_is_reported_not_guessed() -> None:
    store = MemoryStore()
    report = nse(
        store,
        [
            nse_record("NEWCO", "INE999Z01012", "Bonus 1:1", DIV_EX),
            nse_record("NOISIN", None, "Bonus 1:1", DIV_EX),
        ],
    )
    assert store.current() == []
    assert report.misses == {"ISIN_UNKNOWN": 1, "SYMBOL_UNKNOWN": 1}


def test_two_dividends_for_one_ex_date_in_one_document_are_summed() -> None:
    store = MemoryStore()
    nse(
        store,
        [
            nse_record("INFY", INFY_ISIN, "Interim Dividend - Rs 2 Per Share", DIV_EX),
            nse_record("INFY", INFY_ISIN, "Final Dividend - Rs 3 Per Share", DIV_EX),
        ],
    )
    record = only(store)
    assert record.cash_per_share == D(5)
    assert record.note == "sum of 2 announcements"
    assert "Interim" in (record.raw_subject or "")
    assert "Final" in (record.raw_subject or "")


def test_the_sum_is_open_when_one_of_two_dividends_has_no_amount() -> None:
    store = MemoryStore()
    texts = ("Interim Dividend - Rs 2 Per Share", "Final Dividend")
    nse(store, [nse_record("INFY", INFY_ISIN, text, DIV_EX) for text in texts])
    record = only(store)
    assert (record.cash_per_share, record.factor_status) == (None, "auto")
    assert record.note == "sum of 2 announcements, one has no amount"


def test_conflicting_announcements_in_one_document_go_to_review() -> None:
    store = MemoryStore()
    nse(
        store,
        [
            nse_record("INFY", INFY_ISIN, "Bonus 1:1", DIV_EX),
            nse_record("INFY", INFY_ISIN, "Bonus 2:1", DIV_EX),
        ],
    )
    record = only(store)
    assert (record.factor_status, record.price_factor) == ("pending_review", None)


def test_a_series_twin_of_the_same_action_is_one_record() -> None:
    store = MemoryStore()
    report = nse(store, [GENSOL, {**GENSOL, "comp": "GENSOL ENGINEERING LTD"}])
    assert len(report.inserted) == 1


# --- the daily file, which has nothing but the symbol ----------------------------------


def test_a_symbol_counts_as_it_was_on_the_day_of_the_file() -> None:
    renamed = dt.date(2023, 10, 20)
    index = IdentifierIndex(
        [
            AttrRow(7, "NSE_SYMBOL", "OLDNAME", Period(dt.date(2010, 1, 1), renamed), LISTED),
            AttrRow(7, "NSE_SYMBOL", "NEWNAME", Period(renamed), LISTED),
            AttrRow(7, "NSE_SERIES", "EQ", Period(dt.date(2010, 1, 1)), LISTED),
        ]
    )

    def read(symbol: str, day: dt.date) -> IngestReport:
        action = CaAnnouncement("NSE", "BONUS 1:1", DIV_EX, None, symbol=symbol, series="BE")
        return ingest_announcements(
            MemoryStore(), index, [action], exchange="NSE", first_seen_at=BACKFILL, named_on=day
        )

    before, after = renamed - dt.timedelta(days=1), renamed
    for symbol, day in (("OLDNAME", before), ("NEWNAME", after)):
        (inserted,) = read(symbol, day).inserted
        assert (inserted.record.security_id, inserted.record.ratio_new) == (7, D(1))
    for symbol, day in (("OLDNAME", after), ("NEWNAME", before)):
        report = read(symbol, day)
        assert (report.inserted, report.misses) == ([], {"SYMBOL_UNKNOWN": 1})


# --- re-ingest and revisions -----------------------------------------------------------


@pytest.mark.parametrize(
    ("full", "short"),
    [
        ("Interim Dividend - Rs 2 Per Share", "Interim Dividend"),
        ("Bonus 1:1", "Bonus"),
        ("Face Value Split From Rs 10 To Rs 2", "Face Value Split From Rs"),
    ],
)
def test_a_text_that_says_less_changes_nothing(full: str, short: str) -> None:
    store = MemoryStore()
    nse(store, [nse_record("INFY", INFY_ISIN, full, DIV_EX)])
    known = store.current()
    assert nse(store, [nse_record("INFY", INFY_ISIN, short, DIV_EX)]).unchanged == 1
    assert store.current() == known
    other = MemoryStore()
    nse(other, [nse_record("INFY", INFY_ISIN, short, DIV_EX)])
    assert len(nse(other, [nse_record("INFY", INFY_ISIN, full, DIV_EX)]).revised) == 1
    assert only(other).terms() == only(store).terms()
    assert only(other).factor_status == "auto"


def test_what_waits_for_a_person_follows_the_feed() -> None:
    store = MemoryStore()
    nse(store, [nse_record("INFY", INFY_ISIN, "Demerger", DIV_EX)])
    later = nse_record("INFY", INFY_ISIN, "Demerger", DIV_EX, record_date=dt.date(2023, 10, 27))
    assert len(nse(store, [later]).revised) == 1
    assert only(store).record_date == dt.date(2023, 10, 27)


def test_reingesting_a_document_changes_nothing() -> None:
    store = MemoryStore()
    nse(store, [GENSOL])
    again = nse(store, [GENSOL])
    assert (again.unchanged, again.inserted, again.revised) == (1, [], [])
    assert len(store.versions) == 1


def test_changed_terms_write_a_new_version() -> None:
    store = MemoryStore()
    nse(store, [GENSOL])
    report = nse(store, [{**GENSOL, "subject": "Bonus 3:1"}])
    (revised,) = report.revised
    assert revised.version == 2
    history = store.history(revised.ca_id)
    assert [ca.record.ratio_new for ca in history] == [D(2), D(3)]
    assert history[0].superseded_at == history[1].recorded_at


def test_moved_ex_date_is_a_new_version_of_the_same_action() -> None:
    # Spec 02 edge case 10: an ex-date moved because of a holiday.
    store = MemoryStore()
    subject = "Interim Dividend - Rs 4 Per Share"
    old, new = dt.date(2026, 1, 15), dt.date(2026, 1, 14)
    window = (dt.date(2026, 1, 1), dt.date(2026, 1, 31))
    seen_first = dt.datetime(2026, 1, 5, 12, 0, tzinfo=UTC)
    seen_later = dt.datetime(2026, 1, 9, 12, 0, tzinfo=UTC)
    first = nse(
        store, [nse_record("INFY", INFY_ISIN, subject, old)], seen=seen_first, window=window
    )
    (original,) = first.inserted
    second = nse(
        store, [nse_record("INFY", INFY_ISIN, subject, new)], seen=seen_later, window=window
    )
    (moved,) = second.moved
    assert (moved.ca_id, moved.version) == (original.ca_id, 2)
    assert moved.record.ex_date == new
    assert moved.record.note == f"ex-date moved from {old}"
    assert moved.record.published_at == seen_later
    assert second.withdrawn == []
    assert len(store.current()) == 1


def test_without_a_window_a_new_ex_date_is_a_new_action() -> None:
    store = MemoryStore()
    subject = "Interim Dividend - Rs 4 Per Share"
    nse(store, [nse_record("INFY", INFY_ISIN, subject, dt.date(2026, 1, 15))])
    report = nse(store, [nse_record("INFY", INFY_ISIN, subject, dt.date(2026, 4, 15))])
    assert len(report.inserted) == 1
    assert len(store.current()) == 2


def test_record_gone_from_a_full_refresh_is_reported_and_kept() -> None:
    store = MemoryStore()
    window = (dt.date(2023, 10, 1), dt.date(2023, 10, 31))
    nse(store, [GENSOL], window=window)
    report = nse(
        store,
        [nse_record("INFY", INFY_ISIN, "Interim Dividend - Rs 18 Per Share", DIV_EX)],
        window=window,
    )
    assert [ca.record.security_id for ca in report.withdrawn] == [SID_GENSOL]
    gensol = [ca for ca in store.current() if ca.record.security_id == SID_GENSOL]
    assert gensol[0].record.factor_status == "auto"  # untouched


# --- two exchanges ---------------------------------------------------------------------


def test_bse_agreeing_with_nse_verifies_the_action() -> None:
    store = MemoryStore()
    nse(store, [nse_record("INFY", INFY_ISIN, "Interim Dividend - Rs 18 Per Share", DIV_EX)])
    report = bse(store, [bse_record(500209, "INFY", "Interim Dividend - Rs. - 18.0000", DIV_EX)])
    (confirmed,) = report.confirmed
    assert (confirmed.version, confirmed.record.exchange) == (2, "BOTH")
    assert confirmed.record.factor_status == "verified"
    assert confirmed.record.security_id == SID_INFY
    # A third document from either exchange changes nothing more.
    assert (
        bse(
            store, [bse_record(500209, "INFY", "Interim Dividend - Rs. - 18.0000", DIV_EX)]
        ).unchanged
        == 1
    )


def test_exchanges_that_disagree_put_the_action_under_review() -> None:
    store = MemoryStore()
    nse(store, [GENSOL])
    report = bse(store, [bse_record(542851, "GENSOL", "Bonus issue 1:1", GENSOL_EX)])
    (disputed,) = report.disputed
    assert disputed.record.factor_status == "pending_review"
    assert disputed.record.price_factor is None
    assert "NSE and BSE disagree" in (disputed.record.note or "")


def test_bse_without_terms_does_not_spoil_a_parsed_nse_record() -> None:
    store = MemoryStore()
    nse(
        store,
        [nse_record("INFY", INFY_ISIN, "Rights 1:10 @ Premium Rs 190/-", DIV_EX, face_value="5")],
    )
    report = bse(store, [bse_record(500209, "INFY", "Right Issue of Equity Shares", DIV_EX)])
    (completed,) = report.revised
    assert (completed.record.exchange, completed.record.factor_status) == ("BOTH", "auto")
    assert completed.record.rights_price == D(195)


@pytest.mark.parametrize(
    ("ours", "theirs", "cash"),
    [("- Rs 18 Per Share", "", 18), ("", "- Rs. - 18.0000", 18), ("", "", None)],
)
def test_an_exchange_that_names_no_amount_does_not_disagree(
    ours: str, theirs: str, cash: int | None
) -> None:
    store = MemoryStore()
    nse(store, [nse_record("INFY", INFY_ISIN, f"Interim Dividend {ours}", DIV_EX)])
    bse(store, [bse_record(500209, "INFY", f"Interim Dividend {theirs}", DIV_EX)])
    record = only(store)
    assert (record.exchange, record.factor_status) == ("BOTH", "auto")
    assert record.cash_per_share == cash


def test_bse_only_action_attaches_by_scrip_code() -> None:
    store = MemoryStore()
    report = bse(store, [bse_record(500325, "RELIANCE", "Bonus issue 1:1", DIV_EX)])
    assert not report.unattached
    record = only(store)
    assert (record.security_id, record.exchange, record.price_factor) == (SID_RIL, "BSE", D("0.5"))


# --- analyst decisions hold ------------------------------------------------------------


@pytest.mark.parametrize("status", ["manual_override", "rejected"])
def test_feed_never_changes_an_analyst_decision(status: str) -> None:
    store = MemoryStore()
    (inserted,) = nse(store, [GENSOL]).inserted
    store.revise(inserted.ca_id, replace(inserted.record, factor_status=status))
    report = nse(store, [{**GENSOL, "subject": "Bonus 3:1"}])
    assert len(report.held) == 1
    assert (report.revised, report.inserted) == ([], [])
    assert store.current()[0].record.factor_status == status


def test_announcement_of_another_exchange_is_refused() -> None:
    feed = parse_bse_corporate_actions(doc([bse_record(500209, "INFY", "Bonus issue 1:1", DIV_EX)]))
    with pytest.raises(ValueError, match="BSE announcement in a NSE document"):
        ingest_announcements(
            MemoryStore(), INDEX, feed.announcements, exchange="NSE", first_seen_at=BACKFILL
        )
