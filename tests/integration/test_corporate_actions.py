"""Corporate actions against Postgres (migration 0005): P1-09 acceptance, versions, overrides,
and the P1-10 adjustment read through the stored versions.

Every test runs in one transaction that is rolled back, so the database is left as found.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from typing import Any

import psycopg
import pytest

from bt.common.timeutil import IST, UTC
from bt.data.adjust.engine import Mode
from bt.data.adjust.factor_fill import check_against_exchange, fill_price_factors
from bt.data.adjust.prices import PriceBook
from bt.data.adjust.read import adjusted_eq_eod, events_as_of
from bt.data.corpactions import factors
from bt.data.corpactions.ingest import ingest_announcements
from bt.data.corpactions.store import (
    CaRecord,
    CorporateActionError,
    CorporateActionStore,
    Override,
)
from bt.data.corpactions.subject import CaType
from bt.data.master.identifiers import Attr
from bt.data.master.security_master import SecurityMaster
from bt.data.parsers.corporate_actions import parse_nse_corporate_actions
from tests.integration.test_core_stack import _dsn
from tests.unit.adjust.adjust_fixtures import CONFIG as ADJUSTMENT
from tests.unit.adjust.adjust_fixtures import closes, end_of_day, eod, row
from tests.unit.corpactions.ca_fixtures import (
    GENSOL,
    GENSOL_EX,
    KOTAK_EX,
    KOTAK_NEW_ISIN,
    KOTAK_OLD_ISIN,
    KOTAK_SPLIT,
    RIL_EX,
    RIL_ISIN,
    doc,
    nse_record,
)

pytestmark = [pytest.mark.integration, pytest.mark.shared]

D = Decimal
LISTED = dt.datetime(2011, 1, 3, 3, 45, tzinfo=UTC)
BACKFILL = dt.datetime(2026, 12, 8, 6, 0, tzinfo=UTC)
# The special pre-open session of 2023-07-20 ended at 10:00 IST with 2580.00 discovered
# against a previous close of 2841.85.
PREOPEN_DONE = dt.datetime(2023, 7, 20, 10, 0, tzinfo=IST)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        yield connection
        connection.rollback()


@pytest.fixture
def store(conn: psycopg.Connection[tuple[Any, ...]]) -> CorporateActionStore:
    return CorporateActionStore(conn)


@pytest.fixture
def securities(conn: psycopg.Connection[tuple[Any, ...]]) -> dict[str, int]:
    """GENSOL, KOTAKBANK (with its 2026 ISIN change) and RELIANCE in the security master."""
    master = SecurityMaster(conn)
    first = dt.date(2011, 1, 3)
    ids: dict[str, int] = {}
    for symbol, isin in (
        ("GENSOL", "INE06H201014"),
        ("KOTAKBANK", KOTAK_OLD_ISIN),
        ("RELIANCE", RIL_ISIN),
    ):
        sid = master.create_security(asset_class="EQUITY", first_trade_date=first)
        for attr, value in ((Attr.ISIN, isin), (Attr.NSE_SYMBOL, symbol), (Attr.NSE_SERIES, "EQ")):
            master.set_attr(sid, attr, value, valid_from=first, published_at=LISTED)
        ids[symbol] = sid
    master.change_isin(
        ids["KOTAKBANK"],
        KOTAK_NEW_ISIN,
        effective=KOTAK_EX,
        published_at=dt.datetime(2026, 1, 8, 18, 0, tzinfo=IST),
    )
    return ids


def _bonus(security_id: int, **changes: Any) -> CaRecord:
    base = CaRecord(
        security_id=security_id,
        ca_type=CaType.BONUS,
        ex_date=GENSOL_EX,
        factor_status="auto",
        exchange="NSE",
        published_at=dt.datetime(2023, 10, 5, 12, 0, tzinfo=UTC),
        published_basis="FIRST_SEEN",
        ratio_new=D(2),
        ratio_old=D(1),
        price_factor=factors.bonus_factors(D(2), D(1)).price,
        share_factor=D(3),
        factor_method="BONUS_RATIO",
        raw_subject="Bonus 2:1",
    )
    return replace(base, **changes)


# --- acceptance: Gensol bonus, Kotak split, RIL/JFS demerger ---------------------------


def test_three_actions_are_present_with_correct_dates(
    conn: psycopg.Connection[tuple[Any, ...]],
    store: CorporateActionStore,
    securities: dict[str, int],
) -> None:
    feed = parse_nse_corporate_actions(
        doc(
            [
                GENSOL,
                nse_record("KOTAKBANK", KOTAK_NEW_ISIN, KOTAK_SPLIT, KOTAK_EX, face_value="5"),
                nse_record("RELIANCE", RIL_ISIN, "Demerger", RIL_EX),
            ]
        )
    )
    index = SecurityMaster(conn).identifier_index()
    report = ingest_announcements(
        store, index, feed.announcements, exchange="NSE", first_seen_at=BACKFILL
    )
    assert len(report.inserted) == 3
    assert not report.unattached

    (bonus,) = store.current(securities["GENSOL"])
    assert (bonus.record.ca_type, bonus.record.ex_date, bonus.record.record_date) == (
        CaType.BONUS,
        GENSOL_EX,
        GENSOL_EX,
    )
    assert round(bonus.record.price_factor or D(0), 6) == D("0.333333")
    assert bonus.record.share_factor == D(3)

    (split,) = store.current(securities["KOTAKBANK"])
    assert (split.record.ca_type, split.record.ex_date) == (CaType.SPLIT, KOTAK_EX)
    assert (split.record.fv_old, split.record.fv_new, split.record.price_factor) == (
        D(5),
        D(1),
        D("0.2"),
    )

    (demerger,) = store.current(securities["RELIANCE"])
    assert (demerger.record.ca_type, demerger.record.ex_date, demerger.record.record_date) == (
        CaType.DEMERGER,
        RIL_EX,
        RIL_EX,
    )
    assert demerger.record.factor_status == "pending_review"

    # Usable for adjustment: the two with a factor, not the demerger awaiting review.
    usable = store.as_of(usable_only=True)
    assert {ca.record.security_id for ca in usable} >= {
        securities["GENSOL"],
        securities["KOTAKBANK"],
    }
    assert securities["RELIANCE"] not in {ca.record.security_id for ca in usable}

    # Re-ingesting the same document writes nothing.
    again = ingest_announcements(
        store, index, feed.announcements, exchange="NSE", first_seen_at=BACKFILL
    )
    assert (again.unchanged, again.inserted, again.revised) == (3, [], [])


def test_ril_demerger_factor_by_override_and_what_was_known_when(
    conn: psycopg.Connection[tuple[Any, ...]],
    store: CorporateActionStore,
    securities: dict[str, int],
) -> None:
    feed = parse_nse_corporate_actions(doc([nse_record("RELIANCE", RIL_ISIN, "Demerger", RIL_EX)]))
    index = SecurityMaster(conn).identifier_index()
    ingest_announcements(store, index, feed.announcements, exchange="NSE", first_seen_at=BACKFILL)
    sid = securities["RELIANCE"]

    computed = factors.demerger_factors_preopen(D("2580.00"), D("2841.85"))
    override = Override(
        security_id=sid,
        ca_type=CaType.DEMERGER,
        ex_date=RIL_EX,
        reason="Special pre-open session 2023-07-20: 2580.00 against 2841.85",
        entered_by="analyst",
        price_factor=computed.price,
        share_factor=computed.share,
        factor_method=computed.method,
        child_ratio=D(1),
        published_at=PREOPEN_DONE,
    )
    store.add_override(override)
    assert store.active_overrides() == [override]
    applied = store.apply_override(override, now=BACKFILL)

    assert applied.version == 2
    assert applied.record.factor_status == "manual_override"
    assert applied.record.factor_method == "SPECIAL_PREOPEN"
    assert round(applied.record.price_factor or D(0), 6) == D("0.907859")
    assert round(D("2841.85") * (applied.record.price_factor or D(0)), 2) == D("2580.00")
    assert (applied.record.ex_date, applied.record.record_date) == (RIL_EX, RIL_EX)
    assert "analyst" in (applied.record.note or "")

    # AT-03: before 09:00 IST on the ex-date nothing about the factor is known.
    before_open = dt.datetime(2023, 7, 20, 8, 59, tzinfo=IST)
    assert store.as_of(sid, knowledge_ts=before_open) == []
    # Between the open and the end of the special session the action is known, not its factor.
    (known,) = store.as_of(sid, knowledge_ts=dt.datetime(2023, 7, 20, 9, 30, tzinfo=IST))
    assert (known.version, known.record.price_factor) == (1, None)
    assert store.as_of(sid, knowledge_ts=before_open, usable_only=True) == []
    # From the end of the session on, the factor applies.
    (usable,) = store.as_of(sid, knowledge_ts=PREOPEN_DONE, usable_only=True)
    assert usable.version == 2

    # A later feed document does not undo the analyst's work.
    again = ingest_announcements(
        store, index, feed.announcements, exchange="NSE", first_seen_at=BACKFILL
    )
    assert len(again.held) == 1
    assert store.get(applied.ca_id).version == 2


# --- versions --------------------------------------------------------------------------


def test_versions_and_system_time(store: CorporateActionStore, securities: dict[str, int]) -> None:
    sid = securities["GENSOL"]
    first = store.insert(_bonus(sid))
    time.sleep(0.01)
    between = dt.datetime.now(tz=UTC)
    time.sleep(0.01)
    second = store.revise(first.ca_id, _bonus(sid, ratio_new=D(3), note="corrected"))

    assert (first.version, second.version, second.ca_id) == (1, 2, first.ca_id)
    history = store.history(first.ca_id)
    assert [ca.version for ca in history] == [1, 2]
    assert history[0].superseded_at == history[1].recorded_at
    assert history[1].superseded_at is None
    assert store.get(first.ca_id).record.ratio_new == D(3)
    # What the database held between the two writes.
    (then,) = store.as_of(sid, system_ts=between)
    assert (then.version, then.record.ratio_new) == (1, D(2))
    (now,) = store.as_of(sid)
    assert now.version == 2


def test_later_revision_does_not_hide_the_original_from_an_earlier_knowledge_time(
    store: CorporateActionStore, securities: dict[str, int]
) -> None:
    sid = securities["GENSOL"]
    announced = dt.datetime(2023, 10, 5, 12, 0, tzinfo=UTC)
    revised_at = dt.datetime(2023, 10, 12, 12, 0, tzinfo=UTC)
    first = store.insert(_bonus(sid, published_at=announced))
    moved = dt.date(2023, 10, 18)
    store.revise(first.ca_id, _bonus(sid, ex_date=moved, published_at=revised_at))

    (early,) = store.as_of(sid, knowledge_ts=dt.datetime(2023, 10, 10, tzinfo=UTC))
    assert (early.version, early.record.ex_date) == (1, GENSOL_EX)
    (late,) = store.as_of(sid, knowledge_ts=revised_at)
    assert (late.version, late.record.ex_date) == (2, moved)
    assert store.as_of(sid, knowledge_ts=dt.datetime(2023, 10, 1, tzinfo=UTC)) == []


def test_one_live_action_per_security_type_and_ex_date(
    store: CorporateActionStore, securities: dict[str, int]
) -> None:
    sid = securities["GENSOL"]
    first = store.insert(_bonus(sid))
    with pytest.raises(CorporateActionError, match="already exists"):
        store.insert(_bonus(sid, ratio_new=D(1)))
    # The transaction is still usable, and a rejected action frees the key.
    store.revise(first.ca_id, _bonus(sid, factor_status="rejected"))
    replacement = store.insert(_bonus(sid, ratio_new=D(1)))
    assert replacement.ca_id != first.ca_id
    with pytest.raises(CorporateActionError, match="no current version"):
        store.revise(-1, _bonus(sid))
    with pytest.raises(CorporateActionError, match="belongs to security"):
        store.revise(replacement.ca_id, _bonus(securities["RELIANCE"]))


def test_factor_outside_the_allowed_range_is_refused_by_the_database(
    store: CorporateActionStore, securities: dict[str, int]
) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        store.insert(_bonus(securities["GENSOL"], price_factor=D(51)))


# --- overrides -------------------------------------------------------------------------


def test_override_rejects_an_action_and_a_new_override_replaces_the_old(
    store: CorporateActionStore, securities: dict[str, int]
) -> None:
    sid = securities["GENSOL"]
    first = store.insert(_bonus(sid))
    wrong = Override(
        sid, CaType.BONUS, GENSOL_EX, reason="typo", entered_by="analyst", ratio_new=D(5)
    )
    reject = Override(
        sid, CaType.BONUS, GENSOL_EX, reason="issue withdrawn", entered_by="analyst", reject=True
    )
    store.add_override(wrong)
    store.add_override(reject)
    assert store.active_overrides() == [reject]

    rejected = store.apply_override(reject, now=BACKFILL)
    assert (rejected.ca_id, rejected.version) == (first.ca_id, 2)
    assert rejected.record.factor_status == "rejected"
    assert store.as_of(sid, usable_only=True) == []
    # The original announcement time is kept: a correction is not a new publication.
    assert rejected.record.published_at == first.record.published_at


def test_override_can_enter_an_action_no_feed_reported(
    store: CorporateActionStore, securities: dict[str, int]
) -> None:
    sid = securities["RELIANCE"]
    entered = Override(
        sid,
        CaType.CAPITAL_REDUCTION,
        dt.date(2020, 3, 2),
        reason="from the scheme document",
        entered_by="analyst",
        price_factor=D("0.5"),
        share_factor=D(2),
    )
    stored = store.apply_override(entered, now=BACKFILL)
    assert stored.version == 1
    assert (stored.record.factor_status, stored.record.factor_method) == (
        "manual_override",
        "MANUAL",
    )
    assert (stored.record.published_at, stored.record.published_basis) == (BACKFILL, "MANUAL")
    with pytest.raises(CorporateActionError, match="nothing to reject"):
        store.apply_override(
            Override(sid, CaType.BONUS, GENSOL_EX, reason="x", entered_by="a", reject=True),
            now=BACKFILL,
        )
    with pytest.raises(CorporateActionError, match="reason and an author"):
        store.add_override(Override(sid, CaType.BONUS, GENSOL_EX, reason=" ", entered_by="a"))


# --- adjustment (P1-10) ----------------------------------------------------------------


def test_at03_ril_adjusted_close_depends_on_what_was_known(
    conn: psycopg.Connection[tuple[Any, ...]],
    store: CorporateActionStore,
    securities: dict[str, int],
) -> None:
    sid = securities["RELIANCE"]
    feed = parse_nse_corporate_actions(doc([nse_record("RELIANCE", RIL_ISIN, "Demerger", RIL_EX)]))
    index = SecurityMaster(conn).identifier_index()
    ingest_announcements(store, index, feed.announcements, exchange="NSE", first_seen_at=BACKFILL)
    computed = factors.demerger_factors_preopen(D("2580.00"), D("2841.85"))
    store.apply_override(
        Override(
            security_id=sid,
            ca_type=CaType.DEMERGER,
            ex_date=RIL_EX,
            reason="Special pre-open session 2023-07-20",
            entered_by="analyst",
            price_factor=computed.price,
            share_factor=computed.share,
            factor_method=computed.method,
            published_at=PREOPEN_DONE,
        ),
        now=BACKFILL,
    )
    prices = eod(closes(sid, dt.date(2023, 7, 18), ["2820.00", "2841.85", "2619.80"]))

    def close_on_19th(as_of: dt.date, knowledge_ts: dt.datetime) -> float:
        table = adjusted_eq_eod(
            prices, store, as_of=as_of, knowledge_ts=knowledge_ts, mode=Mode.SPLIT_ONLY
        )
        value: float = table.column("close").to_pylist()[1]
        return value

    assert close_on_19th(RIL_EX, PREOPEN_DONE) == pytest.approx(2580.00, abs=0.01)
    assert close_on_19th(dt.date(2023, 7, 31), end_of_day(dt.date(2023, 7, 31))) == pytest.approx(
        2580.00, abs=0.01
    )
    # Before 09:00 IST nothing is known; until the special session ends, no factor is.
    assert close_on_19th(RIL_EX, dt.datetime(2023, 7, 20, 8, 59, tzinfo=IST)) == 2841.85
    assert close_on_19th(RIL_EX, dt.datetime(2023, 7, 20, 9, 30, tzinfo=IST)) == 2841.85
    # Known, but the series is as of the last cum day.
    assert close_on_19th(dt.date(2023, 7, 19), end_of_day(RIL_EX)) == 2841.85
    (event,) = events_as_of(store, knowledge_ts=PREOPEN_DONE, security_id=sid)
    assert round(D("2841.85") * (event.price_factor or D(0)), 2) == D("2580.00")


def test_exchange_check_and_dividend_fill_write_new_versions(
    conn: psycopg.Connection[tuple[Any, ...]],
    store: CorporateActionStore,
    securities: dict[str, int],
) -> None:
    sid = securities["GENSOL"]
    dividend_ex = dt.date(2023, 9, 15)
    feed = parse_nse_corporate_actions(
        doc(
            [GENSOL, nse_record("GENSOL", "INE06H201014", "Dividend - Rs 2 Per Share", dividend_ex)]
        )
    )
    index = SecurityMaster(conn).identifier_index()
    ingest_announcements(store, index, feed.announcements, exchange="NSE", first_seen_at=BACKFILL)
    book = PriceBook.from_table(
        eod(
            [
                row(dt.date(2023, 9, 14), sid, "1800.00"),
                row(dividend_ex, sid, "1795.00", "1800.00"),
                row(dt.date(2023, 10, 16), sid, "2100.00"),
                row(GENSOL_EX, sid, "705.00", "700.00"),  # the exchange's adjusted previous close
            ]
        ),
        series=ADJUSTMENT.price_series,
    )

    (filled,) = fill_price_factors(store, book, ADJUSTMENT).filled
    assert (filled.version, filled.record.ca_type) == (2, CaType.DIVIDEND)
    assert filled.record.price_factor == D("0.99888888888889")  # (1800 - 2) / 1800 at 14 places
    report = check_against_exchange(store, book, ADJUSTMENT)
    (confirmed,) = report.confirmed
    assert (confirmed.version, confirmed.record.factor_status) == (2, "verified")
    assert "= 0.333333, expected 0.333333" in (confirmed.record.note or "")

    # Both passes are idempotent, and the versions are what the database returns.
    assert fill_price_factors(store, book, ADJUSTMENT).filled == []
    assert check_against_exchange(store, book, ADJUSTMENT).unchanged == 1
    current = {ca.record.ca_type: ca for ca in store.current(sid)}
    assert current[CaType.BONUS] == confirmed
    assert current[CaType.DIVIDEND] == filled
    assert [ca.version for ca in store.history(confirmed.ca_id)] == [1, 2]

    fully = adjusted_eq_eod(
        eod([row(dt.date(2023, 9, 14), sid, "1800.00"), row(GENSOL_EX, sid, "705.00", "700.00")]),
        store,
        as_of=GENSOL_EX,
        knowledge_ts=end_of_day(GENSOL_EX),
        mode=Mode.SPLIT_DIV,
    )
    assert fully.column("close").to_pylist()[0] == pytest.approx((1800 - 2) / 3)
