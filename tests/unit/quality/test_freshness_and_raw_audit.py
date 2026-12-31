"""Q20 (freshness, stale flags) and Q21 (stored files re-verified)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from bt.common.calendars import TradingCalendar
from bt.common.errors import ConfigError
from bt.common.timeutil import IST, UTC
from bt.data.quality import freshness as f
from bt.data.quality import raw_audit as audit
from bt.data.quality.config import PollFeed, load_dq
from bt.data.quality.freshness import FeedState
from bt.data.quality.result import Severity
from bt.data.store.raw import LocalBackend, LocalCatalog, RawDocument, RawStore
from tests.unit.quality.dq_fixtures import CONFIG

RULES = CONFIG.freshness
CM = RULES.session["NSE_CM_UDIFF"]
WED, THU, FRI, MON = (dt.date(2024, 3, d) for d in (6, 7, 8, 11))  # Friday is a holiday


def ist(day: dt.date, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST)


def cm_state(nse: TradingCalendar, now: dt.datetime, arrivals: dict) -> tuple:
    status = f.session_feed_status("NSE_CM_UDIFF", CM, nse, now, arrivals)
    return status.state, status.business_date


def test_a_session_feed_moves_from_due_to_stale_to_escalate(nse: TradingCalendar) -> None:
    yesterday = {WED: ist(WED, 18, 5)}
    # before today's file is expected, the session judged is yesterday's
    assert cm_state(nse, ist(THU, 17, 0), yesterday) == (FeedState.ON_TIME, WED)
    assert cm_state(nse, ist(THU, 17, 45), yesterday) == (FeedState.DUE, THU)
    assert cm_state(nse, ist(THU, 19, 29), yesterday) == (FeedState.DUE, THU)
    assert cm_state(nse, ist(THU, 19, 30), yesterday) == (FeedState.STALE, THU)
    assert cm_state(nse, ist(THU, 20, 30), yesterday) == (FeedState.ESCALATE, THU)
    arrived = {**yesterday, THU: ist(THU, 18, 20)}
    assert cm_state(nse, ist(THU, 21, 0), arrived) == (FeedState.ON_TIME, THU)
    late = {**yesterday, THU: ist(THU, 19, 31)}
    assert cm_state(nse, ist(THU, 21, 0), late) == (FeedState.LATE, THU)


def test_a_missing_file_stays_escalated_over_a_holiday_and_a_weekend(
    nse: TradingCalendar,
) -> None:
    assert not nse.is_session(FRI)
    assert cm_state(nse, ist(FRI, 12, 0), {}) == (FeedState.ESCALATE, THU)
    assert cm_state(nse, ist(MON, 9, 0), {}) == (FeedState.ESCALATE, THU)
    assert cm_state(nse, ist(MON, 9, 0), {THU: ist(FRI, 7, 0)}) == (FeedState.LATE, THU)
    assert cm_state(nse, ist(MON, 18, 0), {THU: ist(THU, 18, 0)}) == (FeedState.DUE, MON)


def test_a_feed_that_escalates_the_next_morning(nse: TradingCalendar) -> None:
    rule = RULES.session["PARTICIPANT_OI"]
    assert f.session_times(rule, THU) == (ist(THU, 19, 0), ist(THU, 22, 0), ist(FRI, 8, 30))

    def state(now: dt.datetime) -> FeedState:
        return f.session_feed_status("PARTICIPANT_OI", rule, nse, now, {}).state

    assert state(ist(THU, 23, 0)) is FeedState.STALE
    assert state(ist(FRI, 8, 29)) is FeedState.STALE
    assert state(ist(FRI, 8, 30)) is FeedState.ESCALATE


def test_a_file_that_comes_at_night_is_not_expected_before_the_next_morning(
    nse: TradingCalendar,
) -> None:
    rule = RULES.session["NSE_INDEX_CLOSE"]
    assert f.session_times(rule, THU) == (ist(FRI, 8, 0), ist(FRI, 8, 45), ist(FRI, 10, 0))

    def state(now: dt.datetime) -> tuple[FeedState, dt.date | None]:
        status = f.session_feed_status("NSE_INDEX_CLOSE", rule, nse, now, {WED: ist(THU, 8, 10)})
        return status.state, status.business_date

    assert state(ist(THU, 20, 0)) == state(ist(FRI, 7, 59)) == (FeedState.ON_TIME, WED)
    assert state(ist(FRI, 8, 0)) == (FeedState.DUE, THU)
    assert state(ist(FRI, 8, 45)) == (FeedState.STALE, THU)
    assert state(ist(MON, 9, 0)) == (FeedState.ESCALATE, THU)


def test_a_poll_feed_is_stale_when_the_last_success_is_too_old() -> None:
    # polled 08:00, 13:00, 21:00: 11.5 hours allowed
    rule = PollFeed(max_age_minutes=690, active_from="00:00", active_to="24:00")
    last = ist(THU, 21, 0)

    def state(now: dt.datetime, success: dt.datetime | None = last) -> FeedState:
        return f.poll_feed_status("x", rule, now, success).state

    assert state(ist(FRI, 8, 29)) is FeedState.ON_TIME
    assert state(ist(FRI, 8, 31)) is FeedState.STALE
    assert state(ist(FRI, 8, 31), None) is FeedState.STALE


def test_a_poll_feed_does_not_age_outside_its_active_hours() -> None:
    rule = RULES.poll["FILINGS"]  # 60 minutes, active 08:00 to 24:00
    last = ist(THU, 23, 30)

    def state(now: dt.datetime) -> FeedState:
        return f.poll_feed_status("FILINGS", rule, now, last).state

    assert state(ist(FRI, 7, 59)) is FeedState.ON_TIME  # 30 active minutes so far
    assert state(ist(FRI, 8, 30)) is FeedState.ON_TIME  # exactly 60
    assert state(ist(FRI, 8, 31)) is FeedState.STALE
    all_day = PollFeed(max_age_minutes=60, active_from="00:00", active_to="24:00")
    assert f.poll_feed_status("x", all_day, ist(FRI, 0, 31), last).stale
    # a success given in UTC is the same instant
    utc = last.astimezone(UTC)
    assert f.poll_feed_status("FILINGS", rule, ist(FRI, 8, 31), utc).stale


def test_q20_lists_stale_and_late_feeds_and_marks_the_ones_to_page(nse: TradingCalendar) -> None:
    now = ist(THU, 20, 45)
    statuses = f.freshness(
        RULES,
        nse,
        now,
        session_arrivals={
            "NSE_PR_BUNDLE": {THU: ist(THU, 18, 0)},
            "NSE_PRICE_BANDS": {THU: ist(THU, 19, 25)},
            "NSE_SURVEILLANCE": {THU: ist(THU, 19, 0)},
            **{
                feed: {WED: ist(THU, 8, 10)}
                for feed in ("NSE_FO_UDIFF", "NSE_FO_BAN", "NSE_INDEX_CLOSE", "NSE_SEC_BHAVDATA")
            },
        },
        poll_successes={"FILINGS": ist(THU, 20, 30)},
    )
    assert {s.feed: s.state for s in statuses} == {
        "NSE_CM_UDIFF": FeedState.ESCALATE,  # nothing arrived, past 20:30
        "NSE_PR_BUNDLE": FeedState.ON_TIME,
        "NSE_PRICE_BANDS": FeedState.LATE,  # arrived ten minutes after its deadline
        "NSE_SURVEILLANCE": FeedState.ON_TIME,
        "NSE_FO_UDIFF": FeedState.ON_TIME,
        "NSE_FO_BAN": FeedState.ON_TIME,
        "NSE_INDEX_CLOSE": FeedState.ON_TIME,
        "NSE_SEC_BHAVDATA": FeedState.ON_TIME,
        "PARTICIPANT_OI": FeedState.DUE,
        "FILINGS": FeedState.ON_TIME,
    }
    assert f.stale_feeds(statuses) == ["NSE_CM_UDIFF"]
    result = f.q20_freshness(statuses, now)
    assert (result.check_id, result.dataset, result.business_date) == ("Q20", "all", THU)
    assert (result.n_fail, result.n_checked, result.severity) == (2, 10, Severity.WARN)
    assert [(r["feed"], r["state"], r["page"]) for r in result.sample] == [
        ("NSE_CM_UDIFF", "ESCALATE", True),
        ("NSE_PRICE_BANDS", "LATE", False),
    ]
    on_time = [s for s in statuses if s.state in (FeedState.ON_TIME, FeedState.DUE)]
    assert not f.q20_freshness(on_time, now).failed


def test_freshness_config_is_validated(tmp_path: Path) -> None:
    text = (Path(__file__).parents[3] / "config" / "dq.yaml").read_text()
    for old, new in (
        (
            'sla: "19:30", escalate: "20:30"}\n    NSE_PR_BUNDLE',
            'sla: "21:30", escalate: "20:30"}\n    NSE_PR_BUNDLE',
        ),
        ('active_from: "08:00"', 'active_from: "24:00"'),
        (
            "    FILINGS:",
            '    NSE_CM_UDIFF: {max_age_minutes: 5, active_from: "00:00", active_to: "24:00"}\n'
            "    FILINGS:",
        ),
        ("min_history_sessions: 5", "min_history_sessions: 50"),
        (
            'expected: "17:45", sla: "19:30", escalate: "20:30"}\n    NSE_PR_BUNDLE',
            'expected: "25:00", sla: "19:30", escalate: "20:30"}\n    NSE_PR_BUNDLE',
        ),
    ):
        assert old in text
        (tmp_path / "dq.yaml").write_text(text.replace(old, new, 1))
        with pytest.raises(ConfigError):
            load_dq(tmp_path)


# --- Q21 ---------------------------------------------------------------------------------


def raw_store(root: Path, count: int) -> tuple[RawStore, list[RawDocument]]:
    store = RawStore(LocalBackend(root), LocalCatalog(root))
    documents = []
    for i in range(count):
        put = store.put(
            source="NSE_CM_UDIFF",
            content=f"file {i}".encode(),
            ext="csv",
            url=f"https://example.test/{i}",
            fetched_at=dt.datetime(2024, 3, 6, 13, 0, tzinfo=UTC),
            business_date=dt.date(2024, 1, 1) + dt.timedelta(days=i),
        )
        documents.append(put.document)
    return store, documents


def test_the_weekly_sample_is_repeatable_and_rotates() -> None:
    hashes = [f"{i:064x}" for i in range(20_000)]
    week10 = {h for h in hashes if audit.in_sample(h, "2024-W10", 0.01)}
    assert week10 == {h for h in hashes if audit.in_sample(h, "2024-W10", 0.01)}
    assert 150 <= len(week10) <= 250  # about 1%
    week11 = {h for h in hashes if audit.in_sample(h, "2024-W11", 0.01)}
    assert len(week10 & week11) < 20
    assert all(audit.in_sample(h, "any", 1.0) for h in hashes[:100])
    assert audit.week_label(dt.date(2024, 3, 6)) == "2024-W10"
    assert audit.week_label(dt.date(2024, 12, 30)) == "2025-W01"


def test_q21_a_stored_file_that_no_longer_matches_its_hash(tmp_path: Path) -> None:
    store, documents = raw_store(tmp_path, 12)
    day = dt.date(2024, 3, 6)
    clean = audit.q21_reverify(store, documents, day, fraction=1.0)
    assert (clean.failed, clean.n_checked) == (False, 12)

    rotten, gone = documents[3], documents[7]
    (tmp_path / rotten.storage_key).chmod(0o644)
    (tmp_path / rotten.storage_key).write_bytes(b"changed on disk")
    (tmp_path / gone.storage_key).unlink()
    result = audit.q21_reverify(store, documents, day, fraction=1.0)
    assert (result.n_fail, result.n_checked, result.blocks) == (2, 12, True)
    assert sorted(r["sha256"] for r in result.sample) == sorted([rotten.sha256, gone.sha256])
    assert result.dataset == "raw"


def test_q21_says_so_when_the_sample_is_empty(tmp_path: Path) -> None:
    store, documents = raw_store(tmp_path, 3)
    result = audit.q21_reverify(store, documents, dt.date(2024, 3, 6), fraction=0.0001)
    assert (result.judged, result.note) == (False, "no document of 3 fell in this week's sample")


def test_a_date_downloaded_again_with_other_bytes_is_a_reissue(tmp_path: Path) -> None:
    _store, documents = raw_store(tmp_path, 3)
    stored = {(d.source, d.business_date): [d] for d in documents}
    key0, key1, key2 = sorted(stored)
    refetched = {key0: documents[0].sha256, key1: "f" * 64}
    result = audit.reissue_check(stored, refetched, dt.date(2024, 3, 6))  # type: ignore[arg-type]
    assert (result.check_id, result.n_fail, result.n_checked) == ("REISSUE", 1, 2)
    assert result.sample[0]["business_date"] == key1[1]
    assert result.sample[0]["refetched"] == "f" * 64
    never_stored = {("NSE_CM_UDIFF", dt.date(2023, 1, 2)): "a" * 64}
    assert audit.reissue_check(stored, never_stored, dt.date(2024, 3, 6)).n_fail == 1  # type: ignore[arg-type]
    assert key2 in stored
