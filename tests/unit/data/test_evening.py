"""The evening run without a database: which sessions are due, which files are waited for, and
what the messages say. The run itself: tests/integration/test_evening.py (P4-03)."""

from __future__ import annotations

import datetime as dt
from typing import cast

import pytest

from bt.common.timeutil import IST
from bt.data.evening import (
    File,
    Files,
    Rules,
    Taken,
    due,
    few,
    gaps,
    last_session,
    unfinished,
    waiting,
)
from bt.data.parsers.cm_bhavcopy import CmFormat
from bt.data.parsers.fo_bhavcopy import FoFormat
from bt.data.quality.result import DqBlocked, DqReport, result
from bt.data.quality.result import Severity as Level
from bt.data.store.publish import EQ_EOD, EQ_SIZE, FO_EOD, INDEX_EOD
from bt.data.store.raw import RawDocument, RawStore
from bt.data.store.release import Release, ReleaseFile
from bt.jobs.evening import ROWS, told, what_to_do
from bt.live.notifier import Alert, Severity
from tests.conftest import CONFIG_DIR

RULES = Rules.load(CONFIG_DIR)
THU, FRI, SAT, MON = (dt.date(2026, 6, day) for day in (4, 5, 6, 8))


def at(day: dt.date, clock: str) -> dt.datetime:
    return dt.datetime.combine(day, dt.time.fromisoformat(clock), IST)


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (at(THU, "23:00"), ()),
        (at(FRI, "17:44"), ()),
        (at(FRI, "17:45"), (FRI,)),
        (at(FRI + dt.timedelta(days=1), "12:00"), (FRI,)),  # a Saturday
        (at(MON, "09:00"), (FRI,)),
        (at(MON, "17:45"), (FRI, MON)),
        (at(dt.date(2026, 6, 1), "20:00"), ()),
    ],
)
def test_a_session_is_due_when_its_bhavcopy_should_be_there(
    now: dt.datetime, expected: tuple[dt.date, ...]
) -> None:
    assert due(RULES, THU, now) == expected


def test_the_formats_follow_the_date() -> None:
    assert RULES.formats(dt.date(2024, 7, 5)) == (CmFormat.LEGACY, FoFormat.LEGACY)
    assert RULES.formats(dt.date(2024, 7, 8)) == (CmFormat.UDIFF, FoFormat.UDIFF)


PRICES, BUNDLE, LEVELS = "NSE_CM_UDIFF", "NSE_PR_BUNDLE", "NSE_INDEX_CLOSE"
LISTS = ("NSE_PRICE_BANDS", "NSE_SURVEILLANCE")
NIGHT = {LEVELS, "NSE_SEC_BHAVDATA", "NSE_FO_UDIFF", "NSE_FO_BAN"}


def without(*names: str, but: tuple[str, ...] = ()) -> Files:
    """Friday, when only the files of ``but`` are there."""
    found = {name: File(cast(RawDocument, None), b"", FRI) for name in but}
    return Files(FRI, MON, found, dict.fromkeys(names, "404"))


def test_files_are_waited_for_until_their_deadline() -> None:
    files = without(PRICES, BUNDLE, *LISTS, *NIGHT, "NSE_MEMBERS_500")

    def late(at_that_time: dt.datetime, files: Files = files) -> set[str]:
        return {*waiting(files, RULES, at_that_time)}

    assert late(at(FRI, "19:14")) == {PRICES, BUNDLE, *LISTS}
    assert late(at(FRI, "19:15")) == late(at(FRI, "20:29")) == {PRICES, BUNDLE}
    assert late(at(FRI, "20:30")) == late(at(FRI, "23:59")) == set()
    # Without the levels there is no session, and the bundle has them as well.
    spared = without(BUNDLE, but=(PRICES, LEVELS))
    assert (late(at(FRI, "19:29"), spared), late(at(FRI, "19:30"), spared)) == ({BUNDLE}, set())
    # What comes at night is there in the morning.
    assert late(at(SAT, "08:44")) == NIGHT
    assert late(at(SAT, "08:45")) == {LEVELS}
    assert late(at(SAT, "10:00")) == late(at(MON, "08:10")) == set()


def test_a_file_is_a_gap_when_its_time_is_over() -> None:
    files = without(BUNDLE, *NIGHT, "NSE_MEMBERS_500", but=(PRICES, *LISTS))

    def missing(at_that_time: dt.datetime) -> set[str]:
        return {*gaps(files, RULES, at_that_time)}

    assert missing(at(FRI, "19:29")) == {"NSE_MEMBERS_500"}  # it has no deadline
    assert missing(at(FRI, "19:30")) == {"NSE_MEMBERS_500", BUNDLE}
    assert missing(at(SAT, "08:44")) == {"NSE_MEMBERS_500", BUNDLE}
    assert missing(at(SAT, "08:45")) == {"NSE_MEMBERS_500", BUNDLE, *NIGHT}
    files.missing |= {"NSE_PRICE_BANDS": "cannot be read", BUNDLE + " band hits": "cannot be read"}
    assert missing(at(FRI, "18:00")) == {
        "NSE_MEMBERS_500", "NSE_PRICE_BANDS", BUNDLE + " band hits"
    }  # fmt: skip


def test_a_session_is_unfinished_until_the_files_of_the_night_are_in() -> None:
    held = set[tuple[str, dt.date]]()

    class Raw:
        def find_by_date(self, source: str, day: dt.date) -> list[int]:
            return [1] * ((source, day) in held)

    raw = cast(RawStore, Raw())
    for source in NIGHT:
        assert unfinished(raw, RULES, FRI)
        held.add((source, MON if source == "NSE_FO_BAN" else FRI))
    assert not unfinished(raw, RULES, FRI)
    # A file that NSE did not have at the time is none that will come.
    early = dt.date(2012, 1, 31)
    assert unfinished(raw, RULES, early)
    held.add(("NSE_FO_BAN", dt.date(2012, 2, 1)))
    assert not unfinished(raw, RULES, early)


def test_the_last_session_is_the_one_with_prices() -> None:
    def file(dataset: str, last: dt.date | None) -> ReleaseFile:
        return ReleaseFile(dataset, f"{dataset}{last}", "0", 1, last, last)

    files = (file("eq_eod", THU), file("eq_eod", FRI), file("fo_eod", MON), file("eq_eod", None))
    release = Release(1, at(FRI, "20:00"), "daily", "x", None, None, files)
    assert last_session(release) == FRI
    assert last_session(Release(1, at(FRI, "20:00"), "daily", "x", None, None, files[2:])) is None
    assert last_session(None) is None


def test_long_lists_are_cut() -> None:
    assert few("abc") == "a, b, c"
    assert few("abcdefgh") == "a, b, c, d, e, f, g, h"
    assert few("abcdefghi") == "a, b, c, d, e, f, g, h and 1 more"
    assert few("abc", 2, 100) == "a, b and 98 more"
    assert few("ab", 5, 100) == "a, b and 98 more"
    assert few([]) == ""


def taken(
    day: dt.date,
    *,
    missing: dict[str, str] | None = None,
    lines: int = 0,
    changed: dict[str, int] | None = None,
) -> Taken:
    release = Release(7, at(day, "20:00"), "daily", "x", None, None, ())
    rows = [{"symbol": f"S{n}"} for n in range(25)]
    report = DqReport(
        [
            result("Q20", "all", day, Level.WARN, [{"feed": "X"}], 9),
            result("Q02", "eq_eod", day, Level.BLOCK, [], 9),
            result("Q06", "eq_eod", day, Level.WARN, rows, 1980),
        ]
    )
    news = [f"line {n}" for n in range(lines)]
    held = {"eq_eod": 2914, "fo_eod": 41200}
    return Taken(day, release, held, changed or {}, news, report, missing or {})


def message(*sessions: Taken) -> Alert:
    alert = told(sessions)
    assert alert is not None
    return alert


def test_the_message_of_an_evening() -> None:
    alert = message(taken(FRI, missing={"NSE_FO_BAN": "no file"}, lines=1))
    assert (alert.severity, alert.title) == (Severity.P3, "2026-06-05: the data is in")
    assert alert.body.splitlines() == [
        "2,914 rows of shares and bonds, 41,200 futures and options. Release 7.",
        "Without NSE_FO_BAN: no file",
        "line 0",
        "Q06 jumps without a corporate action, 25 of 1,980 (eq_eod): S0, S1, S2, S3, S4 and 20"
        " more",
    ]


def test_a_second_look_that_brings_nothing_new_is_not_told() -> None:
    same = {"eq_eod": 0, "fo_eod": 0}
    assert told([taken(FRI, changed=same, lines=1)]) is None  # it was told the first time
    only = message(taken(THU, changed=same, lines=1), taken(FRI, lines=1))
    assert only == message(taken(FRI, lines=1))
    late = message(taken(FRI, changed=same, missing={"NSE_FO_BAN": "no file"}))
    assert late.body.splitlines()[1] == "Without NSE_FO_BAN: no file"
    alert = message(taken(FRI, changed={"eq_eod": 1200, "fo_eod": 0}))
    assert (alert.severity, alert.title) == (Severity.P3, "2026-06-05: the data is in")
    assert alert.body.splitlines()[1] == "New or corrected: 1,200 rows of shares and bonds"
    assert "Q06 jumps" in alert.body


def test_the_message_of_several_sessions_names_the_day_of_each_line() -> None:
    gap = {"NSE_SEC_BHAVDATA": "404"}
    alert = message(taken(THU, missing=gap), taken(FRI))
    assert alert.severity is Severity.P2
    assert alert.title == "2026-06-05: the data is in, with gaps (2 sessions from 2026-06-04)"
    assert alert.body.splitlines()[2:] == [
        "2026-06-04: Without NSE_SEC_BHAVDATA: 404",
        "2026-06-04: Q06 jumps without a corporate action, 25 of 1,980 (eq_eod): S0, S1, S2, S3,"
        " S4 and 20 more",
    ]
    long = message(taken(FRI, lines=40)).body.splitlines()
    assert (len(long), long[-1]) == (31, "and 12 more lines")


def test_a_failed_check_is_shown_with_its_rows() -> None:
    rows = [{"symbol": f"S{n}", "high": 1} for n in range(4)]
    failed = [
        result("Q01", "eq_eod", FRI, Level.BLOCK, rows, 2000),
        result("Q23", "index_eod", FRI, Level.BLOCK, [{"index_code": "NIFTY50"}], 3),
    ]
    text = what_to_do(FRI, DqBlocked(failed), again=False, first=None).splitlines()
    assert text[:7] == [
        "Q01 prices that contradict each other, 4 of 2,000 (eq_eod): S0, S1, S2, S3",
        "  symbol S0, high 1",
        "  symbol S1, high 1",
        "  symbol S2, high 1",
        "Q23 indices without a level, 1 of 3 (index_eod): NIFTY50",
        "  index_code NIFTY50",
        "There are no new signals and tickets until this session is in.",
    ]
    second = what_to_do(FRI, DqBlocked(failed), again=True, first=None).splitlines()
    assert second[6] == "What is there of this session stays as it is."
    assert second[:6] + second[7:] == text[:6] + text[7:]
    assert text[-1].startswith("3. ")
    assert '--accept Q01 --accept Q23 --because "REASON"' in text[-1]


def test_every_dataset_of_a_session_has_a_name() -> None:
    assert ROWS.keys() == {spec.name for spec in (EQ_EOD, EQ_SIZE, FO_EOD, INDEX_EOD)}
