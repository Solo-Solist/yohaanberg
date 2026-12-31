"""The evening run without a database: which sessions are due, which files are waited for, and
what the messages say. The run itself: tests/integration/test_evening.py (P4-03)."""

from __future__ import annotations

import datetime as dt

import pytest

from bt.common.timeutil import IST
from bt.data.evening import Files, Rules, Taken, due, few, last_session, waiting
from bt.data.parsers.cm_bhavcopy import CmFormat
from bt.data.parsers.fo_bhavcopy import FoFormat
from bt.data.quality.result import DqBlocked, DqReport, result
from bt.data.quality.result import Severity as Level
from bt.data.store.publish import EQ_EOD, EQ_SIZE, FO_EOD, INDEX_EOD
from bt.data.store.release import Release, ReleaseFile
from bt.jobs.evening import ROWS, told, what_to_do
from bt.live.notifier import Alert, Severity
from tests.conftest import CONFIG_DIR

RULES = Rules.load(CONFIG_DIR)
THU, FRI, MON = dt.date(2026, 6, 4), dt.date(2026, 6, 5), dt.date(2026, 6, 8)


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


def test_the_window_of_corporate_actions_is_as_wide_as_one_answer() -> None:
    start, end = RULES.window(FRI)
    assert start == dt.date(2026, 5, 26)
    assert (end - start).days + 1 == RULES.sources.feeds["NSE_CA_API"].max_window_days


def test_only_files_with_a_deadline_are_waited_for() -> None:
    prices, levels, needless = "NSE_CM_UDIFF", "NSE_INDEX_CLOSE", "NSE_SEC_BHAVDATA"
    lists = ("NSE_PRICE_BANDS", "NSE_CA_API", "NSE_MEMBERS_500")
    names = (prices, levels, needless, "NSE_FO_UDIFF", *lists)
    files = Files(FRI, MON, missing=dict.fromkeys(names, "404"))

    def late(clock: str) -> set[str]:
        return {*waiting(files, RULES, at(FRI, clock))}

    assert late("19:29") == {prices, levels, needless, "NSE_FO_UDIFF"}
    assert late("19:30") == late("19:59") == {prices, levels, "NSE_FO_UDIFF"}
    assert late("20:00") == late("20:29") == {prices, levels}  # without them there is no session
    assert late("20:30") == set()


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
    assert told([taken(FRI, changed=same)]) is None
    assert message(taken(FRI, changed=same, lines=1)).body.splitlines()[1] == "line 0"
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
