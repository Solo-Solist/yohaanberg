"""The schedule without a database (P4-13): when a job starts, and when somebody is told what.
Whole days are in tests/integration/test_trading_days.py."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from bt.common.config import load_yaml_model
from bt.common.errors import ConfigError
from bt.common.timeutil import IST
from bt.jobs import BROKE, WAIT
from bt.jobs.schedule import STOPPED, what
from bt.live.schedule import Job, Run, Schedule, Step
from tests.conftest import CONFIG_DIR

DAY = dt.date(2026, 6, 2)
FILES = Job(
    name="Files", run="files --all", at=dt.time(17, 45), late=dt.time(21), until=dt.time(21, 50),
    every=10, help="Look at the exchange.",
)  # fmt: skip
SPARE = FILES.model_copy(update={"late": None})
LOGIN = Job(
    name="Login", run="login", at=dt.time(8, 20), late=dt.time(8, 40), again=5, until=dt.time(9),
)  # fmt: skip
WATCH = Job(
    name="Watch", run="watch {book}", at=dt.time(9, 16), until=dt.time(15, 29), every=1,
    repeats=True,
)  # fmt: skip


def at(clock: str) -> dt.datetime:
    return dt.datetime.combine(DAY, dt.time.fromisoformat(clock), IST)


def ran(
    code: int | None, start: str, end: str | None = None, said: str = "", told: str = ""
) -> Run:
    ended = None if code is None else at(end or start)
    return Run(1, at(start), ended, code, said, at(told) if told else None)


def never(_: str) -> dt.date:
    raise AssertionError("nobody has to look at the data")


# -------------------------------------------------------------------------- the settings


def test_the_jobs_that_are_shipped_follow_the_day() -> None:
    jobs = load_yaml_model(CONFIG_DIR / "schedule.yaml", Schedule).jobs
    assert [job.at for job in jobs] == sorted(job.at for job in jobs)
    # A decision has to be on record before 09:00, and the watch starts with the market.
    morning = next(job for job in jobs if job.name == "Targets of the morning")
    assert morning.until < dt.time(9) <= jobs[jobs.index(morning) + 1].at


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ('at: "22:00"', "at, late and until have to follow each other"),
        ('late: "17:44"', "at, late and until have to follow each other"),
        ('late: "21:51"', "at, late and until have to follow each other"),
        ("needs: data", "a job that needs something also needs `late`"),
        ("every: 0", "greater than 0"),
        ("again: 0", "greater than 0"),
        ("limit: 0", "greater than 0"),
        ("sometimes: true", "sometimes"),
    ],
)
def test_a_job_that_cannot_be(tmp_path: Path, line: str, problem: str) -> None:
    fields = {"at": 'at: "17:45"', "until": 'until: "21:50"'} | {line.partition(":")[0]: line}
    file = tmp_path / "schedule.yaml"
    file.write_text("jobs:\n- name: Files\n  run: files\n  " + "\n  ".join(fields.values()))
    with pytest.raises(ConfigError, match=problem):
        load_yaml_model(file, Schedule)


def test_what_the_file_does_not_say() -> None:
    job = Job(name="Files", run="files", at=dt.time(17, 45), until=dt.time(21))
    assert (job.every, job.again, job.limit) == (5, 30, 10)  # as its first lines tell


def test_two_jobs_with_one_name() -> None:
    with pytest.raises(ValueError, match="two jobs have the same name"):
        Schedule(jobs=(FILES, WATCH, SPARE))


def test_a_job_for_a_book() -> None:
    step = Step(WATCH, DAY, "E 2")
    assert (step.name, step.arguments) == ("Watch, E 2", ["watch", "E 2"])
    assert (Step(FILES, DAY).name, Step(FILES, DAY).arguments) == ("Files", ["files", "--all"])


# ----------------------------------------------------------------------------- when it starts


@pytest.mark.parametrize(
    ("now", "run", "starts"),
    [
        ("17:44:59", Run(), False),
        ("17:45", Run(), True),
        ("21:50:59", Run(), True),
        ("21:51", Run(), False),
        # it is done, or has said itself what is wrong
        ("19:00", ran(0, "17:45"), False),
        ("19:00", ran(1, "17:45"), False),
        # it waits or broke off: ten minutes from the minute in which it ended
        ("18:04:59", ran(WAIT, "17:45:02", "17:55:58"), False),
        ("18:05", ran(WAIT, "17:45:02", "17:55:58"), True),
        ("18:05", ran(BROKE, "17:45:02", "17:55:58"), True),
        ("18:05", ran(STOPPED, "17:45:02", "17:55:58"), True),
        ("21:51", ran(WAIT, "17:45"), False),
        # the schedule ended while it was at work
        ("17:54", ran(None, "17:45"), False),
        ("17:55", ran(None, "17:45"), True),
        # somebody was told that it never started
        ("21:30", Run(told_at=at("21:00")), True),
    ],
)
def test_when_a_job_starts(now: str, run: Run, starts: bool) -> None:
    assert Step(FILES, DAY, run=run).due(at(now), never) is starts


@pytest.mark.parametrize(
    ("now", "run", "starts"),
    [
        ("09:15:59", Run(), False),
        ("09:16", Run(), True),
        ("10:00:59", ran(0, "10:00:01", "10:00:03"), False),
        ("10:01", ran(0, "10:00:01", "10:00:58"), True),
        ("10:01", ran(1, "10:00:01", "10:00:58"), True),
        ("10:01", ran(BROKE, "10:00:01"), True),
        ("15:29:59", ran(0, "15:28:01"), True),
        ("15:29:59", ran(0, "15:29:01"), False),
        ("15:30", ran(0, "15:28:01"), False),
    ],
)
def test_a_watch_starts_every_minute(now: str, run: Run, starts: bool) -> None:
    assert Step(WATCH, DAY, "E1", run).due(at(now), never) is starts


@pytest.mark.parametrize("needs", ["data", "targets"])
def test_a_job_waits_for_the_data_of_its_day(needs: str) -> None:
    step = Step(FILES.model_copy(update={"needs": needs}), DAY)

    def has(day: dt.date | None, now: str) -> bool:
        return step.due(at(now), {needs: day}.__getitem__)

    before, after = DAY - dt.timedelta(days=1), DAY + dt.timedelta(days=1)
    assert [has(day, "18:00") for day in (None, before, DAY, after)] == [False, False, True, True]
    assert [has(day, "20:59:59") for day in (None, before)] == [False, False]
    # It is late: it starts and says itself what is missing.
    assert step.due(at("21:00"), never)
    assert not step.due(at("17:44"), never)


# -------------------------------------------------------------------- when somebody is told


@pytest.mark.parametrize(
    ("job", "now", "run", "tells"),
    [
        (FILES, "20:59:59", Run(), False),
        (FILES, "21:00", Run(), True),
        (FILES, "21:00", ran(WAIT, "20:55"), True),
        (FILES, "21:00", ran(None, "20:55"), True),
        (FILES, "21:00", ran(0, "20:55"), False),
        (FILES, "21:00", ran(1, "20:55"), False),
        # once more after half an hour, as long as it is tried again
        (FILES, "21:29:59", ran(WAIT, "21:25", told="21:00"), False),
        (FILES, "21:30", ran(WAIT, "21:25", told="21:00"), True),
        (FILES, "21:30:00", ran(WAIT, "21:25", told="21:00:59"), True),
        (FILES, "21:50:30", ran(WAIT, "21:45", told="21:20"), True),
        (FILES, "21:51", ran(WAIT, "21:45", told="21:20"), False),
        (FILES, "23:00", Run(), True),  # nobody knows it yet
        # one that broke off is told at once
        (FILES, "17:46", ran(BROKE, "17:45"), True),
        (FILES, "18:00", ran(STOPPED, "17:55", told="17:46"), False),
        (FILES, "18:16", ran(-9, "18:15", told="17:46"), True),
        # without `late` it is told when it is not done in the end
        (SPARE, "21:49", ran(WAIT, "21:45"), False),
        (SPARE, "21:50", ran(WAIT, "21:45"), True),
        (SPARE, "22:20", ran(WAIT, "21:45", told="21:50"), False),
        (SPARE, "17:46", ran(BROKE, "17:45"), True),
        # a watch that was at work until the end
        (WATCH, "12:00", ran(0, "11:00"), False),
        (WATCH, "15:29", ran(0, "15:28"), False),
        (WATCH, "15:40", ran(0, "15:25"), False),
        (WATCH, "15:40", ran(1, "15:29"), False),
        (WATCH, "15:40", ran(0, "15:24"), True),
        (WATCH, "15:40", ran(None, "15:29"), True),
        (WATCH, "10:00", ran(BROKE, "10:00"), True),
        (LOGIN, "08:44", ran(WAIT, "08:40", told="08:40"), False),
        (LOGIN, "08:45", ran(WAIT, "08:45", told="08:40"), True),
    ],
)
def test_when_somebody_is_told(job: Job, now: str, run: Run, tells: bool) -> None:
    assert Step(job, DAY, run=run).untold(at(now)) is tells


@pytest.mark.parametrize(
    ("now", "run", "tells", "state"),
    [
        ("20:59", Run(), False, "later"),
        ("21:00", Run(), False, "missed"),
        ("21:00", ran(None, "20:55"), True, "wrong"),
        ("21:00", ran(WAIT, "20:55"), True, "wrong"),
        ("18:00", ran(BROKE, "17:45"), True, "wrong"),
        ("21:00", ran(0, "20:55"), False, "done"),
    ],
)
def test_a_job_that_nobody_minds_to_have_missed(
    now: str, run: Run, tells: bool, state: str
) -> None:
    step = Step(FILES, DAY, run=run, spare=True)
    assert (step.untold(at(now)), step.state(at(now))) == (tells, state)


@pytest.mark.parametrize(
    ("job", "now", "grave"),
    [(FILES, "18:00", True), (FILES, "23:00", True), (SPARE, "18:00", False),
     (WATCH, "15:28:59", True), (WATCH, "15:29", False)],
)  # fmt: skip
def test_what_cannot_wait(job: Job, now: str, grave: bool) -> None:
    assert Step(job, DAY).grave(at(now)) is grave


@pytest.mark.parametrize(
    ("job", "now", "run", "state"),
    [
        (FILES, "12:00", Run(), "later"),
        (FILES, "20:59", Run(), "later"),
        (FILES, "21:00", Run(), "wrong"),
        (FILES, "18:00", ran(None, "17:45"), "now"),
        (FILES, "18:00", ran(WAIT, "17:45"), "now"),
        (FILES, "21:00", ran(WAIT, "17:45"), "wrong"),
        (FILES, "18:00", ran(BROKE, "17:45"), "wrong"),
        (FILES, "18:00", ran(1, "17:45"), "wrong"),
        (FILES, "18:00", ran(0, "17:45"), "done"),
        (FILES, "23:00", ran(0, "17:45"), "done"),
        (WATCH, "09:00", Run(), "later"),
        (WATCH, "12:00", ran(0, "12:00"), "now"),
        (WATCH, "15:28", ran(0, "15:28"), "now"),
        (WATCH, "12:00", ran(1, "12:00"), "wrong"),
        (WATCH, "15:29", ran(0, "15:28"), "done"),
        (WATCH, "20:00", ran(0, "15:29"), "done"),
        (WATCH, "20:00", ran(0, "14:00"), "wrong"),
    ],
)
def test_what_the_page_shows(job: Job, now: str, run: Run, state: str) -> None:
    assert Step(job, DAY, run=run).state(at(now)) == state


@pytest.mark.parametrize(
    ("job", "now", "run", "lines"),
    [
        (FILES, "21:00", Run(), [
            "Files: it never started",
            "Look at the exchange.",
            "It is tried again until 21:50. By hand: python -m bt.jobs.files --all",
        ]),
        (FILES, "21:50", ran(None, "21:45"), [
            "Files: it did not end",
            "Look at the exchange.",
            "By hand: python -m bt.jobs.files --all",
        ]),
        (WATCH, "10:00", ran(BROKE, "10:00", said="KeyError: 'x'"), [
            "Watch, E 1: KeyError: 'x'",
            "It is tried again until 15:29. By hand: python -m bt.jobs.watch 'E 1'",
        ]),
        (WATCH, "10:00", ran(2, "10:00"), [
            "Watch, E 1: exit code 2",
            "It is tried again until 15:29. By hand: python -m bt.jobs.watch 'E 1'",
        ]),
        (WATCH, "17:00", ran(0, "13:59:10", said="all is well"), [
            "Watch, E 1: the last time at 13:59",
        ]),
        (WATCH, "17:00", ran(BROKE, "15:29", said="KeyError: 'x'"), ["Watch, E 1: KeyError: 'x'"]),
        (WATCH, "17:00", Run(), ["Watch, E 1: it never started"]),
    ],
)  # fmt: skip
def test_the_words(job: Job, now: str, run: Run, lines: list[str]) -> None:
    book = "E 1" if job is WATCH else None
    assert what(Step(job, DAY, book, run), at(now)) == lines
