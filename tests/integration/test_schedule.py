"""The program that starts the jobs (P4-13), minute by minute with a real database and made-up
jobs. With the real jobs: tests/integration/test_trading_days.py."""

from __future__ import annotations

import datetime as dt
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal as D
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from bt.api.app import create_app
from bt.common.calendars import TradingCalendar
from bt.common.rules.models import Side
from bt.common.settings import Settings
from bt.common.timeutil import IST, to_ist
from bt.data.evening import alone
from bt.jobs import BROKE, WAIT
from bt.jobs import schedule as job
from bt.jobs.schedule import STOPPED, child
from bt.live import plans, schedule
from bt.live.executions import Trade, adopt, override
from bt.live.nav import pay_in
from bt.live.notifier import Alert, Outcome
from bt.live.schedule import Run
from tests.conftest import CONFIG_DIR, REPO
from tests.integration.test_executions import FIRST, SECOND, at, clock, give_out, own
from tests.integration.test_signal_log import new_database
from tests.unit.live.ticket_fixtures import EVENING

pytestmark = pytest.mark.integration
__all__ = ["own"]
FRI, SUN, MON, TUE, WED, THU = (dt.date(2026, 6, day) for day in (5, 7, 8, 9, 10, 11))
ONE = '{name: One, run: one, at: "09:00", until: "10:00"}'
LATE = '{name: Late, run: late, at: "09:00", late: "09:20", until: "10:05", help: Look at it.}'
WATCH = '{name: Watch, run: watch, at: "09:16", every: 1, until: "15:29", repeats: true}'


NOBODY = "postgresql://bt@127.0.0.1:1/none"


class Over(BaseException):
    """The time of the test has come to its end."""


@dataclass
class Machine:
    """A machine with a clock of its own. ``codes``: how a job ends, one after the other; the
    last one stays."""

    dsn: str
    home: Path
    codes: dict[str, list[int]] = field(default_factory=dict)
    takes: dict[str, float] = field(default_factory=dict)  # minutes
    events: list[tuple[dt.datetime, Callable[[], object]]] = field(default_factory=list)
    outcome: Any = Outcome.SENT
    ran: list[tuple[str, str]] = field(default_factory=list)
    limits: dict[str, dt.timedelta] = field(default_factory=dict)
    sent: list[tuple[str, str, str]] = field(default_factory=list)
    said: list[str] = field(default_factory=list)  # what the messages say below the title
    signs: list[tuple[str, bool]] = field(default_factory=list)  # to the service outside
    time: dt.datetime = field(init=False)
    end: dt.datetime = field(init=False)

    def jobs(self, *lines: str) -> None:
        shutil.copytree(CONFIG_DIR / "calendars", self.home / "calendars", dirs_exist_ok=True)
        (self.home / "schedule.yaml").write_text(
            "jobs:\n" + "".join(f"- {line}\n" for line in lines)
        )

    @property
    def clock(self) -> str:
        return f"{to_ist(self.time):%a %H:%M}"

    def now(self) -> dt.datetime:
        return self.time

    def sleep(self, seconds: float) -> None:
        assert 0 < seconds <= 60
        self.time += dt.timedelta(seconds=seconds)
        while self.events and self.events[0][0] <= self.time:
            self.events.pop(0)[1]()
        if self.time >= self.end:
            raise Over

    def run(
        self, arguments: Sequence[str], limit: dt.timedelta, alive: Callable[[], None]
    ) -> tuple[int, str]:
        name = " ".join(arguments)
        self.ran.append((self.clock, name))
        self.limits[name] = limit
        self.time += dt.timedelta(minutes=self.takes.get(name, 0.05))
        alive()  # a real one gives a sign every minute
        codes = self.codes.get(name, [0])
        code = codes.pop(0) if len(codes) > 1 else codes[0]
        return code, f"code {code}"

    def send(self, alert: Alert, _: Settings) -> Outcome:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        if self.outcome is not Outcome.FAILED:
            self.sent.append((self.clock, alert.severity, alert.title))
            self.said.append(alert.body)
        outcome: Outcome = self.outcome
        return outcome

    def outside(self, _: Settings, *, well: bool) -> None:
        self.signs.append((self.clock, well))

    def go(self, start: dt.datetime, end: dt.datetime, dsn: str = "") -> None:
        self.time, self.end = start, end
        settings = Settings(
            _env_file=None, env="test", postgres_dsn=dsn or self.dsn, config_dir=self.home,
            lake_root=self.home / "lake",
        )  # fmt: skip
        with pytest.raises(Over):
            job.main([], settings, self.send, self, self.run, self.sleep, self.outside)

    def day(self, day: dt.date = TUE, start: str = "08:30", end: str = "12:00") -> None:
        """It was at work until ``start``."""
        with psycopg.connect(self.dsn) as conn:
            schedule.alive(conn, ist(day, start))
        self.go(ist(day, start), ist(day, end))

    def row(self, name: str, day: dt.date = TUE) -> Run:
        query = """
            SELECT tries, started_at, ended_at, code, said, told_at FROM ops.job_run
             WHERE day = %s AND job = %s
        """
        with psycopg.connect(self.dsn) as conn:
            (found,) = conn.execute(query, [day, name]).fetchall()
        return Run(*found)


def ist(day: dt.date, text: str) -> dt.datetime:
    return dt.datetime.combine(day, dt.time.fromisoformat(text), IST)


@pytest.fixture
def machine(own: str, tmp_path: Path) -> Machine:
    return Machine(own, tmp_path)


# ---------------------------------------------------------------------------- the jobs


def test_the_jobs_of_a_day_start_in_their_order(machine: Machine) -> None:
    machine.jobs(ONE, '{name: Two, run: two --fast, at: "09:00", until: "10:00"}',
                 '{name: Three, run: three, at: "11:30", until: "11:30"}')  # fmt: skip
    machine.takes["one"] = 7
    machine.day()
    assert machine.ran == [
        ("Tue 09:00", "one"),
        ("Tue 09:07", "two --fast"),
        ("Tue 11:30", "three"),
    ]
    assert machine.sent == []
    assert machine.row("One") == Run(1, ist(TUE, "09:00"), ist(TUE, "09:07"), 0, "code 0", None)


def test_a_job_does_not_start_when_the_one_before_it_took_all_its_time(machine: Machine) -> None:
    machine.jobs('{name: Long, run: long, at: "09:00", until: "10:00", limit: 90}', ONE)
    machine.takes["long"] = 61
    machine.day()
    assert machine.ran == [("Tue 09:00", "long")]
    assert machine.limits == {"long": dt.timedelta(minutes=90)}
    assert machine.sent == [("Tue 10:01", "P2", "One: not done")]
    assert machine.said == ["One: it never started\nBy hand: python -m bt.jobs.one"]


def test_a_job_that_has_to_wait_is_tried_again(machine: Machine) -> None:
    machine.jobs(ONE)
    machine.codes["one"] = [WAIT, WAIT, WAIT, 0]
    machine.takes["one"] = 1.5
    machine.day()
    # five minutes from the minute in which it ended
    assert [when for when, _ in machine.ran] == ["Tue 09:00", "Tue 09:06", "Tue 09:12", "Tue 09:18"]
    assert (machine.row("One").tries, machine.sent) == (4, [])


def test_a_job_that_is_not_done_in_the_end_is_told_once(machine: Machine) -> None:
    machine.jobs(ONE, '{name: Two, run: two, at: "09:30", until: "10:00", help: Look at it.}')
    machine.codes = {"one": [WAIT], "two": [WAIT]}
    machine.day()
    assert machine.ran[-1] == ("Tue 10:00", "two")
    assert machine.sent == [("Tue 10:00", "P2", "2 jobs are not done")]
    assert machine.said[0].splitlines() == [
        "One: code 3", "By hand: python -m bt.jobs.one",
        "Two: code 3", "Look at it.", "By hand: python -m bt.jobs.two",
    ]  # fmt: skip


def test_a_late_job_is_told_every_half_hour_until_it_is_done(machine: Machine) -> None:
    machine.jobs(LATE)
    machine.codes["late"] = [WAIT] * 11 + [0]
    machine.takes["late"] = 0.1
    machine.day()
    assert machine.sent == [
        ("Tue 09:20", "P1", "Late: not done"),
        ("Tue 09:50", "P1", "Late: not done"),
        ("Tue 09:55", "P3", "Late: all right now"),
    ]
    assert machine.said == [
        "Late: code 3\nLook at it.\nIt is tried again until 10:05. By hand: python -m bt.jobs.late",
        "Late: code 3\nLook at it.\nIt is tried again until 10:05. By hand: python -m bt.jobs.late",
        "code 0",
    ]
    assert machine.row("Late").told_at is None


def test_a_job_that_says_itself_what_is_wrong_ends_the_matter(machine: Machine) -> None:
    machine.jobs(LATE)
    machine.codes["late"] = [WAIT] * 5 + [1]
    machine.day()
    assert machine.ran[-1] == ("Tue 09:25", "late")
    assert machine.sent == [("Tue 09:20", "P1", "Late: not done")]


@pytest.mark.parametrize(
    ("line", "severity"),
    [(ONE, "P2"), (LATE.replace("Late", "One").replace("late,", "one,"), "P1")],
)
def test_a_job_that_breaks_off_is_told_at_once(machine: Machine, line: str, severity: str) -> None:
    machine.jobs(line)
    machine.codes["one"] = [BROKE, STOPPED, -9, 2, WAIT, 0]
    machine.day()
    assert machine.sent == [
        ("Tue 09:00", severity, "One: broke off"),
        ("Tue 09:25", "P3", "One: all right now"),
    ]
    assert machine.said[0].splitlines()[0] == f"One: code {BROKE}"


def test_a_job_that_goes_on_breaking_off_is_told_again(machine: Machine) -> None:
    machine.jobs(ONE)
    machine.codes["one"] = [BROKE]
    machine.day()
    assert [(when, title) for when, _, title in machine.sent] == [
        ("Tue 09:00", "One: broke off"),
        ("Tue 09:30", "One: broke off"),
        ("Tue 10:00", "One: broke off"),
    ]


def test_a_watch(machine: Machine) -> None:
    machine.jobs(WATCH)
    machine.codes["watch"] = [0] * 10 + [BROKE, 1, 0]
    machine.day(end="16:00")
    assert (machine.ran[0][0], machine.ran[-1][0], len(machine.ran)) == (
        "Tue 09:16",
        "Tue 15:29",
        374,
    )
    assert machine.sent == [("Tue 09:26", "P1", "Watch: broke off")]


def test_a_watch_that_takes_too_long_skips_minutes(machine: Machine) -> None:
    machine.jobs(WATCH)
    machine.takes["watch"] = 2.5
    machine.day(start="15:20", end="16:00")
    assert [when[4:] for when, _ in machine.ran] == ["15:20", "15:23", "15:26", "15:29"]
    assert machine.sent == []


def test_a_job_waits_for_the_targets(machine: Machine) -> None:
    machine.jobs(
        '{name: Two, run: two, needs: targets, at: "19:00", late: "22:30", until: "23:00"}'
    )

    def decide(now: dt.datetime, session: dt.date) -> None:
        with psycopg.connect(at(machine.dsn, now)) as conn:
            run = plans.Run(uuid4(), now, "E2", "1", "a" * 40, "release-1")
            plans.write(conn, run, "P", session, "no weights yet", paper=True)

    decide(ist(TUE, "08:45"), TUE)
    machine.events = [(ist(TUE, "20:07"), lambda: decide(machine.time, WED))]
    machine.day(start="18:30", end="23:30")
    assert machine.ran == [("Tue 20:07", "two")]


def test_a_job_waits_for_the_data(machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.jobs('{name: Two, run: two, needs: data, at: "19:00", late: "22:30", until: "23:00"}')
    days = {"18:00": MON, "20:07": TUE}
    asked = []

    def last(_: object) -> dt.date:
        asked.append(machine.clock)
        return max(day for time, day in days.items() if machine.clock[4:] >= time)

    monkeypatch.setattr(job.evening, "last_session", last)
    machine.day(start="18:30", end="23:30")
    assert machine.ran == [("Tue 20:07", "two")]
    assert (asked[0], asked[-1]) == ("Tue 19:00", "Tue 20:07")


# ----------------------------------------------------------------------------- the books


def test_every_book_with_something_in_it_is_looked_after(machine: Machine) -> None:
    line = '{name: Two, run: "two {book}", at: "09:00", until: "10:00"}'
    machine.jobs(ONE, line)
    machine.day()
    assert machine.ran == [("Tue 09:00", "one")]  # nobody has a book yet

    def begin(day: int, book: str, *sides: Side) -> None:
        then = dt.date(2026, 5, day)
        with psycopg.connect(at(machine.dsn, clock(10, day=then))) as conn:
            pay_in(conn, book, D(10**6), "start", income=False)
            for side in sides:
                adopt(conn, book, [Trade("INFY", side, 10, D(1500), clock(9, day=then))], "start")

    def books() -> list[str]:
        with psycopg.connect(machine.dsn) as conn:
            return schedule.books(conn)

    begin(4, "OLD", Side.BUY, Side.SELL)
    assert books() == ["OLD"]
    begin(5, "HELD", Side.BUY)
    begin(6, "ZERO")
    begin(7, "GIVEN")
    begin(8, "LAST")
    with psycopg.connect(at(machine.dsn, EVENING)) as conn:
        give_out(conn, book="GIVEN")
    # with open tickets, with positions, and the last one that was begun
    assert books() == ["GIVEN", "HELD", "LAST"]
    with psycopg.connect(at(machine.dsn, clock(10))) as conn:
        for ticket in (FIRST, SECOND):
            override(conn, ticket.replace("E1", "GIVEN"), "no buyers")
    assert books() == ["HELD", "LAST"]
    machine.ran.clear()
    machine.day(dt.date(2026, 6, 10))
    assert machine.ran == [
        ("Wed 09:00", "one"), ("Wed 09:00", "two HELD"), ("Wed 09:00", "two LAST")
    ]  # fmt: skip
    assert machine.row("Two, HELD", dt.date(2026, 6, 10)).tries == 1


# ------------------------------------------------------------- when it did not run all day


def test_it_goes_on_where_it_was(machine: Machine) -> None:
    machine.jobs(ONE, LATE)
    machine.codes["late"] = [WAIT, WAIT, 0]
    machine.day(end="09:08")
    machine.day(start="09:09")
    assert machine.ran == [
        ("Tue 09:00", "one"),
        *((f"Tue 09:{m}", "late") for m in ("00", "05", "10")),
    ]
    assert machine.sent == []


def test_a_job_that_was_at_work_when_it_ended_is_started_again(machine: Machine) -> None:
    machine.jobs(LATE)

    def crash(*_: object) -> tuple[int, str]:
        machine.ran.append((machine.clock, "late"))
        raise Over

    whole = machine.run
    machine.run = crash  # type: ignore[method-assign]
    machine.day()
    assert machine.row("Late") == Run(1, ist(TUE, "09:00"), None, None, "", None)
    machine.run = whole  # type: ignore[method-assign]
    machine.day(start="09:02")
    assert machine.ran == [("Tue 09:00", "late"), ("Tue 09:05", "late")]
    assert (machine.row("Late").tries, machine.sent) == (2, [])


def test_a_restart_does_not_repeat_a_message(machine: Machine) -> None:
    machine.jobs(LATE)
    machine.codes["late"] = [WAIT]
    whole = machine.run

    def crash(*given: Any) -> tuple[int, str]:
        if machine.clock == "Tue 09:25":
            raise Over
        return whole(*given)

    machine.run = crash  # type: ignore[method-assign]
    machine.day()
    machine.run = whole  # type: ignore[method-assign]
    machine.day(start="09:26", end="09:49")
    assert machine.sent == [("Tue 09:20", "P1", "Late: not done")]


def test_the_very_first_start(machine: Machine) -> None:
    """Nobody is told of what was before; what is still in its time starts."""
    machine.jobs(
        ONE, LATE, WATCH, '{name: Two, run: two, at: "12:00", late: "13:00", until: "14:00"}'
    )
    machine.takes["two"] = 1
    machine.go(ist(TUE, "13:30"), ist(TUE, "13:33"))
    assert machine.ran == [("Tue 13:30", "watch"), ("Tue 13:30", "two"), ("Tue 13:32", "watch")]
    assert machine.sent == []


def test_a_closed_day(machine: Machine) -> None:
    machine.jobs(ONE, LATE)
    machine.go(ist(SUN, "08:58"), ist(SUN, "09:30"))
    assert machine.ran == []
    machine.go(ist(SUN, "23:30"), ist(MON, "09:01"))
    assert machine.ran == [("Mon 09:00", "one"), ("Mon 09:00", "late")]
    assert machine.sent == []


@pytest.mark.parametrize(
    ("last", "now", "sent"),
    [
        # nothing was to be done, or it was short, or there is still time to do it
        ("Fri 12:00", "Mon 08:59", []),
        ("Tue 00:00", "Tue 08:30", []),
        ("Tue 08:50", "Tue 09:04", []),
        ("Tue 09:30", "Tue 15:00", []),
        ("Tue 10:06", "Tue 15:00", []),
        ("Tue 08:50", "Tue 09:19", []),
        ("Tue 08:50", "Tue 09:20", ["P2 The schedule stood still from Tue 09 Jun 08:50 to 09:20"]),
        ("Tue 08:50", "Tue 09:30", ["P2 The schedule stood still from Tue 09 Jun 08:50 to 09:30"]),
        ("Tue 08:50", "Tue 11:00", ["P1 The schedule stood still from Tue 09 Jun 08:50 to 11:00"]),
        ("Fri 12:00", "Mon 09:30",
         ["P2 The schedule stood still from Fri 05 Jun 12:00 to Mon 08 Jun 09:30"]),
        ("Fri 08:00", "Mon 08:00",
         ["P2 The schedule stood still from Fri 05 Jun 08:00 to Mon 08 Jun 08:00"]),
    ],
)  # fmt: skip
def test_a_machine_that_was_asleep(machine: Machine, last: str, now: str, sent: list[str]) -> None:
    days = {"Fri": FRI, "Mon": MON, "Tue": TUE}
    since, until = (ist(days[text[:3]], text[4:]) for text in (last, now))
    machine.jobs(ONE, LATE)
    with psycopg.connect(machine.dsn) as conn:
        schedule.alive(conn, since)
        if now == "Tue 15:00":  # what was to be done was done
            for step in schedule.steps(conn, machine.home, TUE):
                done = Run(1, ist(TUE, "09:00"), ist(TUE, "09:01"), 0)
                schedule.save(conn, job.replace(step, run=done))
    machine.go(until, until + dt.timedelta(minutes=2))
    assert [f"{severity} {title}" for _, severity, title in machine.sent] == sent
    if now == "Tue 11:00":
        assert machine.said[0].splitlines() == [
            "One: it never started", "By hand: python -m bt.jobs.one",
            "Late: it never started", "Look at it.", "By hand: python -m bt.jobs.late",
        ]  # fmt: skip
    elif sent:
        assert machine.said == [""]


def test_a_watch_that_stood_still_cannot_be_made_up_for(machine: Machine) -> None:
    machine.jobs(WATCH)
    machine.day(start="09:16", end="10:00")
    machine.go(ist(TUE, "10:15"), ist(TUE, "10:17"))
    title = "The schedule stood still from Tue 09 Jun 09:59 to 10:15"
    assert machine.sent == [("Tue 10:15", "P2", title)]


def test_what_only_a_book_at_the_broker_needs_is_not_missed_without_one(
    machine: Machine,
) -> None:
    spare = '{name: Spare, run: spare, at: "09:00", late: "09:20", until: "10:00", spare: true}'
    machine.jobs(spare)
    with psycopg.connect(machine.dsn) as conn:
        schedule.alive(conn, ist(MON, "19:30"))
    machine.go(ist(TUE, "17:45"), ist(TUE, "17:47"))
    assert (machine.ran, machine.sent) == ([], [])
    machine.codes["spare"] = [BROKE]  # one that starts is told like any other
    machine.go(ist(WED, "09:00"), ist(WED, "09:01"))
    assert machine.sent == [("Wed 09:00", "P1", "Spare: broke off")]
    with psycopg.connect(at(machine.dsn, ist(WED, "12:00"))) as conn:
        pay_in(conn, "E1", D(100_000), "start", income=False)
    machine.go(ist(THU, "17:45"), ist(THU, "17:47"))
    title = "The schedule stood still from Wed 10 Jun 09:00 to Thu 11 Jun 17:45"
    assert machine.sent[1:] == [("Thu 17:45", "P1", title)]


def test_a_standstill_is_told_as_soon_as_a_message_goes_out(machine: Machine) -> None:
    machine.jobs(ONE)
    machine.outcome = Outcome.FAILED
    machine.events = [(ist(TUE, "11:05"), lambda: setattr(machine, "outcome", Outcome.SENT))]
    with psycopg.connect(machine.dsn) as conn:
        schedule.alive(conn, ist(TUE, "08:30"))
    machine.go(ist(TUE, "11:00"), ist(TUE, "11:10"))
    title = "The schedule stood still from Tue 09 Jun 08:30 to 11:00"
    assert machine.sent == [("Tue 11:05", "P2", title)]


def test_a_job_that_was_missed_does_not_matter_when_a_later_one_did_the_same(
    machine: Machine,
) -> None:
    early = '{name: Early, run: one, at: "08:00", until: "08:30"}'
    again = '{name: Again, run: one, at: "11:00", until: "12:00"}'
    other = '{name: Other, run: one --all, at: "11:00", until: "12:00"}'
    machine.jobs(early, ONE, again, other)
    machine.day(start="08:00", end="08:40")
    machine.go(ist(TUE, "11:30"), ist(TUE, "11:32"))
    assert machine.ran == [("Tue 08:00", "one"), ("Tue 11:30", "one"), ("Tue 11:30", "one --all")]
    assert machine.said == [""]  # it stood still, and all is done
    # one that was done before does not make up for it
    machine.jobs(early, '{name: Last, run: one, at: "14:00", until: "14:30"}')
    machine.go(ist(TUE, "15:00"), ist(TUE, "15:02"))
    assert machine.said[1:] == ["Last: it never started\nBy hand: python -m bt.jobs.one"]
    assert machine.sent[1][2] == "The schedule stood still from Tue 09 Jun 11:31 to 15:00"


def test_a_job_that_was_missed_matters_until_a_later_one_has_done_the_same(
    machine: Machine,
) -> None:
    machine.jobs(
        '{name: Early, run: one, at: "08:00", until: "08:30"}',
        '{name: Again, run: one, at: "09:00", until: "12:00"}',
    )
    machine.codes["one"] = [WAIT]
    machine.day(start="09:00", end="09:20")
    assert machine.sent == [("Tue 09:00", "P2", "Early: not done")]


# --------------------------------------------------------------------- when nothing works


def test_a_database_that_is_down(machine: Machine) -> None:
    machine.jobs(ONE)
    machine.go(ist(TUE, "08:00"), ist(TUE, "08:36"), NOBODY)
    title = "The schedule does not run since 08:00"
    assert machine.sent == [("Tue 08:03", "P1", title), ("Tue 08:33", "P1", title)]
    assert machine.said[0].startswith("OperationalError: ")
    assert machine.said[0].endswith("\nNo job starts until that is settled.")
    assert "127.0.0.1" in machine.said[0]


@pytest.mark.parametrize("down", [2, 10])
def test_a_database_that_starts_again(
    machine: Machine, down: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The connection breaks at 09:02; the job that has to wait goes on afterwards. It breaks
    again at 10:00, for a time so short that nobody has to know."""
    machine.jobs(LATE)
    machine.codes["late"] = [WAIT, 0]
    first, second = ist(TUE, "09:02"), ist(TUE, "10:00")
    connect = psycopg.connect

    def refuse(*words: Any, **more: Any) -> Any:
        since = machine.time - (first if machine.time < second else second)
        if dt.timedelta() <= since < dt.timedelta(minutes=down if machine.time < second else 2):
            raise psycopg.OperationalError("connection refused")
        return connect(*words, **more)

    def cut() -> None:
        with connect(machine.dsn, autocommit=True) as conn:
            conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid()"
            )

    machine.events = [(first, cut), (second, cut)]
    with connect(machine.dsn) as conn:
        schedule.alive(conn, ist(TUE, "08:58"))
    monkeypatch.setattr(psycopg, "connect", refuse)
    machine.go(ist(TUE, "08:58"), ist(TUE, "10:30"))
    assert machine.ran == [("Tue 09:00", "late"), (f"Tue 09:{max(down + 2, 5):02d}", "late")]
    title = "The schedule does not run since 09:02"
    assert machine.sent == ([("Tue 09:05", "P1", title)] if down > 3 else [])


def test_two_at_a_time(machine: Machine) -> None:
    machine.jobs(ONE)
    with psycopg.connect(machine.dsn) as other:
        assert alone(other, "bt.schedule")
        machine.events = [(ist(TUE, "09:10"), other.close)]
        machine.day(start="09:00", end="09:20")
    assert machine.ran == [("Tue 09:10", "one")]
    assert machine.sent == [("Tue 09:03", "P1", "The schedule does not run since 09:00")]
    assert "another schedule is at work with this database" in machine.said[0]


def test_settings_that_cannot_be_read(machine: Machine) -> None:
    machine.jobs(ONE, '{name: Two, run: two, at: "9", until: "10:00"}')
    machine.events = [(ist(TUE, "09:10"), lambda: machine.jobs(ONE))]
    machine.day(start="09:00", end="09:20")
    assert machine.ran == [("Tue 09:10", "one")]
    assert [title for *_, title in machine.sent] == ["The schedule does not run since 09:00"]
    assert machine.said[0].startswith("ConfigError: schedule.yaml: jobs.1.at: ")


@pytest.mark.parametrize("outcome", [Outcome.FAILED, OSError("no network")])
def test_a_message_that_does_not_go_out_is_sent_again(machine: Machine, outcome: Any) -> None:
    machine.jobs(LATE)
    machine.codes["late"] = [WAIT]
    machine.outcome = outcome
    machine.events = [(ist(TUE, "09:31"), lambda: setattr(machine, "outcome", Outcome.SENT))]
    machine.day(end="09:58")
    assert machine.sent == [("Tue 09:31", "P1", "Late: not done")]
    # the same for the message that nothing works
    machine.sent.clear()
    machine.outcome = outcome
    machine.events = [(ist(TUE, "12:31"), lambda: setattr(machine, "outcome", Outcome.SENT))]
    machine.go(ist(TUE, "12:00"), ist(TUE, "12:58"), NOBODY)
    assert machine.sent == [("Tue 12:31", "P1", "The schedule does not run since 12:00")]


def test_the_monitoring_sees_the_last_sign_of_life(own: str) -> None:
    settings = Settings(_env_file=None, env="test", postgres_dsn=own)
    client = TestClient(create_app(settings))

    def seen() -> float | None:
        client.get("/api/v1/health/deps")
        name = "bt_heartbeat_timestamp_seconds"
        return REGISTRY.get_sample_value(name, {"name": "schedule"})

    assert seen() == 0
    with psycopg.connect(own) as conn:
        schedule.alive(conn, ist(TUE, "09:00"))
    assert seen() == ist(TUE, "09:00").timestamp()


def test_a_service_outside_hears_every_minute_whether_all_is_well(machine: Machine) -> None:
    """Not while the database is down; and "not well" as long as a message waits that did not go
    out: until it does, or until it is not needed any more."""
    machine.jobs(ONE, LATE)
    machine.codes["late"] = [WAIT]

    def telegram(outcome: Outcome) -> None:
        machine.outcome = outcome

    machine.events = [
        (ist(TUE, "09:18"), lambda: telegram(Outcome.FAILED)),
        (ist(TUE, "09:24"), lambda: telegram(Outcome.SENT)),
        (ist(TUE, "09:52"), lambda: telegram(Outcome.FAILED)),  # it is told again at 09:54
        (ist(TUE, "09:57"), lambda: machine.codes.update(late=[0])),
    ]
    machine.day(start="09:10", end="10:03")
    minutes = [f"Tue {hour:02}:{minute:02}" for hour in (9, 10) for minute in range(60)]
    assert sorted({clock for clock, _ in machine.signs}) == minutes[10:63]
    bad = {clock for clock, well in machine.signs if not well}
    assert bad == {*minutes[21:25], *minutes[55:61]}
    assert machine.sent == [("Tue 09:24", "P1", "Late: not done")]

    machine.signs.clear()
    machine.go(ist(TUE, "12:00"), ist(TUE, "12:10"), NOBODY)
    assert machine.signs == []


# ------------------------------------------------------------------- a job as a process


def start(
    code: str, minutes: float = 1, alive: Callable[[], None] = lambda: None
) -> tuple[int, str]:
    limit = dt.timedelta(minutes=minutes)
    return child(["x", "y"], limit, alive, (sys.executable, "-c", code))


def gone(pid: int) -> bool:
    """Within a second: a process that was killed is there until somebody has looked."""
    for _ in range(100):
        try:
            if Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z":
                return True
        except (FileNotFoundError, ProcessLookupError):  # it can end while it is read
            return True
        time.sleep(0.01)
    return False


def test_what_a_job_says(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    code, said = start(
        """if True:
        import sys
        print('{"event": "log"}')
        print("one\\n\\ntwo\\nthree")
        print("four", *sys.argv[1:], file=sys.stderr)
        print('{"event": "more"}')
        sys.exit(3)"""
    )
    assert (code, said) == (WAIT, "two\nthree\nfour x y")
    assert '{"event": "log"}\none\n' in capfd.readouterr().out  # the whole of it is in the log
    code, said = start("import os; print('one', flush=True); os.kill(os.getpid(), 9)")
    assert (code, said) == (-9, "ended by signal 9")
    assert start("print('one' * 200)") == (0, ("one" * 200)[-500:])
    assert start("import sys; sys.stdout.buffer.write(b'half \\xff')") == (0, "half \ufffd")


def test_a_job_that_breaks_off_as_a_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BT_POSTGRES_DSN", "postgresql://nobody@127.0.0.1:1/none")
    broken = [child([name], dt.timedelta(minutes=1), lambda: None) for name in ("x", "preflight")]
    assert broken[0] == (BROKE, "ModuleNotFoundError: No module named 'bt.jobs.x'")
    code, said = broken[1]  # an error with more than one line
    assert (code, said.count("\n")) == (BROKE, 0)
    assert said.startswith("OperationalError: connection failed: ")
    assert "Is the server running" in said


def test_a_job_whose_message_does_not_go_out_has_failed(
    own: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """So the schedule tells it in its place and starts it again."""
    nowhere = "http://127.0.0.1:1"  # nothing goes to Telegram
    changes = {
        "BT_POSTGRES_DSN": own, "BT_TELEGRAM_DRY_RUN": "false", "BT_TELEGRAM_CHAT_ID": "1",
        "BT_TELEGRAM_BOT_TOKEN": "1:x", "https_proxy": nowhere, "HTTPS_PROXY": nowhere,
    }  # fmt: skip
    for name, value in changes.items():
        monkeypatch.setenv(name, value)
    code, said = child(["preflight"], dt.timedelta(minutes=1), lambda: None)
    assert code == BROKE
    assert re.fullmatch(r"this message did not go out: Before the day: \d+ to look at", said)


HANGS = """if True:
    import pathlib, subprocess, time
    pathlib.Path({!r}).write_text(str(subprocess.Popen(["sleep", "60"]).pid))
    time.sleep(60)"""


def test_a_job_that_takes_too_long_is_stopped(tmp_path: Path) -> None:
    file = tmp_path / "pid"
    assert start(HANGS.format(str(file)), 0.02) == (STOPPED, "stopped after 0.02 minutes")
    assert gone(int(file.read_text()))  # and what it has started, too


def test_a_sign_of_life_while_a_job_is_at_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job, "MINUTE", 0.1)
    signs: list[int] = []
    assert start("import time; time.sleep(0.5)", alive=lambda: signs.append(1)) == (0, "")
    assert len(signs) >= 3

    def broken() -> None:
        if file.exists() and file.read_text():
            raise psycopg.OperationalError("the database is gone")

    file = tmp_path / "pid"
    with pytest.raises(psycopg.OperationalError):
        start(HANGS.format(str(file)), alive=broken)
    assert gone(int(file.read_text()))


def test_the_program_itself(tmp_path: Path) -> None:
    """A real clock and real processes: it starts a job that asks the Kite CLI, which does not
    answer. Then somebody stops the program."""
    config, file = tmp_path / "config", tmp_path / "pid"
    shutil.copytree(CONFIG_DIR, config)
    today = to_ist(dt.datetime.now(dt.UTC)).date()
    if not TradingCalendar.from_seed(config / "calendars").is_session(today):
        with (config / "calendars" / "nse_special_sessions.csv").open("a") as days:
            days.write(f"{today},SPECIAL,A test,SECONDARY,none\n")
    (config / "schedule.yaml").write_text(
        'jobs:\n- {name: Compare, run: "reconcile {book}", at: "00:00", until: "23:59"}\n'
    )
    kite = tmp_path / "kite"
    kite.write_text(f"#!/bin/sh\necho $$ > {file}\nexec sleep 60\n")
    kite.chmod(0o755)
    with new_database() as dsn:
        with psycopg.connect(dsn) as conn:
            pay_in(conn, "E1", D(10**6), "start", income=False)
        env = {
            **os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "PYTHONPATH": str(REPO),
            "BT_POSTGRES_DSN": dsn, "BT_CONFIG_DIR": str(config), "BT_LAKE_ROOT": str(tmp_path),
            "BT_TELEGRAM_DRY_RUN": "true",
        }  # fmt: skip
        program = subprocess.Popen(
            [sys.executable, "-m", "bt.jobs.schedule"], env=env, cwd=tmp_path,
            stdout=subprocess.DEVNULL,
        )  # fmt: skip
        try:
            end = time.monotonic() + 30
            while not (file.exists() and file.read_text()) and time.monotonic() < end:
                time.sleep(0.05)
            with psycopg.connect(dsn) as conn:
                last = schedule.last_sign(conn)
                query = "SELECT job, tries, code FROM ops.job_run"
                assert conn.execute(query).fetchall() == [("Compare, E1", 1, None)]
            assert last is not None
            assert dt.datetime.now(dt.UTC) - last < dt.timedelta(seconds=30)
            program.send_signal(signal.SIGTERM)
            assert program.wait(10) == 0
            assert gone(int(file.read_text()))
        finally:
            program.kill()
            program.wait()
