"""The course of a trading day: which job starts when, and what became of it (spec 11 s4.1;
ticket P4-13).

The jobs are in ``config/schedule.yaml``. ``bt.jobs.schedule`` starts them and writes down what
happened (``ops.job_run``), and the page HLTH shows it.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from typing import Literal, Self

from pydantic import PositiveInt, model_validator

from bt.common.calendars import TradingCalendar
from bt.common.config import ConfigModel, load_yaml_model
from bt.common.timeutil import ist_datetime
from bt.jobs import WAIT
from bt.live.chain import Connection

BOOK = "{book}"
DONE, TOLD = 0, 1  # exit codes; TOLD: the job has said itself what is wrong
ALIVE = dt.timedelta(minutes=5)  # the last sign of life of a schedule that runs


class Job(ConfigModel):
    """The fields are explained at the top of the file."""

    name: str
    run: str
    at: dt.time
    until: dt.time
    every: PositiveInt = 5
    late: dt.time | None = None
    again: PositiveInt = 30
    limit: PositiveInt = 10
    needs: Literal["data", "targets"] | None = None
    repeats: bool = False
    spare: bool = False
    help: str = ""

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if not self.at <= (self.late or self.until) <= self.until:
            raise ValueError(f"{self.name}: at, late and until have to follow each other")
        if self.needs and not self.late:
            raise ValueError(f"{self.name}: a job that needs something also needs `late`")
        return self


class Schedule(ConfigModel):
    jobs: tuple[Job, ...]

    @model_validator(mode="after")
    def _names(self) -> Self:
        names = [job.name for job in self.jobs]
        if len({*names}) < len(names):
            raise ValueError("two jobs have the same name")
        return self


@dataclass(frozen=True)
class Run:
    """What became of a job on a day."""

    tries: int = 0
    started_at: dt.datetime | None = None
    ended_at: dt.datetime | None = None
    code: int | None = None  # none while it runs
    said: str = ""
    told_at: dt.datetime | None = None  # when somebody was told that it is not done


def minute(at: dt.datetime) -> dt.datetime:
    return at.replace(second=0, microsecond=0)


@dataclass(frozen=True)
class Step:
    """A job on a day, for one book when it is about a book."""

    job: Job
    day: dt.date
    book: str | None = None
    run: Run = Run()
    spare: bool = False

    @property
    def name(self) -> str:
        return f"{self.job.name}, {self.book}" if self.book else self.job.name

    @property
    def arguments(self) -> list[str]:
        return [word.replace(BOOK, self.book or "") for word in self.job.run.split()]

    @property
    def at(self) -> dt.datetime:
        return ist_datetime(self.day, self.job.at)

    @property
    def late(self) -> dt.datetime:
        """It should be done by then."""
        return ist_datetime(self.day, self.job.late or self.job.until)

    @property
    def until(self) -> dt.datetime:
        return ist_datetime(self.day, self.job.until)

    @property
    def broken(self) -> bool:
        return self.run.code not in (None, DONE, TOLD, WAIT)

    @property
    def missed(self) -> bool:
        """The computer was off, and nobody minds."""
        return self.spare and self.run.started_at is None

    @property
    def over(self) -> bool:
        """It is done, or the job has said itself why not. One that repeats was still at work
        at the end of its time."""
        last = self.run.started_at
        if last is None or self.run.code not in (DONE, TOLD):
            return False
        return not self.job.repeats or self.until - minute(last) < ALIVE

    def grave(self, now: dt.datetime) -> bool:
        """Somebody has to act at once when it is not done."""
        return self.job.late is not None or (self.job.repeats and minute(now) < self.until)

    def due(self, now: dt.datetime, there: Callable[[str], dt.date | None]) -> bool:
        """It has to start now. ``there`` gives the last day that has what the job needs."""
        if self.over and not self.job.repeats:
            return False
        if not self.at <= minute(now) <= self.until:
            return False
        if last := self.run.ended_at or self.run.started_at:
            return minute(now) - minute(last) >= dt.timedelta(minutes=self.job.every)
        if self.job.needs is None or now >= self.late:
            return True
        day = there(self.job.needs)
        return day is not None and day >= self.day

    def untold(self, now: dt.datetime) -> bool:
        """Somebody has to be told now that it broke off, or is not done in time."""
        if self.missed or (not self.broken and (self.over or minute(now) < self.late)):
            return False
        if (told := self.run.told_at) is None:
            return True
        again = minute(told) + dt.timedelta(minutes=self.job.again)
        return again <= minute(now) <= self.until

    def state(self, now: dt.datetime) -> Literal["done", "now", "later", "wrong", "missed"]:
        if self.broken or self.run.code == TOLD or (minute(now) >= self.late and not self.over):
            return "missed" if self.missed else "wrong"
        if self.over and not (self.job.repeats and minute(now) < self.until):
            return "done"
        return "later" if self.run.started_at is None else "now"


def books(conn: Connection) -> list[str]:
    """Those at the broker that have something to look after, and the one begun last."""
    query = """
        SELECT book FROM live.positions
        UNION SELECT book FROM live.ticket_results WHERE status = 'open'
        UNION (
          SELECT book FROM (
            SELECT book, created_at FROM live.money
            UNION ALL SELECT book, created_at FROM live.fills
            UNION ALL SELECT book, created_at FROM live.ticket_sheets
          ) AS log GROUP BY book ORDER BY min(created_at) DESC LIMIT 1
        ) ORDER BY book
    """
    return [book for (book,) in conn.execute(query)]


def steps(conn: Connection, config_dir: Path, day: dt.date) -> list[Step]:
    """In the order of the schedule. None on a day without trading."""
    if not TradingCalendar.from_seed(config_dir / "calendars").is_session(day):
        return []
    query = """
        SELECT job, tries, started_at, ended_at, code, said, told_at FROM ops.job_run
         WHERE day = %s
    """
    runs = {name: Run(*run) for name, *run in conn.execute(query, [day])}
    at_the_broker, found = books(conn), []
    for job in load_yaml_model(config_dir / "schedule.yaml", Schedule).jobs:
        for book in at_the_broker if BOOK in job.run else [None]:
            step = Step(job, day, book, spare=job.spare and not at_the_broker)
            found.append(replace(step, run=runs.get(step.name, step.run)))
    return found


def save(conn: Connection, step: Step) -> None:
    query = """
        INSERT INTO ops.job_run (day, job, tries, started_at, ended_at, code, said, told_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (day, job) DO UPDATE
          SET (tries, started_at, ended_at, code, said, told_at) =
              (excluded.tries, excluded.started_at, excluded.ended_at, excluded.code,
               excluded.said, excluded.told_at)
    """
    conn.execute(query, [step.day, step.name, *astuple(step.run)])


LAST_SIGN = "SELECT at FROM ops.heartbeat WHERE name = 'schedule'"


def last_sign(conn: Connection) -> dt.datetime | None:
    """When the program that starts the jobs was last alive."""
    row = conn.execute(LAST_SIGN).fetchone()
    return row[0] if row else None


def alive(conn: Connection, now: dt.datetime) -> None:
    query = """
        INSERT INTO ops.heartbeat (name, at) VALUES ('schedule', %s)
        ON CONFLICT (name) DO UPDATE SET at = excluded.at
    """
    conn.execute(query, [now])
