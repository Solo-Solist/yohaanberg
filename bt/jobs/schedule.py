"""Starts the jobs of every trading day (spec 11 s4.1; ticket P4-13).

    python -m bt.jobs.schedule

Runs all the time, once for a database: on the machine with the Kite CLI as soon as there is a
book at the broker. ``config/schedule.yaml`` says which job starts when. Each minute it starts
what is due, one job after another. A job that has to wait or broke off is tried again, and one
that is not done in time is told. What became of the jobs is in ``ops.job_run``, so after a
restart it goes on where it was; the page HLTH shows it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import psycopg

from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging, get_logger
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, ist_date, to_ist
from bt.data import evening
from bt.data.store.release import latest_release
from bt.jobs import WAIT
from bt.live import schedule
from bt.live.chain import Connection
from bt.live.notifier import Alert, Outcome, Severity, send_alert, sign_of_life
from bt.live.schedule import DONE, TOLD, Run, Step, minute

STOPPED = 124  # exit code of a job that took too long
STILL = dt.timedelta(minutes=15)  # without a sign of life
PATIENCE = dt.timedelta(minutes=3)  # for a database that starts again
AGAIN = dt.timedelta(minutes=30)  # while it does not run, the message is repeated
MINUTE = 60.0

# The arguments of a job, its time limit and what to call once a minute; gives the exit code
# and what the job said last.
Start = Callable[[Sequence[str], dt.timedelta, Callable[[], None]], tuple[int, str]]

log = get_logger(__name__)


class ScheduleError(BTError):
    """No job can start."""


# ------------------------------------------------------------------------------- one job


def last_words(output: str, code: int) -> str:
    """The end of what a job said, without its log."""
    lines = [line for line in output.splitlines() if line.strip() and not line.startswith('{"')]
    if code < 0:
        lines.append(f"ended by signal {-code}")
    told = code in (DONE, TOLD, WAIT)  # of a traceback only the last line says something
    return "\n".join(lines[-3:] if told else lines[-1:])[-500:]


def child(
    arguments: Sequence[str],
    limit: dt.timedelta,
    alive: Callable[[], None],
    command: Sequence[str] = (sys.executable, "-m", "bt.jobs"),
) -> tuple[int, str]:
    """The job in a process of its own."""
    end = time.monotonic() + limit.total_seconds()
    with subprocess.Popen(  # noqa: S603
        [*command, *arguments],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        start_new_session=True,  # what it has started ends with it
    ) as process:
        try:
            while True:
                try:
                    left = max(end - time.monotonic(), 0.0)
                    output, _ = process.communicate(timeout=min(left, MINUTE))
                    sys.stdout.write(output)
                    return process.returncode, last_words(output, process.returncode)
                except subprocess.TimeoutExpired:
                    alive()
                    if time.monotonic() >= end:
                        return STOPPED, f"stopped after {limit.total_seconds() / MINUTE:g} minutes"
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)


# ------------------------------------------------------------------------------- the day


def what(step: Step, now: dt.datetime) -> list[str]:
    """Why somebody has to know about it, and what to do."""
    run, job, more = step.run, step.job, minute(now) < step.until
    if run.started_at is None:
        said = "it never started"
    elif run.ended_at is None:
        said = "it did not end"
    elif job.repeats and not step.broken:
        said = f"the last time at {to_ist(run.started_at):%H:%M}"
    else:
        said = run.said or f"exit code {run.code}"
    lines = [f"{step.name}: {said}"]
    if job.repeats and not more:  # nobody can make up for it
        return lines
    again = f"It is tried again until {job.until:%H:%M}. " if more else ""
    by_hand = f"By hand: python -m bt.jobs.{shlex.join(step.arguments)}"
    return [*lines, *filter(None, [job.help]), again + by_hand]


@dataclass
class Program:
    """The program at work."""

    conn: Connection
    settings: Settings
    clock: Clock
    run: Start
    send: Callable[[Alert], bool]  # whether it went out
    outside: Callable[[bool], object]  # whether all is well
    gap: str = ""  # nobody knows of it yet
    heard: bool = True  # nothing waits for a message that did not go out

    def alive(self) -> None:
        schedule.alive(self.conn, self.clock.now())
        self.outside(self.heard)

    def say(self, severity: Severity, title: str, body: str) -> bool:
        self.heard = self.send(Alert("schedule", severity, title, body, "schedule"))
        return self.heard

    def look(self) -> None:
        """Start what is due, one after another, and tell what is not as it should be."""
        now, last = self.clock.now(), schedule.last_sign(self.conn)
        steps = schedule.steps(self.conn, self.settings.config_dir, ist_date(now))
        if last is None:  # it has never run before, so nobody misses the jobs of the morning
            steps = [self.told(step, now) if step.until < now else step for step in steps]
        else:
            self.gap = self.stood_still(last, now) or self.gap
        self.alive()
        for i, step in enumerate(steps):
            if step.due(self.clock.now(), self.there):
                steps[i] = self.start(step)
        self.tell(steps)

    def there(self, what: str) -> dt.date | None:
        """The last day whose prices are in, or after which there are targets."""
        if what == "data":
            return evening.last_session(latest_release(self.settings.lake_root))
        row = self.conn.execute("SELECT max(session) FROM live.plans").fetchone()
        return row[0] - dt.timedelta(days=1) if row and row[0] else None

    def stood_still(self, last: dt.datetime, now: dt.datetime) -> str:
        """In words, when something was not done in time because it did not run for a while."""
        if now - last < STILL:
            return ""
        first, today = ist_date(last), ist_date(now)
        missed = any(
            (step.at if step.job.repeats else step.late) <= now
            and step.until >= last
            and not (step.over or step.missed)
            for days in range((today - first).days + 1)
            for step in schedule.steps(
                self.conn, self.settings.config_dir, first + dt.timedelta(days=days)
            )
        )
        until = f"{to_ist(now):%H:%M}" if first == today else f"{to_ist(now):%a %d %b %H:%M}"
        since = f"{to_ist(last):%a %d %b %H:%M}"
        return f"The schedule stood still from {since} to {until}" if missed else ""

    def start(self, step: Step) -> Step:
        told = step.run.told_at
        step = replace(step, run=Run(step.run.tries + 1, self.clock.now(), told_at=told))
        schedule.save(self.conn, step)
        limit = dt.timedelta(minutes=step.job.limit)
        code, said = self.run(step.arguments, limit, self.alive)
        log.info("job_ended", job=step.name, code=code, tries=step.run.tries)
        if told and code == DONE:
            self.say(Severity.P3, f"{step.name}: all right now", said)
        if code in (DONE, TOLD):
            told = None
        ended = self.clock.now()
        run = replace(step.run, ended_at=ended, code=code, said=said, told_at=told)
        step = replace(step, run=run)
        schedule.save(self.conn, step)
        return step

    def tell(self, steps: Sequence[Step]) -> None:
        """One message for all that is wrong. A job that was missed does not matter when a later
        one has done the same."""
        now, wrong, done = self.clock.now(), list[Step](), list[Sequence[str]]()
        for step in reversed(steps):
            if step.untold(now) and step.arguments not in done:
                wrong.insert(0, step)
            if step.run.code == DONE:
                done.append(step.arguments)
        if not wrong and not self.gap:
            self.heard = True
            return
        title = self.gap or f"{len(wrong)} jobs are not done"
        if not self.gap and len(wrong) == 1:
            title = f"{wrong[0].name}: {'broke off' if wrong[0].broken else 'not done'}"
        severity = Severity.P1 if any(step.grave(now) for step in wrong) else Severity.P2
        body = "\n".join(line for step in wrong for line in what(step, now))
        if self.say(severity, title, body):
            self.gap = ""
            for step in wrong:
                self.told(step, now)

    def told(self, step: Step, now: dt.datetime) -> Step:
        step = replace(step, run=replace(step.run, told_at=now))
        schedule.save(self.conn, step)
        return step


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Callable[[Alert, Settings], object] = send_alert,
    clock: Clock | None = None,
    run: Start = child,
    sleep: Callable[[float], object] = time.sleep,
    outside: Callable[..., object] = sign_of_life,
) -> int:
    argparse.ArgumentParser(prog="python -m bt.jobs.schedule").parse_args(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="schedule")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    clock = clock or SystemClock()

    def out(alert: Alert) -> bool:
        try:
            return send(alert, settings) is not Outcome.FAILED
        except Exception:
            log.exception("nobody_was_told", title=alert.title)
            return False

    def knock(well: bool) -> None:
        outside(settings, well=well)

    def wait() -> None:
        now = clock.now()
        sleep(MINUTE - now.second - now.microsecond / 1e6)

    down = told = None  # since when it does not work, and when that was told
    while True:
        try:
            with psycopg.connect(str(settings.postgres_dsn), autocommit=True) as conn:
                if not evening.alone(conn, "bt.schedule"):
                    raise ScheduleError("another schedule is at work with this database")
                program = Program(conn, settings, clock, run, out, knock)
                while True:
                    program.look()
                    down = told = None
                    wait()
        except Exception as error:
            log.exception("schedule_down")
            now = minute(clock.now())
            down = down or now
            if now - down >= PATIENCE and (told is None or now - told >= AGAIN):
                text = f"{type(error).__name__}: {error}\nNo job starts until that is settled."
                title = f"The schedule does not run since {to_ist(down):%H:%M}"
                if out(Alert("schedule:down", Severity.P1, title, text, "schedule")):
                    told = now
        wait()


if __name__ == "__main__":
    for ending in (signal.SIGTERM, signal.SIGINT):
        signal.signal(ending, lambda *_: sys.exit(0))
    sys.exit(main())
