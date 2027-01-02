"""The evening run: the files of the session into the data release (ticket P4-03).

    python -m bt.jobs.evening --from 2022-04-25     the history, from this day on
    python -m bt.jobs.evening                       every evening from 17:45
    python -m bt.jobs.evening --again               download the last session once more
    python -m bt.jobs.evening --again --accept Q16 --because "a stand-in for the demerger of X"

Takes every session after the last one of the release, in order. Exit code:

0   all of them are in
3   a file is not there yet and may still come (deadlines in ``config/dq.yaml``), or another
    run is at work: run it again in a few minutes
1   a session could not be taken; a P1 message says why and what to do, and there are no new
    signals until it is in (P2 for one that was in already)

Some files of a session come near midnight: the deliveries, the derivatives, the ratios of the
indices. A run in the next morning (``--again``) or, without one, the next evening gets them.

``--from`` fills the history, which takes hours. The same command goes on where it stopped.
Nothing starts it again, so it is patient: when an exchange does not answer, it waits ten
minutes and asks again, for up to two hours.

``--again`` also takes the last session of the release again, for a file that came late or
was corrected; there is a message only when that changes something. ``--accept`` lets the
first session of this run through although that check fails; the reason is kept with the
result of the check, and is good for the same result when that session is taken again.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import psycopg

from bt.common.disk import Room
from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging, get_logger
from bt.common.metrics import git_sha
from bt.common.numbers import grouped
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock
from bt.data import evening
from bt.data.connectors.config import SourcesConfig
from bt.data.connectors.http import PoliteClient
from bt.data.evening import NEXT_SESSION, EveningError, Rules, Taken, few
from bt.data.quality.result import FOUND, CheckResult, DqBlocked
from bt.data.store import open_raw_store
from bt.data.store.raw import RawStore
from bt.data.store.release import Release, latest_release
from bt.jobs import WAIT
from bt.live.chain import Connection
from bt.live.messages import say_once
from bt.live.notifier import Alert, Severity, send_alert

SHOWN = 30  # lines of a message
EACH = 5  # sessions; of more only the last is told in full
PAUSE_S, PAUSES = 600, 12  # while the history is filled; so many in a row
ROWS = {
    "eq_eod": "rows of shares and bonds",
    "eq_size": "market values",
    "fo_eod": "futures and options",
    "index_eod": "index levels",
}

log = get_logger(__name__)


def sessions(
    rules: Rules, release: Release | None, now: dt.datetime, first: dt.date | None, again: bool
) -> tuple[dt.date, ...]:
    last = evening.last_session(release)
    if release is None or last is None:
        if first is None:
            raise ConfigError("there is no session yet: name the first one with --from")
        return evening.due(rules, first - dt.timedelta(days=1), now)
    if first is not None:
        begin = evening.first_session(release)
        if rules.calendar.sessions_in_range(first, begin) != (begin,):
            raise ConfigError(f"the history begins with {begin}: --from cannot change that")
    return evening.due(rules, last, now) or ((last,) if again else ())


def finding(found: CheckResult) -> str:
    """One failed check in words, with the names of the shares."""
    names = [str(row[k]) for row in found.sample for k in ("symbol", "index_code") if row.get(k)]
    who = f": {few(names, 5, found.n_fail)}" if names else ""
    count = f"{grouped(found.n_fail)} of {grouped(found.n_checked)}"
    return f"{found.check_id} {FOUND[found.check_id]}, {count} ({found.dataset}){who}"


def rows_of(found: CheckResult) -> list[str]:
    return ["  " + ", ".join(f"{k} {v}" for k, v in row.items()) for row in found.sample[:3]]


def what_to_do(session: dt.date, error: BTError, *, again: bool, first: dt.date | None) -> str:
    command = f"python -m bt.jobs.evening{f' --from {first}' if first else ''} --again"
    steps = [f"{command} downloads the files once more: they may be corrected by now."]
    if isinstance(error, DqBlocked):
        lines = [line for r in error.blocking for line in (finding(r), *rows_of(r))]
        accept = " ".join(f"--accept {r.check_id}" for r in error.blocking)
        steps = [
            "Compare the rows with the file and with Kite.",
            *steps,
            f'When the data is right as it is: the same with {accept} --because "REASON"',
        ]
    else:
        lines = [str(error)]
        steps = [
            f"Was {session} a trading day? If not, correct config/calendars.",
            *steps,
            "When a file has another layout: ADR 0066 and 0094 say what was expected.",
        ]
    lines.append(
        "What is there of this session stays as it is."
        if again
        else "There are no new signals and tickets until this session is in."
    )
    return "\n".join([*lines, *(f"{n}. {step}" for n, step in enumerate(steps, start=1))])


def counted(rows: Mapping[str, int]) -> str:
    return ", ".join(f"{grouped(count)} {ROWS[name]}" for name, count in sorted(rows.items()))


def told(taken: Sequence[Taken]) -> Alert | None:
    """The message about sessions that are in. ``None`` when all that was done is to look at
    the last one again, and nothing is new."""
    taken = [one for one in taken if not one.changed or one.missing or any(one.changed.values())]
    if not taken:
        return None
    last, many = taken[-1], len(taken) > EACH
    lines = [f"{counted(last.rows)}. Release {last.release.release_id}."]
    for one in [last] if many else reversed(taken):
        said = [f"Without {name}: {why}" for name, why in one.missing.items()]
        if changed := {name: count for name, count in one.changed.items() if count}:
            said.append(f"New or corrected: {counted(changed)}")
        said += one.news
        said += [finding(r) for r in one.report if r.failed and r.check_id != "Q20"]
        lines += said if one is last else [f"{one.session}: {line}" for line in said]
    if many:
        days = dict[str, list[dt.date]]()
        for one in taken[:-1]:
            failed = {r.check_id for r in one.report if r.failed} - {"Q20"}
            what = [f"Without {name}" for name in one.missing]
            for line in [*what, *(f"{check} {FOUND[check]}" for check in failed)]:
                days.setdefault(line, []).append(one.session)
        for line, when in sorted(days.items()):
            lines.append(f"{line}: {len(when)} of the sessions before, the last {when[-1]}")
    if len(lines) > SHOWN:
        lines = [*lines[:SHOWN], f"and {len(lines) - SHOWN} more lines"]
    gaps = any(name not in NEXT_SESSION for one in taken for name in one.missing)
    title = f"{last.session}: the data is in" + (", with gaps" if gaps else "")
    if len(taken) > 1:
        title += f" ({len(taken)} sessions from {taken[0].session})"
    severity = Severity.P2 if gaps else Severity.P3
    return Alert(f"evening:{last.session}", severity, title, "\n".join(lines), "evening")


def full(settings: Settings, session: dt.date, first: dt.date) -> Alert | None:
    """The message that a history stops before ``session``, when the disk has little room left. A
    history must not fill up a disk on which there is other work. An evening takes little, so it
    goes on, and Prometheus tells (docker/prometheus/rules.yml)."""
    for folder in (settings.lake_root, settings.raw_root):
        if (room := Room.of(folder)).low:
            steps = (
                f"{room} for {folder}.",
                "1. Make room, or move the data to another disk (docs/first-run.md).",
                f"2. python -m bt.jobs.evening --from {first} goes on where it stopped.",
            )
            title = f"The history stopped before {session}: the disk is filling up"
            return Alert(f"evening:{session}", Severity.P2, title, "\n".join(steps), "evening")
    return None


def complete(
    conn: Connection,
    client: PoliteClient,
    raw: RawStore,
    rules: Rules,
    session: dt.date,
    clock: Clock,
    root: Path,
) -> list[Taken]:
    """The session before the new one again, when files that came at night are not in: the
    computer was off in the morning. When that does not work, the new session goes on."""
    if not evening.unfinished(raw, rules, session):
        return []
    try:
        files = evening.fetch(client, raw, rules, session, latest=False, clock=clock)
        conn.commit()
        return [evening.take(conn, files, rules, root, now=clock.now(), code_sha=git_sha())]
    except Exception:
        conn.rollback()
        log.exception("session_not_completed", session=str(session))
        return []


def run(
    conn: Connection,
    client: PoliteClient,
    settings: Settings,
    clock: Clock,
    args: argparse.Namespace,
    out: Callable[[Alert], object],
    pause: Callable[[float], object],
) -> int:
    if not evening.alone(conn):
        sys.stdout.write("another run is at work\n")
        return WAIT
    rules = Rules.load(settings.config_dir)
    raw = open_raw_store(settings, conn)
    release = latest_release(settings.lake_root)
    last = evening.last_session(release)
    todo = sessions(rules, release, clock.now(), args.first, args.again)
    accepted: Mapping[str, str] = dict.fromkeys(args.accept, args.because)
    if not todo:
        sys.stdout.write(f"nothing to do: the release goes to {last}\n")
    taken: list[Taken] = []
    code = pauses = 0
    for session in todo:
        latest = session == todo[-1]
        if args.first and (message := full(settings, session, args.first)):
            out(message)
            code = 1
            break
        try:
            while True:
                files = evening.fetch(
                    client, raw, rules, session, latest=latest, refetch=args.again, clock=clock
                )
                conn.commit()
                pauses = pauses + 1 if files.unanswered else 0
                if args.first is None or pauses == 0 or pauses > PAUSES:
                    break
                sys.stdout.write(f"{session}: no answer for {', '.join(files.unanswered)}\n")
                pause(PAUSE_S)
            late = evening.waiting(files, rules, clock.now())
            if late:
                sys.stdout.write(f"{session}: not there yet: {', '.join(late)}\n")
                code = WAIT
                break
            if last and session > last and not taken:
                taken += complete(conn, client, raw, rules, last, clock, settings.lake_root)
            one = evening.take(
                conn,
                files,
                rules,
                settings.lake_root,
                now=clock.now(),
                code_sha=git_sha(),
                accepted=accepted if session == todo[0] else {},
            )
        except Exception as error:
            conn.rollback()
            log.exception("session_not_taken", session=str(session))
            what = f"{type(error).__name__}, see the log"
            known = error if isinstance(error, BTError) else EveningError(what)
            again = last is not None and session <= last
            title = f"{session}: the {'new files are' if again else 'data is'} not in"
            severity, body = Severity.P1, what_to_do(session, known, again=again, first=args.first)
            if again:
                severity = Severity.P2
            out(Alert(f"evening:{session}", severity, title, body, "evening"))
            code = 1
            break
        taken.append(one)
        sys.stdout.write(f"{session}: release {one.release.release_id}\n")
    message = told(taken) if taken else None
    say_once(conn, clock.now(), "evening", out, *([message] if message else []))
    return code


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Callable[[Alert, Settings], object] = send_alert,
    clock: Clock | None = None,
    connect: Callable[[SourcesConfig], PoliteClient] = PoliteClient,
    pause: Callable[[float], object] = time.sleep,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m bt.jobs.evening")
    parser.add_argument("--from", dest="first", type=dt.date.fromisoformat, help="first day")
    parser.add_argument("--again", action="store_true", help="download the last session again")
    parser.add_argument("--accept", action="append", default=[], metavar="ID", help="a check")
    parser.add_argument("--because", help="why the failed check does not matter")
    args = parser.parse_args(argv)
    if bool(args.accept) != bool(args.because and args.because.strip()):
        parser.error("--accept and --because go together")
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="evening")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    rules_sources = Rules.load(settings.config_dir).sources
    with (
        psycopg.connect(str(settings.postgres_dsn)) as conn,
        connect(rules_sources) as client,
    ):
        return run(
            conn,
            client,
            settings,
            clock or SystemClock(),
            args,
            lambda alert: send(alert, settings),
            pause,
        )


if __name__ == "__main__":
    sys.exit(main())
