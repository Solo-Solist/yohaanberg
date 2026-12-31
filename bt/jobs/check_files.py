"""Are the files of the exchanges as this program expects them? (ticket P4-16)

    python -m bt.jobs.check_files                      those of the last session
    python -m bt.jobs.check_files --from 2022-04-25    of 20 sessions, spread over the time since

Fetches what the evening run reads and reads it in the same way, before the history is filled: a
layout that nobody knew of costs two minutes here and hours there. The files stay in the RAW
store, where the evening run finds them. Exit status 1 if something is missing or cannot be read.
A file that is only missing in the first years is named, and is a problem only when there is no
session without it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Callable, Sequence
from typing import Any

import psycopg

from bt.common.errors import ConfigError
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, ist_date
from bt.data import evening
from bt.data.connectors.config import SourcesConfig
from bt.data.connectors.http import PoliteClient
from bt.data.evening import Files, Rules
from bt.data.parsers.cm_bhavcopy import parse_cm_bhavcopy
from bt.data.parsers.cm_delivery import parse_cm_delivery
from bt.data.parsers.corporate_actions import parse_nse_corporate_actions
from bt.data.parsers.fo_bhavcopy import parse_fo_bhavcopy
from bt.data.parsers.nse_daily import (
    parse_band_hits,
    parse_fo_ban,
    parse_index_closes,
    parse_index_members,
    parse_market_cap,
    parse_price_bands,
    parse_surveillance,
)
from bt.data.store import open_raw_store

BEFORE = dt.timedelta(days=14)  # there is a session in it


def read(files: Files, rules: Rules) -> tuple[dict[str, int], dict[str, str]]:
    """How many lines of each file and index can be read, and what is missing or wrong."""
    cash, futures = rules.formats(files.session)
    udiff = rules.sources.formats.fo_udiff
    parsers: dict[tuple[str, str], Callable[[bytes, dt.date], Any]] = {
        (cash.value, ""): lambda content, day: parse_cm_bhavcopy(content, day, cash),
        (evening.LEVELS, ""): parse_index_closes,
        (evening.DELIVERY, ""): parse_cm_delivery,
        (futures.value, ""): lambda content, day: parse_fo_bhavcopy(content, day, futures, udiff),
        (evening.BUNDLE, ""): parse_market_cap,
        (evening.BUNDLE, " band hits"): parse_band_hits,
        (evening.BANDS, ""): parse_price_bands,
        (evening.STAGES, ""): parse_surveillance,
        (evening.BAN, ""): parse_fo_ban,
        (evening.ACTIONS, ""): lambda content, _: parse_nse_corporate_actions(content),
        (evening.MEMBERS, ""): parse_index_members,
        (evening.SECTORS, ""): parse_index_members,
    }
    lines, wrong = dict[str, int](), dict[str, str]()
    for (source, part), parse in parsers.items():
        parsed = files.read(source, parse, part)
        if parsed is None:
            continue
        if isinstance(parsed, tuple):  # the ban list: all of it can be read, or nothing
            lines[source] = len(parsed)
            continue
        lost = parsed.quarantined
        lines[source + part] = parsed.source_rows - len(lost)
        if lost:
            count = f"{len(lost):,} of {parsed.source_rows:,} lines cannot be read"
            wrong[source + part] = f"{count}, the first: {lost[0].reason.value}, {lost[0].detail}"
    if levels := files.read(evening.LEVELS, parse_index_closes):
        there = evening.by_index(levels.rows, rules.indices)
        for code in rules.indices.names:
            if code in there:
                lines[code] = 1
            else:
                wrong[code] = f"not in {evening.LEVELS} by a name of config/indices.yaml"
    return lines, files.missing | wrong


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    clock: Clock | None = None,
    connect: Callable[[SourcesConfig], PoliteClient] = PoliteClient,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m bt.jobs.check_files")
    parser.add_argument("--from", dest="first", type=dt.date.fromisoformat, help="2022-04-25")
    parser.add_argument("--number", type=int, default=20, help="of sessions")
    args, clock = parser.parse_args(argv), clock or SystemClock()
    settings, say = settings or get_settings(), sys.stdout.write
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    rules, now = Rules.load(settings.config_dir), clock.now()
    last = (args.first - dt.timedelta(days=1)) if args.first else ist_date(now) - BEFORE
    sessions, number = evening.due(rules, last, now)[::-1], args.number if args.first else 1
    if not sessions:
        parser.error("no session has ended since then")
    step = (len(sessions) - 1) / max(number - 1, 1)
    some = sorted({sessions[round(n * step)] for n in range(number)})
    counts, absent = dict[str, dict[dt.date, int]](), dict[str, list[dt.date]]()
    problems = 0
    with psycopg.connect(str(settings.postgres_dsn)) as conn, connect(rules.sources) as client:
        raw = open_raw_store(settings, conn)
        for session in some:
            latest = session == some[-1]
            files = evening.fetch(client, raw, rules, session, latest=latest, clock=clock)
            conn.commit()
            lines, wrong = read(files, rules)
            say(f"{session}  {len(files.found)} files\n")
            for name, why in wrong.items():
                say(f"  {name}: {why}\n")
                if name in lines or name in counts or name in files.unanswered:
                    problems += 1
                else:
                    absent.setdefault(name, []).append(session)
            for name, count in lines.items():
                counts.setdefault(name, {})[session] = count
    say(f"\n{'Lines that were read':<24}{'days':>6}{'fewest':>10}{'most':>10}\n")
    for name, found in counts.items():
        fewest, most = min(found.values()), max(found.values())
        say(f"{name:<24}{len(found):>6}{fewest:>10,}{most:>10,}\n")
    say("\n")
    for name, days in absent.items():
        if name not in counts:
            problems += len(days)
            continue
        needed = name in (*rules.needed(days[-1]), *rules.indices.needed)
        problems += needed
        say(f"{name}: not until {days[-1]}, but on {min(counts[name])}. ")
        say("There is no session without it.\n" if needed else "The history goes without it.\n")
    good = f"All{' else' if absent else ''} is as it was expected."
    say(f"{problems:,} problems\n" if problems else f"{good}\n")
    return int(problems > 0)


if __name__ == "__main__":
    sys.exit(main())
