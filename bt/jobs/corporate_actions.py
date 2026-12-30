"""Corporate actions that a person has to decide on (ticket P4-03).

    python -m bt.jobs.corporate_actions
    python -m bt.jobs.corporate_actions factor 17 0.8231 "demerger, NSE's own previous close"
    python -m bt.jobs.corporate_actions ignore 17 "a buyback, the price does not change"

The feed names demergers, mergers and capital reductions without terms, and a few actions in
words nobody has seen before. Until somebody decides, their prices are not adjusted and the
share gets no new tickets.

The first form lists them. ``factor`` is what every price before the ex-date is multiplied
by: 0.5 for a bonus of 1:1. When NSE adjusted the previous close itself, the list shows that
factor. ``ignore`` says that the action does not move the price. No feed changes a decision
later. Each one makes a new release, for the signals to be worked out again.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import sys
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

import psycopg
import pyarrow as pa
import pyarrow.compute as pc

from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging
from bt.common.metrics import git_sha
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock
from bt.data import evening
from bt.data.adjust.config import load_adjustment
from bt.data.adjust.prices import PriceBook
from bt.data.corpactions.factors import MAX_FACTOR, ONE, observed_ratio
from bt.data.corpactions.store import CorporateActionStore, Override, StoredCa
from bt.data.corpactions.subject import CaType
from bt.data.master.identifiers import Attr, IdentifierIndex
from bt.data.master.security_master import SecurityMaster
from bt.data.store.publish import EQ_EOD
from bt.data.store.release import LakeReader, latest_release
from bt.live.chain import Connection

# More or fewer shares for the same company: their number moves against the price.
MORE_SHARES = frozenset(
    {CaType.SPLIT, CaType.CONSOLIDATION, CaType.BONUS, CaType.CAPITAL_REDUCTION}
)


def undecided(conn: Connection) -> list[StoredCa]:
    """Newest ex-date first."""
    found = [
        ca
        for ca in CorporateActionStore(conn).current()
        if ca.record.factor_status == "pending_review"
    ]
    return sorted(found, key=lambda ca: ca.record.ex_date, reverse=True)


def closes_around(settings: Settings, actions: Sequence[StoredCa]) -> PriceBook:
    """The prices next to the ex-dates, from the last release."""
    release = latest_release(settings.lake_root)
    if release is None or not actions:
        return PriceBook({})
    days = [ca.record.ex_date for ca in actions]
    rows = LakeReader(settings.lake_root).load(
        EQ_EOD.name,
        release.release_id,
        start=min(days) - evening.LOOK_BACK,
        end=max(days),
        columns=("exchange", "security_id", "series", "trade_date", "close", "prev_close"),
    )
    ids = pa.array({ca.record.security_id for ca in actions}, pa.int64())
    mine = rows.filter(pc.is_in(rows["security_id"], ids))
    return PriceBook.from_table(mine, series=load_adjustment(settings.config_dir).price_series)


def listed(conn: Connection, settings: Settings) -> list[str]:
    actions = undecided(conn)
    book = closes_around(settings, actions)
    names = IdentifierIndex(SecurityMaster(conn).rows_as_of([Attr.NSE_SYMBOL]))
    lines = []
    for ca in actions:
        record = ca.record
        name = names.value_of(record.security_id, Attr.NSE_SYMBOL, record.ex_date) or "?"
        lines.append(f"{ca.ca_id}  {name}  {record.ca_type.value}  ex {record.ex_date}")
        lines.append(f"    {record.raw_subject}" + (f" ({record.note})" if record.note else ""))
        around = book.around(record.security_id, record.ex_date, ("NSE",))
        if around is not None and around.ex is not None:
            cum, ex = around.cum, around.ex
            ratio = observed_ratio(ex.prev_close, cum.close)
            lines.append(
                f"    close {cum.close:f} on {cum.trade_date}, NSE's previous close on the ex-date "
                f"{ex.prev_close:f}: factor {ratio:.6f}"
            )
    return lines


def decide(
    conn: Connection,
    settings: Settings,
    number: int,
    factor: Decimal | None,
    reason: str,
    now: dt.datetime,
) -> str:
    """``factor`` for the action, or ``None``: it does not move the price."""
    store = CorporateActionStore(conn)
    record = store.get(number).record
    shares = None
    if factor is not None:
        shares = 1 / factor if record.ca_type in MORE_SHARES else ONE
    decision = Override(
        record.security_id,
        record.ca_type,
        record.ex_date,
        reason,
        getpass.getuser(),
        price_factor=factor,
        share_factor=shares,
        reject=factor is None,
    )
    store.add_override(decision)
    store.apply_override(decision, now=now)
    parent = latest_release(settings.lake_root)
    notes = f"corporate action {number}: {reason}"
    root = settings.lake_root
    with evening.new_release(conn, root, "adhoc", git_sha(), parent, notes) as builder:
        release = builder.commit(lambda _: conn.commit())
    return f"recorded, in release {release.release_id}"


def a_factor(text: str) -> Decimal:
    try:
        factor = Decimal(text)
        if 0 < factor <= MAX_FACTOR:
            return factor
    except InvalidOperation:  # a word, or "nan"
        pass
    raise argparse.ArgumentTypeError(f"{text} is not a factor above 0 and up to {MAX_FACTOR}")


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    clock: Clock | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m bt.jobs.corporate_actions")
    commands = parser.add_subparsers(dest="command")
    for name, words in (
        ("factor", "prices before the ex-date times FACTOR"),
        ("ignore", "the action does not move the price"),
    ):
        command = commands.add_parser(name, help=words)
        command.add_argument("number", type=int, help="from the list")
        if name == "factor":
            command.add_argument("factor", type=a_factor)
        command.add_argument("reason")
    args = parser.parse_args(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="corporate_actions")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    with psycopg.connect(str(settings.postgres_dsn)) as conn:
        if args.command is None:
            lines = listed(conn, settings) or ["nothing to decide"]
            sys.stdout.write("\n".join(lines) + "\n")
            return 0
        if not evening.alone(conn):
            sys.stderr.write("not recorded: the evening run is at work, try again in a minute\n")
            return 1
        try:
            factor = args.factor if args.command == "factor" else None
            now = (clock or SystemClock()).now()
            text = decide(conn, settings, args.number, factor, args.reason, now)
        except BTError as error:
            sys.stderr.write(f"not recorded: {error}\n")
            return 1
    sys.stdout.write(f"{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
