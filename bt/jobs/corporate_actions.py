"""Corporate actions that a person has to decide on (ticket P4-03).

    python -m bt.jobs.corporate_actions
    python -m bt.jobs.corporate_actions factor 17 0.8231 "demerger, the company's own notice"
    python -m bt.jobs.corporate_actions factor 17 21 48 open "demergers, by the first price"
    python -m bt.jobs.corporate_actions ignore 18 19 "buybacks, the price does not change"
    python -m bt.jobs.corporate_actions add XYZ 2026-06-02 SPLIT 0.2 "the notice of the company"

NSE names demergers, mergers and capital reductions without terms, and a few actions in words
nobody has seen before. Until somebody decides, their prices are not adjusted and the share
gets no new tickets.

The first form lists them. ``factor`` is what every price before the ex-date is multiplied
by: 0.5 for a bonus of 1:1. The list shows the one that the first price of the ex-date gives,
and ``open`` takes it: right for a demerger, whose first price comes from an auction of its own,
and close for the rest. ``ignore`` says that the action does not move the price. ``add`` is for
a change of the prices that no feed explains (check Q06 of the evening names it). No feed
changes a decision later. Each command makes a new release, for the signals to be worked out
again.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import sys
from collections.abc import Iterable, Sequence
from decimal import Decimal, InvalidOperation

import psycopg
import pyarrow.compute as pc

from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging
from bt.common.metrics import git_sha
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock
from bt.data import evening
from bt.data.adjust.config import load_adjustment
from bt.data.adjust.prices import BAR_COLUMNS, Bar, PriceBook
from bt.data.corpactions.factors import MAX_FACTOR, ONE, observed_ratio
from bt.data.corpactions.store import (
    CaRecord,
    CorporateActionError,
    CorporateActionStore,
    Override,
    StoredCa,
)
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
# What moves a price, apart from dividends.
PRICED = (*sorted(MORE_SHARES), CaType.RIGHTS, CaType.DEMERGER)

OPEN = "open"
Key = tuple[int, CaType, dt.date]


def undecided(conn: Connection) -> list[StoredCa]:
    """Newest ex-date first."""
    found = CorporateActionStore(conn).current(status="pending_review")
    return sorted(found, key=lambda ca: ca.record.ex_date, reverse=True)


def prices_around(settings: Settings, actions: Sequence[StoredCa]) -> PriceBook:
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
        columns=BAR_COLUMNS,
        where=pc.field("security_id").isin([ca.record.security_id for ca in actions]),
    )
    return PriceBook.from_table(rows, series=load_adjustment(settings.config_dir).price_series)


def around(book: PriceBook, record: CaRecord) -> tuple[Bar, Bar] | None:
    """The last day before the ex-date, and the ex-date."""
    found = book.around(record.security_id, record.ex_date, ("NSE",))
    return (found.cum, found.ex) if found is not None and found.ex is not None else None


def listed(conn: Connection, settings: Settings) -> list[str]:
    actions = undecided(conn)
    book = prices_around(settings, actions)
    names = IdentifierIndex(SecurityMaster(conn).rows_as_of([Attr.NSE_SYMBOL]))
    lines = []
    for ca in actions:
        record = ca.record
        name = names.value_of(record.security_id, Attr.NSE_SYMBOL, record.ex_date) or "?"
        lines.append(f"{ca.ca_id}  {name}  {record.ca_type.value}  ex {record.ex_date}")
        lines.append(f"    {record.raw_subject}" + (f" ({record.note})" if record.note else ""))
        if bars := around(book, record):
            cum, ex = bars
            lines.append(
                f"    close {cum.close:f} on {cum.trade_date}, first price of the ex-date "
                f"{ex.open:f}: factor {observed_ratio(ex.open, cum.close):.6f}"
            )
    return lines


def new_action(conn: Connection, symbol: str, ex_date: dt.date, kind: CaType) -> Key:
    """The one a person enters. ``symbol``: as of the ex-date."""
    names = IdentifierIndex(SecurityMaster(conn).rows_as_of([Attr.NSE_SYMBOL]))
    security_id = names.lookup(Attr.NSE_SYMBOL, symbol, ex_date)
    if security_id is None:
        raise CorporateActionError(f"no share was called {symbol} on {ex_date}")
    for ca in CorporateActionStore(conn).current(security_id, ex_from=ex_date, ex_to=ex_date):
        if ca.record.ca_type is kind:
            raise CorporateActionError(f"it is there already: no. {ca.ca_id}")
    return security_id, kind, ex_date


def by_first_price(settings: Settings, actions: Sequence[StoredCa]) -> list[Decimal]:
    book, factors = prices_around(settings, actions), []
    for ca in actions:
        bars = around(book, ca.record)
        if bars is None:
            raise CorporateActionError(f"no. {ca.ca_id} has no price on its ex-date")
        factors.append(round(observed_ratio(bars[1].open, bars[0].close), 6))
    return factors


def decide(
    conn: Connection,
    settings: Settings,
    decisions: Iterable[tuple[Key, Decimal | None]],
    reason: str,
    now: dt.datetime,
) -> str:
    """A factor for each action, or ``None``: it does not move the price."""
    store, numbers = CorporateActionStore(conn), []
    for action, factor in decisions:
        shares = None
        if factor is not None:
            shares = 1 / factor if action[1] in MORE_SHARES else ONE
        decision = Override(
            *action,
            reason,
            getpass.getuser(),
            price_factor=factor,
            share_factor=shares,
            reject=factor is None,
        )
        store.add_override(decision)
        numbers.append(str(store.apply_override(decision, now=now).ca_id))
    parent = latest_release(settings.lake_root)
    notes = f"corporate action {', '.join(numbers)}: {reason}"
    root = settings.lake_root
    with evening.new_release(conn, root, "adhoc", git_sha(), parent, notes) as builder:
        release = builder.commit(lambda _: conn.commit())
    return f"recorded, in release {release.release_id}"


def a_factor(text: str) -> Decimal | None:
    """``None``: the one that the first price gives."""
    if text == OPEN:
        return None
    try:
        factor = Decimal(text)
        if 0 < factor <= MAX_FACTOR:
            return factor
    except InvalidOperation:  # a word, or "nan"
        pass
    raise argparse.ArgumentTypeError(
        f"{text} is not {OPEN}, or a factor above 0 and up to {MAX_FACTOR}"
    )


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    clock: Clock | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m bt.jobs.corporate_actions")
    parser.set_defaults(factor=None)
    commands = parser.add_subparsers(dest="command")
    for name, words in (
        ("factor", f"prices before the ex-date times FACTOR, or {OPEN}: the list has it"),
        ("ignore", "the action does not move the price"),
        ("add", "an action that no feed has"),
    ):
        command = commands.add_parser(name, help=words)
        if name == "add":
            command.add_argument("symbol")
            command.add_argument("ex_date", type=dt.date.fromisoformat)
            command.add_argument("kind", type=CaType, choices=PRICED)
        else:
            command.add_argument("number", type=int, nargs="+", help="from the list")
        if name != "ignore":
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
            decisions: list[tuple[Key, Decimal | None]]
            if args.command == "add":
                if args.factor is None:
                    parser.error(f"{OPEN} is for the numbers of the list")
                key = new_action(conn, args.symbol, args.ex_date, args.kind)
                decisions = [(key, args.factor)]
            else:
                store = CorporateActionStore(conn)
                actions = [store.get(number) for number in args.number]
                factors: Sequence[Decimal | None] = [args.factor] * len(actions)
                if args.command == "factor" and args.factor is None:
                    factors = by_first_price(settings, actions)
                decisions = [(ca.record.key, f) for ca, f in zip(actions, factors, strict=True)]
            now = (clock or SystemClock()).now()
            text = decide(conn, settings, decisions, args.reason, now)
        except BTError as error:
            conn.rollback()
            sys.stderr.write(f"not recorded: {error}\n")
            return 1
    sys.stdout.write(f"{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
