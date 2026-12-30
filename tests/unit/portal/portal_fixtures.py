"""A small synthetic market for the portal tests: eight securities over a year and a
half of sessions, with late-published rows, corporate actions and index changes."""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pyarrow as pa

from bt.common.calendars import TradingCalendar
from bt.common.timeutil import IST, to_utc
from bt.data.adjust.config import AdjustmentConfig, load_adjustment
from bt.data.adjust.engine import Event
from bt.data.corpactions.subject import CaType
from bt.data.master.identifiers import Attr
from bt.data.master.index_membership import Interval
from bt.data.master.timeline import AttrRow, Period
from bt.data.portal import DataPortal, PortalConfig, VaultWindow, load_portal
from bt.data.store.canonical import EQ_SIZE_SCHEMA
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import INGESTED, event
from tests.unit.quality.dq_fixtures import eq_row, eq_table, fo_row, fo_table

D = Decimal
ADJUSTMENT: AdjustmentConfig = load_adjustment(CONFIG_DIR)
PORTAL: PortalConfig = load_portal(CONFIG_DIR)
START, END = dt.date(2023, 1, 2), dt.date(2024, 6, 28)
SECURITIES = tuple(range(1, 9))
INDEX = "TESTIDX"
LATE_EVERY = 13  # every thirteenth row reaches the system two sessions late
EOD_KNOWN = dt.time(19, 0)
DECISION = dt.time(20, 0)


def at(day: dt.date, clock: dt.time = DECISION) -> dt.datetime:
    return dt.datetime.combine(day, clock, tzinfo=IST)


def price(rng: random.Random, low: float = 20.0, high: float = 5000.0) -> Decimal:
    return D(f"{rng.uniform(low, high):.2f}")


def eq_rows(calendar: TradingCalendar, seed: int = 7) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    sessions = calendar.sessions_in_range(START, END)
    rows: list[dict[str, Any]] = []
    for security_id in SECURITIES:
        level = 100.0 * security_id
        previous: Decimal | None = None
        for n, day in enumerate(sessions):
            level *= 1.0 + rng.gauss(0.0004, 0.015)
            close = D(f"{level:.2f}")
            row = eq_row(
                day,
                security_id,
                str(close),
                None if previous is None else str(previous),
                volume=rng.randrange(1_000, 500_000),
            )
            if (n + security_id) % LATE_EVERY == 0:
                row["published_at"] = to_utc(at(calendar.shift(day, 2), dt.time(10, 0)))
            rows.append(row)
            previous = close
    return rows


def events() -> list[Event]:
    return [
        event(3, CaType.SPLIT, dt.date(2023, 9, 15), r="0.2", m="5"),
        event(5, CaType.DIVIDEND, dt.date(2023, 11, 10), r="0.985", cash="12.00"),
        event(6, CaType.BONUS, dt.date(2024, 2, 9), r="0.5", m="2"),
        # Published three weeks after its ex-date: unknown to decisions in between.
        event(
            2,
            CaType.DIVIDEND,
            dt.date(2023, 12, 1),
            r="0.97",
            cash="9.00",
            published_at=at(dt.date(2023, 12, 22), dt.time(12, 0)),
        ),
    ]


def interval(security_id: int, start: dt.date, end: dt.date | None = None, **more: Any) -> Interval:
    values: dict[str, Any] = {"entry_observed": False, "announced_at": None}
    values.update(more)
    return Interval(INDEX, security_id, start, end, **values)


def memberships() -> dict[str, list[Interval]]:
    change = dt.date(2023, 10, 3)
    announced = at(dt.date(2023, 9, 1), dt.time(18, 0))
    second = dt.date(2024, 3, 28)
    second_announced = at(dt.date(2024, 2, 28), dt.time(18, 0))
    return {
        INDEX: [
            interval(1, START),
            interval(2, START),
            interval(3, START),
            interval(4, START, change, exit_announced_at=announced),
            interval(5, START, second, exit_announced_at=second_announced),
            interval(6, change, entry_observed=True, announced_at=announced),
            interval(7, second, entry_observed=True, announced_at=second_announced),
            interval(99, change, entry_observed=True, announced_at=announced, is_dummy=True),
        ]
    }


def fo_rows(calendar: TradingCalendar) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    expiry = dt.date(2024, 3, 28)
    for n, day in enumerate(calendar.sessions_in_range(dt.date(2024, 3, 1), dt.date(2024, 3, 15))):
        for k, (strike, option_type) in enumerate(
            (("22000", "CE"), ("22000", "PE"), ("22500", "CE"))
        ):
            rows.append(
                fo_row(
                    100 + k,
                    "OPTIDX",
                    f"{300 + n + 10 * k}.00",
                    day=day,
                    expiry=expiry,
                    strike=strike,
                    option_type=option_type,
                )
            )
        rows.append(fo_row(200, "FUTIDX", f"{22100 + n}.00", day=day, expiry=expiry))
        rows.append(
            fo_row(
                300,
                "OPTIDX",
                f"{50 + n}.00",
                day=day,
                expiry=dt.date(2024, 4, 25),
                strike="22000",
                option_type="CE",
            )
        )
    return rows


def size_rows(calendar: TradingCalendar, seed: int = 5) -> list[dict[str, Any]]:
    """Number of shares of each security, every eleventh row two sessions late."""
    rng = random.Random(seed)
    rows = []
    for security_id in SECURITIES:
        for n, day in enumerate(calendar.sessions_in_range(START, END)):
            late = (n + security_id) % 11 == 0
            rows.append(
                {
                    "trade_date": day,
                    "exchange": "NSE",
                    "security_id": security_id,
                    "face_value": D(10),
                    "shares": rng.randrange(1_000_000, 9_000_000),
                    "mcap_inr": D(1),
                    "upper_band_hit": None,
                    "lower_band_hit": None,
                    "source_doc_id": None,
                    "published_at": at(calendar.shift(day, 2), dt.time(10)) if late else None,
                    "ingested_at": INGESTED,
                }
            )
    return rows


def size_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=EQ_SIZE_SCHEMA)


def fact(
    security_id: int,
    value: str,
    start: dt.date,
    end: dt.date | None = None,
    *,
    told: dt.datetime,
    attr: Attr = Attr.SECTOR,
) -> AttrRow:
    return AttrRow(security_id, attr, value, Period(start, end), to_utc(told))


def facts(calendar: TradingCalendar) -> list[AttrRow]:
    """Each security changes its sector every 60 sessions, told on the evening before; for
    the even ones it is told a week too late."""
    sessions = calendar.sessions_in_range(START, END)
    out = []
    for security_id in SECURITIES:
        starts = [START, *sessions[security_id * 7 :: 60]]
        for n, start in enumerate(starts):
            shift = 5 if n and security_id % 2 == 0 else -1
            out.append(
                fact(
                    security_id,
                    f"sector {n}",
                    start,
                    starts[n + 1] if n + 1 < len(starts) else None,
                    told=at(calendar.shift(start, shift)),
                )
            )
    return out


def poison_sizes(rows: list[dict[str, Any]], decision: dt.datetime, rng: random.Random) -> pa.Table:
    return size_table(
        [
            dict(row, shares=rng.randrange(1, 100)) if known_at(row) > to_utc(decision) else row
            for row in rows
        ]
    )


def poison_facts(
    items: list[AttrRow], decision: dt.datetime, following: dt.date, rng: random.Random
) -> list[AttrRow]:
    """A fact told later gets another value and start, and an end after the next session
    another day after it."""
    out = []
    for item in items:
        start, end = item.period.start, item.period.end
        if to_utc(item.published_at) > to_utc(decision):
            start -= dt.timedelta(days=rng.randrange(0, 90))
            item = replace(item, value=f"poison {rng.random()}", period=Period(start))
        elif end is not None and end > following:
            later = following + dt.timedelta(days=rng.randrange(1, 90))
            item = replace(item, period=Period(start, later))
        out.append(item)
    return out


def make_portal(
    calendar: TradingCalendar,
    rows: list[dict[str, Any]],
    *,
    corporate_actions: list[Event] | None = None,
    members: dict[str, list[Interval]] | None = None,
    fo: list[dict[str, Any]] | None = None,
    sizes: pa.Table | None = None,
    dated: list[AttrRow] | None = None,
    vault: VaultWindow | None = None,
    vault_open: bool = False,
    config: PortalConfig = PORTAL,
) -> DataPortal:
    return DataPortal(
        eq_eod=eq_table(rows),
        calendar=calendar,
        config=config,
        adjustment=ADJUSTMENT,
        snapshot="test-snapshot",
        events=events() if corporate_actions is None else corporate_actions,
        memberships=memberships() if members is None else members,
        daily={
            name: table
            for name, table in (("fo_eod", fo and fo_table(fo)), ("eq_size", sizes))
            if table is not None
        },
        facts=dated or (),
        vault=vault,
        vault_open=vault_open,
    )


def known_at(row: dict[str, Any]) -> dt.datetime:
    """The knowledge time the portal must give a row (the rule under test, restated)."""
    if row["published_at"] is not None:
        return to_utc(row["published_at"])
    return to_utc(at(row["trade_date"], EOD_KNOWN))


_EQ_PRICES = ("open", "high", "low", "close", "prev_close")


def poison_eq(rows: list[dict[str, Any]], decision: dt.datetime, rng: random.Random) -> list[Any]:
    """Every row not known at ``decision`` gets random prices and volume."""
    out = []
    for row in rows:
        if known_at(row) > to_utc(decision):
            row = dict(row)
            for name in _EQ_PRICES:
                row[name] = price(rng)
            row["volume"] = rng.randrange(1, 10_000_000)
        out.append(row)
    return out


def poison_events(items: list[Event], decision: dt.datetime, rng: random.Random) -> list[Event]:
    return [
        replace(e, price_factor=D(f"{rng.uniform(0.05, 0.95):.4f}"))
        if to_utc(e.published_at) > to_utc(decision)
        else e
        for e in items
    ]


def poison_members(
    members: dict[str, list[Interval]], decision: dt.datetime, rng: random.Random
) -> dict[str, list[Interval]]:
    """An entry not yet announced gets a random start, an exit not yet announced a random
    end; both random dates may fall before the decision date."""
    out = []
    for item in members[INDEX]:
        if item.announced_at is not None and to_utc(item.announced_at) > to_utc(decision):
            item = replace(item, start=START + dt.timedelta(days=rng.randrange(0, 500)), end=None)
        late_exit = item.exit_announced_at
        if late_exit is not None and to_utc(late_exit) > to_utc(decision):
            item = replace(item, end=item.start + dt.timedelta(days=rng.randrange(1, 500)))
        out.append(item)
    return {INDEX: out}


def table_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table.combine_chunks())
    return sink.getvalue().to_pybytes()
