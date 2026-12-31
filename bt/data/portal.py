"""Point-in-time data access for strategies and backtests (spec 08 D3, s3.3; P2-03).

A strategy never reads the lake. It gets a ``PortalView`` bound to one decision time,
and every row the view returns was known at that time: ``knowledge_ts <= decision_ts``.
The same holds for dated facts about securities (sector, surveillance, price band) and
for the members of an index: an end that was announced later is still open.
Rows known later are left out, exactly as if they did not exist yet; asking for a date
after the decision date raises ``LookaheadError``; a decision date inside the holdout
vault of the hypothesis raises ``VaultAccessError`` until the vault is opened.

A row counts as known as a whole, from the evening of its day on. What NSE only adds at night
(deliveries; volume, P/E, P/B and yield of an index; futures and options) is not marked:
whoever decides in the evening takes that from the session before, as ``bt.signals.panels``
does (ADR 0094).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray
from pydantic import BeforeValidator, model_validator

from bt.common.calendars import TradingCalendar
from bt.common.config import ConfigModel, load_yaml_model
from bt.common.errors import DataNotAvailable, LookaheadError, VaultAccessError
from bt.common.rules.models import Status
from bt.common.timeutil import ist_date, to_utc
from bt.data.adjust.config import AdjustmentConfig
from bt.data.adjust.engine import EQ_ADJUSTED_SCHEMA, Event, Mode, adjust_table
from bt.data.master.identifiers import Attr
from bt.data.master.index_membership import Interval
from bt.data.master.timeline import AttrRow, Period
from bt.data.store.release import LakeReader

Adjusted = Literal["none", "split", "total_return"]
_MODES = {"split": Mode.SPLIT_ONLY, "total_return": Mode.SPLIT_DIV}
_TS = pa.timestamp("us", tz="UTC")
_PROVENANCE = ("source_format", "source_doc_id", "published_at", "ingested_at")
KNOWLEDGE = "knowledge_ts"
_OF_SECURITIES = ("eq_eod", "eq_size")  # tables with one row for each security and day
_KEY = ("trade_date", "security_id")
_MICROS_PER_MINUTE = 60_000_000
_IST_OFFSET_MINUTES = 330  # IST is UTC+05:30 all year, no daylight saving


def _clock(value: object) -> dt.time:
    if not isinstance(value, str):
        raise ValueError('write the time as text, for example "19:00"')
    return dt.time.fromisoformat(value)


class PortalConfig(ConfigModel):
    eod_known_at: dict[str, Annotated[dt.time, BeforeValidator(_clock)]]
    status: Status

    @model_validator(mode="after")
    def _naive(self) -> Self:
        if any(at.tzinfo is not None for at in self.eod_known_at.values()):
            raise ValueError("eod_known_at times are IST wall-clock times without an offset")
        return self


def load_portal(config_dir: Path) -> PortalConfig:
    return load_yaml_model(config_dir / "portal.yaml", PortalConfig)


@dataclass(frozen=True, slots=True)
class VaultWindow:
    """Dates hidden from one hypothesis until its vault is opened, inclusive."""

    start: dt.date
    end: dt.date

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError("vault start must not be after its end")

    def overlaps(self, first: dt.date, last: dt.date) -> bool:
        return first <= self.end and last >= self.start

    @classmethod
    def before(cls, registered_on: dt.date, months: int) -> VaultWindow:
        """The last ``months`` calendar months of data at registration (spec 08 s5.2)."""
        if months < 1:
            raise ValueError("months must be at least 1")
        index = registered_on.year * 12 + registered_on.month - 1 - months
        year, month = divmod(index, 12)
        first = dt.date(year, month + 1, 1)
        next_month = dt.date(year + (month + 1) // 12, (month + 1) % 12 + 1, 1)
        last_day = (next_month - dt.timedelta(days=1)).day
        start = first.replace(day=min(registered_on.day, last_day)) + dt.timedelta(days=1)
        return cls(start, registered_on)


def knowledge_times(table: pa.Table, config: PortalConfig) -> pa.Array:
    """When each daily row became known: ``published_at``, else the trade date at the
    configured time. Raises if a row has neither."""
    published = table.column("published_at").combine_chunks().cast(_TS)
    days = table.column("trade_date").combine_chunks().cast(pa.timestamp("us"))
    midnight = days.cast(pa.int64()).to_numpy(zero_copy_only=False)
    encoded = table.column("exchange").combine_chunks().dictionary_encode()
    names = encoded.dictionary.to_pylist()
    offsets = np.zeros(len(names), dtype=np.int64)
    ruled = np.zeros(len(names), dtype=bool)
    for i, name in enumerate(names):
        at = config.eod_known_at.get(name)
        if at is not None:
            minutes = at.hour * 60 + at.minute - _IST_OFFSET_MINUTES
            offsets[i] = minutes * _MICROS_PER_MINUTE + at.second * 1_000_000
            ruled[i] = True
    index = encoded.indices.to_numpy(zero_copy_only=False)
    missing = ~ruled[index] & published.is_null().to_numpy(zero_copy_only=False)
    if missing.any():
        bad = sorted({names[i] for i in index[missing]})
        raise LookaheadError(
            f"rows of {bad} have no published_at and no eod_known_at rule: "
            "their knowledge time is unknown"
        )
    default = pa.array(midnight + offsets[index], type=pa.int64()).cast(_TS)
    return pc.coalesce(published, default)


def _codes(table: pa.Table, column: str) -> tuple[list[str], NDArray[np.int64]]:
    """The different values of a text column, and for each row the number of its own."""
    encoded = table.column(column).combine_chunks().dictionary_encode()
    return encoded.dictionary.to_pylist(), np.asarray(encoded.indices, dtype=np.int64)


def _with_knowledge(table: pa.Table, config: PortalConfig) -> pa.Table:
    return table.append_column(KNOWLEDGE, knowledge_times(table, config))


class DataPortal:
    """Holds one release's daily tables and hands out views bound to a decision time."""

    def __init__(
        self,
        *,
        eq_eod: pa.Table,
        calendar: TradingCalendar,
        config: PortalConfig,
        adjustment: AdjustmentConfig,
        snapshot: str,
        events: Sequence[Event] = (),
        memberships: Mapping[str, Sequence[Interval]] | None = None,
        daily: Mapping[str, pa.Table] | None = None,
        facts: Iterable[AttrRow] = (),
        vault: VaultWindow | None = None,
        vault_open: bool = False,
    ) -> None:
        self._eq = _with_knowledge(eq_eod, config)
        self._daily = {name: _with_knowledge(t, config) for name, t in (daily or {}).items()}
        self._facts = tuple(facts)
        self._calendar = calendar
        self._adjustment = adjustment
        self._snapshot = snapshot
        self._events = tuple(events)
        self._memberships = dict(memberships or {})
        self._vault = vault
        self._vault_open = vault_open

    @classmethod
    def from_release(
        cls,
        reader: LakeReader,
        release_id: int,
        *,
        calendar: TradingCalendar,
        config: PortalConfig,
        adjustment: AdjustmentConfig,
        start: dt.date | None = None,
        end: dt.date | None = None,
        events: Sequence[Event] = (),
        memberships: Mapping[str, Sequence[Interval]] | None = None,
        daily: Iterable[str] = (),
        facts: Iterable[AttrRow] = (),
        security_ids: Collection[int] | None = None,
        vault: VaultWindow | None = None,
        vault_open: bool = False,
    ) -> DataPortal:
        """``daily`` names further daily tables to hold. ``security_ids``: hold the rows of
        these only."""
        release = reader.release(release_id)
        wanted = None if security_ids is None else pc.field("security_id").isin([*security_ids])

        def load(name: str) -> pa.Table:
            where = wanted if name in _OF_SECURITIES else None
            return reader.load(name, release_id, start=start, end=end, where=where)

        return cls(
            eq_eod=load("eq_eod"),
            daily={name: load(name) for name in daily},
            calendar=calendar,
            config=config,
            adjustment=adjustment,
            snapshot=release.snapshot_id,
            events=events,
            memberships=memberships,
            facts=facts,
            vault=vault,
            vault_open=vault_open,
        )

    def at(self, decision_ts: dt.datetime, session: dt.date | None = None) -> PortalView:
        """The data as known at ``decision_ts`` (timezone-aware). ``session``: the last one
        that is over, for a decision that is made before the next one opens."""
        decision = to_utc(decision_ts)
        last = self._calendar.session_on_or_before(ist_date(decision))
        if session is None:
            session = last
        elif session > last or not self._calendar.is_session(session):
            raise LookaheadError(f"{session} is no session that was over on {ist_date(decision)}")
        self.check_vault(session)
        return PortalView(self, decision, session)

    def check_vault(self, first: dt.date, last: dt.date | None = None) -> None:
        """Refuse a read of any day from ``first`` to ``last`` inside an unopened vault."""
        last = first if last is None else last
        if self._vault is not None and not self._vault_open and self._vault.overlaps(first, last):
            asked = f"{first} is" if first == last else f"{first}..{last} is at least partly"
            raise VaultAccessError(
                f"{asked} inside the holdout vault {self._vault.start}..{self._vault.end}, "
                "which has not been opened"
            )

    # ------------------------------------------------------------ used by the view

    def _known(self, table: pa.Table, decision: dt.datetime) -> pa.ChunkedArray:
        return pc.less_equal(table.column(KNOWLEDGE), pa.scalar(decision, type=_TS))

    def _select(
        self, table: pa.Table, decision: dt.datetime, start: dt.date, end: dt.date
    ) -> pa.Table:
        """Rows dated ``start..end`` and known at ``decision``; proven before returning."""
        days = table.column("trade_date")
        in_range = pc.and_(pc.greater_equal(days, start), pc.less_equal(days, end))
        rows = table.filter(pc.and_(in_range, self._known(table, decision)))
        if rows.num_rows:
            latest = pc.max(rows.column(KNOWLEDGE)).as_py()
            if latest > decision:
                raise LookaheadError(
                    f"a row known only at {latest.isoformat()} reached a read at "
                    f"{decision.isoformat()}"
                )
        return rows

    def _primary(self, rows: pa.Table) -> pa.Table:
        """One row per security and date: the configured price series, first exchange
        in the configured priority."""
        exchanges, exchange = _codes(rows, "exchange")
        listed, series = _codes(rows, "series")
        priority = self._adjustment.exchange_priority
        rank = np.zeros((len(exchanges), len(listed)), dtype=np.int64)
        for i, name in enumerate(exchanges):
            first = priority.index(name) if name in priority else len(priority)
            order = self._adjustment.price_series.get(name)
            for j, one in enumerate(listed):
                place = 0 if order is None else order.index(one) if one in order else None
                rank[i, j] = -1 if place is None else first * 1000 + place
        ranks = rank[exchange, series]
        days = rows.column("trade_date").to_numpy()
        ids = rows.column("security_id").to_numpy()
        best = np.lexsort((ranks, ids, days))
        best = best[ranks[best] >= 0]
        new = np.ones(len(best), dtype=bool)
        new[1:] = (days[best[1:]] != days[best[:-1]]) | (ids[best[1:]] != ids[best[:-1]])
        return rows.take(pa.array(np.sort(best[new])))


class PortalView:
    """Everything known at one decision time. Create with ``DataPortal.at``."""

    def __init__(self, portal: DataPortal, decision_ts: dt.datetime, session: dt.date) -> None:
        self._portal = portal
        self.decision_ts = decision_ts
        self.session = session

    def snapshot_id(self) -> str:
        return self._portal._snapshot

    def sessions(self) -> tuple[dt.date, ...]:
        """From the first day with a price to the decision date."""
        first = pc.min(self._portal._eq.column("trade_date")).as_py()
        if first is None or first > self.session:
            return ()
        return self._portal._calendar.sessions_in_range(first, self.session)

    @property
    def following(self) -> dt.date:
        """The session after the decision date: the first one a decision can trade in."""
        return self._portal._calendar.next_session(self.session)

    def bars(
        self,
        security_ids: Sequence[int],
        fields: Sequence[str],
        lookback: int,
        adjusted: Adjusted = "total_return",
        *,
        end: dt.date | None = None,
    ) -> pa.Table:
        """Daily bars of the last ``lookback`` sessions up to ``end`` (default: the
        decision date), one row per security and date, sorted by security then date.

        ``adjusted`` prices are adjusted as of the decision date with the corporate
        actions published by the decision time. Columns: ``trade_date``,
        ``security_id`` and ``fields``.
        """
        portal = self._portal
        if lookback < 1:
            raise ValueError("lookback must be at least 1")
        last = self.session if end is None else end
        if last > self.session:
            raise LookaheadError(f"bars up to {last} asked at the decision date {self.session}")
        last = portal._calendar.session_on_or_before(last)
        first = portal._calendar.shift(last, -(lookback - 1))
        portal.check_vault(first, last)
        wanted = pc.is_in(
            portal._eq.column("security_id"), value_set=pa.array(security_ids, type=pa.int64())
        )
        rows = portal._select(portal._eq.filter(wanted), self.decision_ts, first, last)
        rows = portal._primary(rows).sort_by(
            [("security_id", "ascending"), ("trade_date", "ascending")]
        )
        if adjusted == "none":
            available = [n for n in rows.schema.names if n not in (*_PROVENANCE, KNOWLEDGE)]
            table = rows
        else:
            table = adjust_table(
                rows.drop_columns([KNOWLEDGE]),
                portal._events,
                as_of=self.session,
                knowledge_ts=self.decision_ts,
                mode=_MODES[adjusted],
            )
            available = EQ_ADJUSTED_SCHEMA.names
        unknown = [name for name in fields if name not in available or name in _KEY]
        if unknown:
            raise ValueError(f"unknown fields {unknown}; available: {available}")
        return table.select([*_KEY, *fields]).replace_schema_metadata(None)

    def daily(self, dataset: str, lookback: int) -> pa.Table:
        """The rows of another daily table over the last ``lookback`` sessions."""
        portal = self._portal
        table = portal._daily.get(dataset)
        if table is None:
            raise DataNotAvailable(f"no {dataset} table was loaded into the portal")
        first = portal._calendar.shift(self.session, 1 - lookback)
        portal.check_vault(first, self.session)
        rows = portal._select(table, self.decision_ts, first, self.session)
        return rows.select([n for n in rows.schema.names if n not in (*_PROVENANCE, KNOWLEDGE)])

    def facts(self, attr: Attr) -> list[AttrRow]:
        """What was known of ``attr`` for each security, up to the next session. An end has
        no time of its own on record: one at the next session counts as known, a later one
        as not known."""
        known = []
        for row in self._portal._facts:
            if row.attr != attr or to_utc(row.published_at) > self.decision_ts:
                continue
            start, end = row.period.start, row.period.end
            if start > self.following:
                continue
            if end is not None and end > self.following:
                row = replace(row, period=Period(start))
            known.append(row)
        return known

    def events(self) -> list[Event]:
        """The corporate actions announced by then, also those that are still to come."""
        return [e for e in self._portal._events if to_utc(e.published_at) <= self.decision_ts]

    def members(self, name: str) -> list[Interval]:
        """The history of index ``name``, dummies included, as announced by then.

        An entry announced after the decision time is not there yet, and an exit announced
        after it has not happened yet.
        """
        intervals = self._portal._memberships.get(name)
        if intervals is None:
            raise DataNotAvailable(f"no membership history loaded for {name!r}")
        known = []
        for one in intervals:
            if one.announced_at is not None and to_utc(one.announced_at) > self.decision_ts:
                continue
            leaves = one.exit_announced_at
            if leaves is not None and to_utc(leaves) > self.decision_ts:
                one = replace(one, end=None, exit_announced_at=None)
            known.append(one)
        return known

    def universe(self, name: str) -> list[int]:
        """Members of index ``name`` on the decision date, as announced by then."""
        members = (i for i in self.members(name) if not i.is_dummy and i.covers(self.session))
        return sorted({i.security_id for i in members})

    def option_chain(self, underlying: str, expiry: dt.date | None = None) -> pa.Table:
        """Option rows of ``underlying`` on the latest session known at the decision time."""
        portal = self._portal
        fo = portal._daily.get("fo_eod")
        if fo is None:
            raise DataNotAvailable("no fo_eod table was loaded into the portal")
        mask = pc.and_(
            pc.equal(fo.column("underlying_symbol"), underlying),
            pc.starts_with(fo.column("instrument_type"), "OPT"),
        )
        if expiry is not None:
            mask = pc.and_(mask, pc.equal(fo.column("expiry_date"), expiry))
        first = portal._calendar.shift(self.session, -5)
        rows = portal._select(fo.filter(mask), self.decision_ts, first, self.session)
        if rows.num_rows:
            latest = pc.max(rows.column("trade_date"))
            portal.check_vault(latest.as_py())
            rows = rows.filter(pc.equal(rows.column("trade_date"), latest))
        keep = [n for n in rows.schema.names if n not in (*_PROVENANCE, KNOWLEDGE)]
        return rows.select(keep).sort_by(
            [("expiry_date", "ascending"), ("strike", "ascending"), ("option_type", "ascending")]
        )

    def fundamentals(self, security_ids: Sequence[int], fields: Sequence[str]) -> pa.Table:
        raise DataNotAvailable("fundamentals are not built yet (ticket P1-13)")
