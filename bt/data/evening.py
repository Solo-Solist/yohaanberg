"""One session of NSE, from its files to a data release (spec 02 s6.1, 11 s4.1; ticket P4-03).

``fetch`` gets the files of a session into the RAW store. ``take`` brings the reference data up
to the session, makes its rows, checks them and publishes a release. All of that is one
transaction: when a check blocks, only the results of the checks are kept.

- Without the bhavcopy and the levels of the indices there is no session. The levels are in the
  daily bundle, and once more in a file that comes near midnight. Any other file may be
  missing, unreadable or refused by a check. What it is about stays as it was, and ``missing``
  says so.
- A file is worth waiting for until its deadline in ``config/dq.yaml`` (``waiting``). Four of
  them come at night: what they bring is filled in when the session is taken again.
- Dividends, splits and the like are in the daily bundle too, some weeks ahead (ADR 0094).
- Price bands and surveillance stages count from the next session on, and the ban list is for
  that one only.
- The lists of members and sectors have no date. They are read for the latest session only.
- The last session can be taken again, for a file that came late or was corrected.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import pyarrow as pa
import pyarrow.compute as pc

from bt.common.calendars import TradingCalendar
from bt.common.errors import BTError
from bt.common.timeutil import Clock, FixedClock, ist_date, ist_datetime, to_ist
from bt.data.adjust.config import AdjustmentConfig, load_adjustment
from bt.data.adjust.engine import DIVIDEND_TYPES, Event
from bt.data.adjust.factor_fill import check_against_exchange, fill_price_factors
from bt.data.adjust.prices import BAR_COLUMNS, PriceBook
from bt.data.connectors.config import SourcesConfig, load_sources
from bt.data.connectors.fetch import FetchStatus, fetch_to_raw
from bt.data.connectors.http import HttpError, PoliteClient
from bt.data.corpactions.ingest import EX_DATE_OPEN, ingest_announcements, with_face_value
from bt.data.corpactions.store import CaRecord, CorporateActionStore, StoredCa
from bt.data.corpactions.subject import CaType
from bt.data.master.attach import attach_security_ids
from bt.data.master.fo_contract import FoContractMaster
from bt.data.master.identifiers import Attr, IdentifierIndex
from bt.data.master.index_membership import CountBreak, IndicesConfig, follow, load_indices
from bt.data.master.index_membership_store import IndexMembershipStore
from bt.data.master.listings import Change, by_security, keep, register
from bt.data.master.security_master import SecurityMaster
from bt.data.parsers.cm_bhavcopy import CmFormat, parse_cm_bhavcopy, route_cm_format
from bt.data.parsers.cm_delivery import parse_cm_delivery
from bt.data.parsers.common import Parsed, QuarantinedRow
from bt.data.parsers.corporate_actions import CaAnnouncement
from bt.data.parsers.fo_bhavcopy import FoFormat, parse_fo_bhavcopy, route_fo_format
from bt.data.parsers.nse_daily import (
    ActionRow,
    IndexRow,
    SizeRow,
    parse_actions,
    parse_band_hits,
    parse_fo_ban,
    parse_index_closes,
    parse_index_levels,
    parse_index_members,
    parse_market_cap,
    parse_price_bands,
    parse_surveillance,
)
from bt.data.portal import PortalConfig, load_portal
from bt.data.quality.config import DqConfig, clock, load_dq
from bt.data.quality.eq_checks import q04_calendar
from bt.data.quality.evening_checks import q22_sequence, q23_index_levels, q24_sizes, q25_lines
from bt.data.quality.freshness import session_times
from bt.data.quality.ref_checks import (
    q14_factors_confirmed,
    q15_factor_range,
    q16_member_count,
    q18_identifier_conflicts,
)
from bt.data.quality.result import CheckResult, DqBlocked, DqReport, Severity, result
from bt.data.quality.runner import check_eq_session, check_fo_session
from bt.data.quality.store import ACCEPTED, DqStore, RevisionLog
from bt.data.store.canonical import (
    Origin,
    eq_eod_table,
    eq_size_table,
    fo_eod_table,
    index_eod_table,
)
from bt.data.store.publish import EQ_EOD, EQ_SIZE, FO_EOD, INDEX_EOD, DatasetSpec, publish
from bt.data.store.raw import RawDocument, RawStore
from bt.data.store.release import (
    LakeReader,
    PgReleaseCatalog,
    Release,
    ReleaseBuilder,
    latest_release,
)
from bt.live.chain import Connection

LEVELS, DELIVERY, BUNDLE = "NSE_INDEX_CLOSE", "NSE_SEC_BHAVDATA", "NSE_PR_BUNDLE"
BANDS, STAGES, BAN = "NSE_PRICE_BANDS", "NSE_SURVEILLANCE", "NSE_FO_BAN"
MEMBERS, SECTORS = "NSE_MEMBERS_500", "NSE_MEMBERS_ALL"
NEXT_SESSION = (BANDS, STAGES, BAN)
UNIVERSE = "NIFTY500"
LOOK_BACK = dt.timedelta(days=10)  # corporate actions with an ex-date this long ago
LOOK_AHEAD = dt.timedelta(days=7)  # the ones to decide on are named from then on
ANNOUNCED = dt.timedelta(days=60)  # the daily bundle names none that is further ahead
SMALL = Decimal("0.9")  # a dividend with a factor above it explains no jump of the price
# A failed check on one of these keeps its own rows out, not the session.
SPARE = frozenset({FO_EOD.name, "index_membership"})
# New rows of these on a day that was in already are of a file that comes at night.
AT_NIGHT = frozenset({FO_EOD.name, INDEX_EOD.name})
LEVEL_FILES = (BUNDLE + " index levels", LEVELS)


class EveningError(BTError):
    """The session cannot be taken."""


@dataclass(frozen=True, slots=True)
class Rules:
    calendar: TradingCalendar
    sources: SourcesConfig
    dq: DqConfig
    adjustment: AdjustmentConfig
    indices: IndicesConfig
    portal: PortalConfig

    @classmethod
    def load(cls, config_dir: Path) -> Rules:
        return cls(
            TradingCalendar.from_seed(config_dir / "calendars"),
            load_sources(config_dir),
            load_dq(config_dir),
            load_adjustment(config_dir),
            load_indices(config_dir),
            load_portal(config_dir),
        )

    @property
    def known_at(self) -> dt.time:
        """A file without a time of its own counts as public from then on."""
        return self.portal.eod_known_at["NSE"]

    def formats(self, session: dt.date) -> tuple[CmFormat, FoFormat]:
        switch = self.sources.routing
        return (
            route_cm_format(session, switch.cm_udiff_switch_date),
            route_fo_format(session, switch.fo_udiff_switch_date),
        )

    def times(self, source: str, session: dt.date) -> tuple[dt.datetime, dt.datetime] | None:
        """``(sla, escalate)`` of a file, when it has a deadline."""
        rule = self.dq.freshness.session.get(source)
        return session_times(rule, session)[1:] if rule else None


def by_index(rows: Iterable[IndexRow], indices: IndicesConfig) -> dict[str, IndexRow]:
    """The levels that are read every day, by the code of the index."""
    return {code: row for row in rows if row.close and (code := indices.code_of(row.name))}


def last_session(release: Release | None) -> dt.date | None:
    """The last session that a release holds."""
    files = release.dataset(EQ_EOD.name) if release else ()
    return max((file.max_date for file in files if file.max_date), default=None)


def first_session(release: Release) -> dt.date:
    return min(file.min_date for file in release.dataset(EQ_EOD.name) if file.min_date)


def due(rules: Rules, last: dt.date, now: dt.datetime) -> tuple[dt.date, ...]:
    """The sessions after ``last`` whose bhavcopy should be there by now."""
    today = ist_date(now)
    expected = rules.dq.freshness.session[CmFormat.UDIFF.value].expected
    if to_ist(now).time() < clock(expected):
        today -= dt.timedelta(days=1)
    return rules.calendar.sessions_in_range(last + dt.timedelta(days=1), today)


# ------------------------------------------------------------------------------ the files


class File(NamedTuple):
    document: RawDocument
    content: bytes
    day: dt.date  # the one that was asked for


@dataclass(slots=True)
class Files:
    """What there is for one session. ``missing`` says of every other source why it is not, and
    ``unanswered`` are those that may still be there: the exchange did not say."""

    session: dt.date
    following: dt.date
    found: dict[str, File] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)
    unanswered: list[str] = field(default_factory=list)

    @property
    def lacking(self) -> set[str]:
        """The missing files without which there is no session: the prices of the shares, and the
        levels of the indices, which two files have."""
        levels = {BUNDLE, LEVELS}
        none = not levels & self.found.keys()
        return {name for name in self.missing if name in CmFormat or (none and name in levels)}

    def must[T](self, source: str, parse: Callable[[bytes, dt.date], T]) -> T:
        if source not in self.found:
            raise EveningError(f"{source}: {self.missing[source]}")
        return parse(self.found[source].content, self.found[source].day)

    def read[T](
        self, source: str, parse: Callable[[bytes, dt.date], T], part: str = ""
    ) -> T | None:
        """``None`` when the file is not there or cannot be read."""
        try:
            return self.must(source, parse) if source in self.found else None
        except BTError as error:
            self.missing[source + part] = f"cannot be read: {error}"
            return None


def fetch(
    client: PoliteClient,
    raw: RawStore,
    rules: Rules,
    session: dt.date,
    *,
    latest: bool,
    refetch: bool = False,
    clock: Clock | None = None,
) -> Files:
    """The files of ``session``. The caller commits the catalog of the RAW store."""
    files = Files(session, rules.calendar.next_session(session))
    cash, derivatives = rules.formats(session)
    dated = (cash.value, BUNDLE, LEVELS, DELIVERY, derivatives.value)
    wanted = dict.fromkeys((*dated, BANDS, STAGES), session) | {BAN: files.following}
    if latest:
        wanted |= dict.fromkeys((MEMBERS, SECTORS), session)
    for source, day in wanted.items():
        document, why = None, f"no file for {day}"
        try:
            got = fetch_to_raw(
                client,
                raw,
                rules.sources,
                source=source,
                business_date=day,
                refetch=refetch,
                clock=clock,
            )
            why = got.detail or why
            # The archive can answer with the file of the day before. For a list without a
            # date that is a list without a change.
            if got.status is not FetchStatus.STALE_COPY or source not in dated:
                document = got.document
        except HttpError as error:
            why = str(error)
            files.unanswered.append(source)
        if document is None:  # on a second look: what was there before is still good
            document = next(iter(raw.find_by_date(source, day)[-1:]), None)
        if document is None:
            files.missing[source] = why
        else:
            files.found[source] = File(document, raw.read(document), day)
        if source in (cash.value, LEVELS) and files.lacking:
            return files  # nothing else is of use; the next try asks for all of them
    return files


def waiting(files: Files, rules: Rules, now: dt.datetime) -> dict[str, str]:
    """The missing files that may still come today. Those without which there is no session have
    the later deadline, after which somebody has to look at it."""
    found = {}
    for source, why in files.missing.items():
        if times := rules.times(source, files.session):
            until = times[source in files.lacking]
            if now < until and ist_date(until) == ist_date(now):
                found[source] = why
    return found


def gaps(files: Files, rules: Rules, now: dt.datetime) -> dict[str, str]:
    """The files that are missing though it is past their time, and what cannot be read."""
    out = {}
    for name, why in files.missing.items():
        times = rules.times(name, files.session)
        if times is None or name in files.found or now >= times[0]:
            out[name] = why
    return out


def unfinished(raw: RawStore, rules: Rules, session: dt.date) -> bool:
    """Whether a file of ``session`` that comes at night has not been fetched."""
    days = {BAN: rules.calendar.next_session(session)}
    night = {
        source: days.get(source, session)
        for source, rule in rules.dq.freshness.session.items()
        if rule.next_day
    }
    return any(
        rules.sources.sources[source].covers(day) and not raw.find_by_date(source, day)
        for source, day in night.items()
    )


# ----------------------------------------------------------------------------- the session


class Taken(NamedTuple):
    session: dt.date
    release: Release
    rows: dict[str, int]
    changed: dict[str, int]  # rows of a session that was in already, new or with other values,
    # but not what a file that comes at night brings
    news: list[str]  # what changed in the reference data, in words
    report: DqReport
    missing: dict[str, str]


class _HasLines(Protocol):
    @property
    def quarantined(self) -> tuple[QuarantinedRow, ...]: ...

    @property
    def source_rows(self) -> int: ...


def few(names: Iterable[str], shown: int = 8, total: int = 0) -> str:
    """The first names, and how many more there are. ``total`` when ``names`` are not all."""
    listed = list(names)
    more = max(total, len(listed)) - min(shown, len(listed))
    return ", ".join(listed[:shown]) + (f" and {more} more" if more else "")


class _Session:
    """The work of ``take`` before the release."""

    def __init__(
        self,
        conn: Connection,
        files: Files,
        rules: Rules,
        lake_root: Path,
        now: dt.datetime,
        accepted: Mapping[str, str],
    ) -> None:
        self.conn, self.files, self.rules, self.now = conn, files, rules, now
        self.accepted = accepted
        self.day = files.session
        self.order = rules.adjustment.price_series["NSE"]
        self.master = SecurityMaster(conn)
        self.parent = latest_release(lake_root)
        self.reader = LakeReader(lake_root)
        self.report = DqReport()
        self.news: list[str] = []
        self.index = IdentifierIndex([])
        self.values: Parsed[SizeRow] | None = None

    # ------------------------------------------------------------------- small helpers

    def published(self, source: str) -> dt.datetime:
        """When a file came out. NSE has written many old files again, years later, so its time
        counts only when no session has opened since."""
        at = self.files.found[source].document.published_at
        opens = ist_datetime(self.files.following, EX_DATE_OPEN)
        return at if at and at < opens else ist_datetime(self.day, self.rules.known_at)

    def origin(self, source: str) -> Origin:
        document = self.files.found[source].document
        return Origin(document.doc_id, self.published(source), self.now)

    def fact(self, source: str) -> dict[str, Any]:
        """Where a fact of the reference data comes from, and since when it is known."""
        document = self.files.found[source].document
        return {"source_doc_id": document.doc_id, "published_at": self.published(source)}

    def keep(
        self, attr: Attr, values: Mapping[int, str], source: str, *, complete: bool = True
    ) -> None:
        day = self.files.following if source in NEXT_SESSION else self.day
        keep(self.master, attr, values, day, complete=complete, **self.fact(source))

    def name(self, security_id: int) -> str:
        return self.index.value_of(security_id, Attr.NSE_SYMBOL, self.day) or f"no. {security_id}"

    def earlier(self, spec: DatasetSpec, sessions: int) -> pa.Table:
        """The rows of the sessions before this one, from the last release."""
        parent = self.parent
        before = self.rules.calendar.previous_session(self.day)
        start = self.rules.calendar.shift(before, 1 - sessions)
        if parent is None or not parent.dataset(spec.name):
            return spec.schema.empty_table()
        rows = self.reader.load(spec.name, parent.release_id, start=start, end=before)
        return rows.select(spec.schema.names).cast(spec.schema)

    def judge(self, *results: CheckResult) -> None:
        for found in results:
            if found.blocks:
                reason = self.accepted.get(found.check_id) or DqStore(self.conn).accepted(found)
                if reason is not None:
                    found = replace(found, severity=Severity.WARN, note=ACCEPTED + reason)
            self.report.add(found)

    def gate(self, dataset: str) -> None:
        """Raise when a check keeps the rows of ``dataset`` out."""
        blocking = [found for found in self.report.blocking if found.dataset == dataset]
        if blocking:
            raise DqBlocked(blocking)

    def read[P: _HasLines](
        self, source: str, parse: Callable[[bytes, dt.date], P], part: str = ""
    ) -> P | None:
        """A file that may be missing. Lines nobody can read are reported."""
        parsed = self.files.read(source, parse, part)
        if parsed is not None:
            self.judge(q25_lines(source + part, parsed.quarantined, parsed.source_rows, self.day))
        return parsed

    # ----------------------------------------------------------------------- the steps

    def shares(self) -> tuple[pa.Table, dict[int, str]]:
        """``eq_eod`` of the session, and the shares that traded. New and renamed securities
        come first, so that every row with an ISIN finds its own."""
        cash, _ = self.rules.formats(self.day)
        bhavcopy = self.files.must(
            cash.value, lambda content, day: parse_cm_bhavcopy(content, day, cash)
        )
        changes = register(self.master, bhavcopy, series_order=self.order, **self.fact(cash.value))
        self.index = self.master.identifier_index()
        self.say(changes)
        rows = attach_security_ids(bhavcopy, self.index)
        delivery = self.read(DELIVERY, parse_cm_delivery)
        eq = eq_eod_table(
            rows.attached,
            source_format=cash,
            delivery=delivery.by_key() if delivery else None,
            **self.origin(cash.value)._asdict(),
        )
        earlier = self.earlier(EQ_EOD, self.rules.dq.eq_eod.row_count.window_sessions)
        # In a file without ISINs the rest are bonds and block deals, which nobody can tell apart.
        lost: list[dict[str, Any]] = [
            {"symbol": u.row.symbol, "series": u.row.series, "problem": u.miss.value}
            for u in (rows.unattached if bhavcopy.has_isins else ())
        ]
        lost += [
            {"line": q.line, "problem": q.reason.value, "detail": q.detail}
            for q in bhavcopy.quarantined
        ]
        counts = earlier.group_by("trade_date").aggregate([("symbol", "count")])
        history = dict(zip(*(column.to_pylist() for column in counts.columns), strict=True))
        checks = check_eq_session(
            eq,
            earlier,
            self.day,
            self.rules.dq,
            ca_security_ids=self.actions(pa.concat_tables([earlier, eq])),
            row_count_history=[history[day] for day in sorted(history)],
            attached=len(rows.attached),
            unattached=lost,
        )
        days = {*history, self.day}
        self.judge(
            *checks,
            q22_sequence(checks.get("Q05"), self.rules.dq.eq_eod),
            q04_calendar(self.rules.calendar, "NSE", days, min(days), self.day),
            q18_identifier_conflicts(self.conn, self.day),
        )
        kinds = self.master.securities()
        traded = {
            a.security_id: a.row.symbol
            for a in rows.attached
            if kinds[a.security_id][0] == "EQUITY"
        }
        return eq, traded

    def say(self, changes: Collection[Change]) -> None:
        """What changed among the shares. Bonds come and go every day."""
        for kind, words in (
            ("NEW", "New shares"),
            ("SYMBOL", "Renamed"),
            ("ISIN", "New ISIN, a split or a consolidation"),
            ("SERIES", "In another series"),
            ("SYMBOL_LOST", "Lost their name to another share"),
        ):
            hits = [c for c in changes if c.kind == kind and c.asset_class == "EQUITY"]
            texts = (
                c.after or self.name(c.security_id)
                if kind == "NEW"
                else f"{self.name(c.security_id)} ({c.before} > {c.after or 'none'})"
                for c in hits
            )
            if hits:
                self.news.append(f"{words}: {few(texts)}")

    def announced(self, rows: Iterable[ActionRow]) -> list[CaAnnouncement]:
        """The actions of each share. The file has them once for every series of it, bonds
        too: the ones of its main series count."""
        found: dict[str, dict[str, list[ActionRow]]] = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row.series in self.order:
                found[row.symbol][row.series].append(row)
        faces = (
            {(r.symbol, r.series): r.face_value for r in self.values.rows} if self.values else {}
        )
        return [
            CaAnnouncement(
                "NSE",
                row.purpose,
                row.ex_date,
                row.record_date,
                symbol=symbol,
                series=row.series,
                company=row.company,
                face_value=faces.get((symbol, row.series)),
            )
            for symbol, series in found.items()
            for row in series[min(series, key=self.order.index)]
            if row.ex_date is not None
        ]

    def actions(self, prices: pa.Table) -> set[int]:
        """Corporate actions up to this session; returns for whom one explains a jump today."""
        store = CorporateActionStore(self.conn)
        feed = self.read(BUNDLE, parse_actions, " corporate actions")
        if feed is not None:
            found = ingest_announcements(
                store,
                self.index,
                self.announced(feed.rows),
                exchange="NSE",
                first_seen_at=self.published(BUNDLE),
                source_doc_id=self.files.found[BUNDLE].document.doc_id,
                window=(self.day, self.day + ANNOUNCED),
                named_on=self.day,
            )
            soon = self.day + LOOK_AHEAD
            gone = [ca for ca in found.withdrawn if ca.record.ex_date <= soon]
            if gone:
                self.news.append(f"Withdrawn by NSE, still on record: {self.cases(gone)}")
            strays = [
                f"{a.symbol} {a.subject} {a.ex_date}"
                for a in (miss.announcement for miss in found.unattached)
                if self.day <= a.ex_date <= self.files.following
            ]
            if strays:
                self.news.append(f"Corporate actions of unknown shares: {few(strays)}")
        self.rights(store)
        book = PriceBook.from_table(prices, series=self.rules.adjustment.price_series)
        since = self.day - LOOK_BACK
        fill_price_factors(store, book, self.rules.adjustment, ex_from=since, ex_to=self.day)
        checked = check_against_exchange(
            store, book, self.rules.adjustment, ex_from=since, ex_to=self.day
        )
        recent = store.current(ex_from=since, ex_to=self.day)
        usable = [one for ca in recent if (one := Event.from_stored(ca)).usable]
        self.judge(
            q14_factors_confirmed(checked, self.day),
            q15_factor_range(usable, self.day, self.rules.dq),
        )
        near = store.current(ex_from=since, ex_to=self.day + LOOK_AHEAD, status="pending_review")
        if near:
            self.news.append(f"Corporate actions to decide on: {self.cases(near)}")

        def explains(record: CaRecord) -> bool:
            small = record.ca_type in DIVIDEND_TYPES and (record.price_factor or 1) > SMALL
            return record.factor_status != "rejected" and not small

        today = (ca.record for ca in recent if ca.record.ex_date == self.day)
        return {record.security_id for record in today if explains(record)}

    def rights(self, store: CorporateActionStore) -> None:
        """NSE names a rights issue by the premium on the face value of the share, and that is in
        the bundle since 2023 only. Then the ones from before get their terms and factors."""
        if self.values is None:
            return
        sizes: dict[int, SizeRow] = by_security(
            self.values.rows, self.index, self.day, series_order=self.order
        )
        old = dict[dt.date, list[int]]()
        for ca in store.current(status="pending_review"):
            record, size = ca.record, sizes.get(ca.record.security_id)
            waits = record.ca_type is CaType.RIGHTS and not record.rights_price
            if not waits or size is None:
                continue
            others = (one.record for one in store.current(record.security_id))
            if done := with_face_value(record, size.face_value, self.day, others):
                store.revise(ca.ca_id, done)
                old.setdefault(record.ex_date, []).append(record.security_id)
        if not old or self.parent is None:
            return
        rows = self.reader.load(
            EQ_EOD.name,
            self.parent.release_id,
            start=min(old) - LOOK_BACK,
            end=max(old),
            columns=BAR_COLUMNS,
            where=pc.field("security_id").isin([i for ids in old.values() for i in ids]),
        )
        config = self.rules.adjustment
        book = PriceBook.from_table(rows, series=config.price_series)
        for day in old:
            fill_price_factors(store, book, config, ex_from=day, ex_to=day)
            check_against_exchange(store, book, config, ex_from=day, ex_to=day)

    def cases(self, actions: Iterable[StoredCa]) -> str:
        return few(
            f"{self.name(ca.record.security_id)} {ca.record.ca_type.value} {ca.record.ex_date}"
            f" (no. {ca.ca_id})"
            for ca in sorted(actions, key=lambda ca: ca.record.ex_date)
        )

    def levels(self) -> pa.Table:
        """The prices of each index are in the bundle. The file that comes at night has the rest
        about it, and a few more indices."""
        indices = self.rules.indices
        early = self.read(BUNDLE, parse_index_levels, " index levels")
        late = self.read(LEVELS, parse_index_closes)
        if early is None and late is None:
            missing = self.files.missing
            names = (name for name in (BUNDLE, *LEVEL_FILES) if name in missing)
            why = "; ".join(f"{name}: {missing[name]}" for name in names)
            raise EveningError(f"no levels of the indices: {why}")
        prices, more = (by_index(file.rows, indices) if file else {} for file in (early, late))
        for code in prices.keys() & more.keys():
            row = prices[code]
            prices[code] = more.pop(code)._replace(
                open=row.open, high=row.high, low=row.low, close=row.close
            )
        found = {*prices, *more}
        self.judge(q23_index_levels(found, indices.names, indices.needed, self.day))
        return pa.concat_tables(
            index_eod_table(rows, self.origin(source))
            for source, rows in ((BUNDLE, prices), (LEVELS, more))
            if rows
        )

    def sizes(self, traded: Mapping[int, str]) -> pa.Table | None:
        """``eq_size`` of the session, with names and face values on the way."""
        if self.values is None:
            return None

        def rows[R: Any](found: Iterable[R]) -> dict[int, R]:
            return by_security(found, self.index, self.day, series_order=self.order)

        sizes: dict[int, SizeRow] = rows(self.values.rows)
        self.keep(Attr.NAME, {i: r.name for i, r in sizes.items()}, BUNDLE, complete=False)
        faces = {i: f"{r.face_value.normalize():f}" for i, r in sizes.items()}
        self.keep(Attr.FACE_VALUE, faces, BUNDLE, complete=False)
        self.judge(q24_sizes(sizes, traded, self.day, self.rules.dq.eq_size))
        hits = self.read(BUNDLE, parse_band_hits, " band hits")
        sides = None
        if hits is not None:
            sides = {side: rows(r for r in hits.rows if r.side == side) for side in ("HIGH", "LOW")}
        return eq_size_table(sizes, sides, self.origin(BUNDLE))

    def derivatives(self) -> pa.Table | None:
        """``fo_eod`` of the session, or nothing of the file when a check fails."""
        _, source = self.rules.formats(self.day)
        udiff = self.rules.sources.formats.fo_udiff
        parsed = self.read(
            source.value, lambda content, day: parse_fo_bhavcopy(content, day, source, udiff)
        )
        if parsed is None:
            return None
        symbols = {row.underlying_symbol for row in parsed.rows}
        found = {name: self.index.lookup(Attr.NSE_SYMBOL, name, self.day) for name in symbols}
        stocks = {name: security_id for name, security_id in found.items() if security_id}
        try:
            with self.conn.transaction():
                contracts = FoContractMaster(self.conn).ingest_day("NSE", self.day, parsed.rows)
                fo = fo_eod_table(
                    parsed.rows,
                    contracts.contract_ids,
                    source_format=source,
                    underlying_security_ids=stocks,
                    **self.origin(source.value)._asdict(),
                )
                self.judge(*check_fo_session(fo, self.earlier(FO_EOD, 1), self.day, self.rules.dq))
                self.gate(FO_EOD.name)
                futures = {r.underlying_symbol for r in parsed.rows if not r.is_option}
                eligible = {stocks[name]: "1" for name in futures & stocks.keys()}
                self.keep(Attr.FO_ELIGIBLE, eligible, source.value)
                return fo
        except BTError as error:
            self.files.missing[source.value] = f"not taken: {error}"
            return None

    def lists(self) -> None:
        """What holds in the next session: price band, surveillance, ban."""
        bands = self.read(BANDS, parse_price_bands)
        if bands is not None:
            rows = by_security(bands.rows, self.index, self.day, series_order=self.order)
            values = {i: "NONE" if r.band is None else str(r.band) for i, r in rows.items()}
            self.keep(Attr.PRICE_BAND, values, BANDS)
        stages = self.read(STAGES, parse_surveillance)
        if stages is not None:
            flags = by_security(stages.rows, self.index, self.day, series_order=self.order)
            for attr, name in (
                (Attr.LISTING_STATUS, "status"),
                (Attr.SURV_GSM, "gsm"),
                (Attr.SURV_ASM_LT, "asm_long"),
                (Attr.SURV_ASM_ST, "asm_short"),
                (Attr.SURV_ESM, "esm"),
            ):
                stage = {i: getattr(row, name) for i, row in flags.items()}
                self.keep(attr, {i: str(v) for i, v in stage.items() if v is not None}, STAGES)
        banned = self.files.read(BAN, parse_fo_ban)
        if banned is not None:
            ids = (self.index.lookup(Attr.NSE_SYMBOL, name, self.day) for name in banned)
            self.keep(Attr.FO_BAN, {i: "1" for i in ids if i is not None}, BAN)

    def members(self) -> None:
        """Sectors, and who is in the index the universe is made of."""
        for source in (SECTORS, MEMBERS):
            listed = self.read(source, parse_index_members)
            if listed is None:
                continue
            rows = {}
            unknown = []
            for row in listed.rows:
                security_id = self.index.lookup(Attr.ISIN, row.isin or "", self.day)
                security_id = security_id or self.index.lookup(
                    Attr.NSE_SYMBOL, row.symbol, self.day
                )
                if security_id is None:
                    unknown.append(row.symbol)
                else:
                    rows[security_id] = row
            sectors = {i: row.industry for i, row in rows.items()}
            self.keep(Attr.SECTOR, sectors, source, complete=False)
            if source == MEMBERS:
                self.index_members(rows.keys(), unknown)

    def index_members(self, ids: Collection[int], unknown: list[str]) -> None:
        # In a demerger the index holds a stand-in for the new company until it is listed.
        dummies = [name for name in unknown if name.startswith("DUMMY")]
        target = self.rules.indices.target_count[UNIVERSE]
        breaks = [CountBreak(self.day, len(ids), len(dummies))] if len(ids) != target else []
        check = q16_member_count(UNIVERSE, breaks, 1, self.day)
        self.judge(replace(check, note=f"not known: {few(unknown)}" if unknown else None))
        try:
            self.gate("index_membership")
        except DqBlocked as error:
            self.files.missing[MEMBERS] = f"not taken: {error}"
            return
        store = IndexMembershipStore(self.conn)
        fact = self.fact(MEMBERS)
        history = follow(
            UNIVERSE,
            store.intervals(UNIVERSE),
            ids,
            self.day,
            known_at=fact["published_at"],
            source_doc_id=fact["source_doc_id"],
        )
        store.replace(UNIVERSE, history)

    def run(self) -> list[tuple[DatasetSpec, pa.Table]]:
        self.values = self.read(BUNDLE, parse_market_cap, " market values")
        eq, traded = self.shares()
        tables = [(EQ_EOD, eq), (INDEX_EOD, self.levels())]
        for spec, table in ((EQ_SIZE, self.sizes(traded)), (FO_EOD, self.derivatives())):
            if table is not None:
                tables.append((spec, table))
        self.lists()
        self.members()
        late = gaps(self.files, self.rules, self.now)
        missing = [{"feed": name, "problem": why} for name, why in late.items()]
        feeds = len(self.files.found.keys() | late.keys())
        self.judge(result("Q20", "all", self.day, Severity.WARN, missing, feeds))
        blocking = [found for found in self.report.blocking if found.dataset not in SPARE]
        if blocking:
            raise DqBlocked(blocking)
        return tables


def new_release(
    conn: Connection, lake_root: Path, kind: str, code_sha: str, parent: Release | None, notes: str
) -> ReleaseBuilder:
    """A release of everything the transaction has written so far. The database dates the
    reference data, so it dates the release too."""
    row = conn.execute("SELECT clock_timestamp()").fetchone()
    assert row is not None
    catalog = PgReleaseCatalog(conn)
    return ReleaseBuilder(lake_root, catalog, kind, code_sha, parent, notes, FixedClock(row[0]))


def alone(conn: Connection, at: str = "bt.release") -> bool:
    """Whether nobody else is ``at`` it (default: publishes); holds that until the connection
    is closed."""
    return conn.execute("SELECT pg_try_advisory_lock(hashtext(%s))", [at]).fetchone() == (True,)


def take(
    conn: Connection,
    files: Files,
    rules: Rules,
    lake_root: Path,
    *,
    now: dt.datetime,
    code_sha: str,
    accepted: Mapping[str, str] | None = None,
) -> Taken:
    """Publish the session of ``files`` and commit. ``accepted`` are the checks that do not
    block this time, by id, with the reason; it is kept with their results, and holds when the
    session is taken again and the check finds the same. The caller is ``alone``."""
    work = _Session(conn, files, rules, lake_root, now, accepted or {})
    try:
        tables = work.run()
    except DqBlocked:
        conn.rollback()
        DqStore(conn).write(work.report, run_at=now)
        conn.commit()
        raise
    notes = f"NSE {files.session}"
    with new_release(conn, lake_root, "daily", code_sha, work.parent, notes) as builder:
        published = [
            (spec, publish(builder, spec, table, reader=work.reader, whole_days=True))
            for spec, table in tables
        ]

        def save(release: Release) -> None:
            log = RevisionLog(conn)
            for spec, done in published:
                log.write(spec, done.revisions, release_id=release.release_id, logged_at=now)
            DqStore(conn).write(work.report, run_at=now, release_id=release.release_id)
            conn.commit()

        # A new release even if no row is new: it dates the reference data that readers see.
        release = builder.commit(save)
    return Taken(
        files.session,
        release,
        {spec.name: table.num_rows for spec, table in tables},
        {
            spec.name: done.changed + (0 if spec.name in AT_NIGHT else done.added)
            for spec, done in published
            if files.session <= (last_session(work.parent) or dt.date.min)
        },
        work.news,
        work.report,
        gaps(files, rules, now),
    )
