"""The security master filled from the files of each session (spec 02 s4; ticket P4-03).

``register`` reads a session's bhavcopy before its rows are attached:

- An ISIN somebody holds is that security. Another symbol or series than the one on record
  is a change from this session on.
- An ISIN nobody holds continues a line of shares when only its serial number is new
  (``INE237A01028``, then ``INE237A01036``) and the old number, traded until a few days
  ago, is gone from the file: a split or a consolidation. Otherwise it is a new security.
- A symbol belongs to shares and to the units of funds and trusts. Bonds, preference shares
  and warrants trade under the symbol of their company, in a series of their own. They are
  known by their ISIN alone.
- A row without an ISIN creates nothing: it attaches by symbol and series or not at all. A
  row whose number is not an ISIN stays unattached.
- A file without any ISIN, as NSE's first ones, names shares and fund units by their symbol.
  The ISIN of such a security is the one that the first file after it has for the symbol, and
  says whether it is a share or a unit. Bonds are left out: nothing tells them apart.

``keep`` takes one daily list (sectors, price bands, stages of surveillance) into dated
attributes, ``by_security`` finds the row of each security in such a list.

Sessions are taken in order. A fact of today ends the one before it, so an older file read
later would end facts that are newer than itself.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, NamedTuple, Protocol

from bt.data.master.identifiers import (
    ATTACH_ATTRS,
    ISIN_LINE,
    Attr,
    IdentifierIndex,
    is_valid_isin,
    isin_issuer_code,
)
from bt.data.master.security_master import SecurityMaster, SecurityMasterError
from bt.data.parsers.cm_bhavcopy import EqEodRow, ParseResult

# A new ISIN continues an old one, or a symbol without any, that was last traded at most this
# many days ago. After a longer break the shares may be new ones, issued under a scheme:
# another security.
MAX_BREAK_DAYS = 10
OWNS_SYMBOL = frozenset({"EQUITY", "ETF", "REIT", "INVIT", "MF"})

# https://www.nseindia.in/static/market-data/legend-of-series
_SHARES = ("EQ", "BE", "BZ", "SM", "ST", "SZ")  # and fund units and rights entitlements
_UNITS = {"RR": "REIT", "RT": "REIT", "IV": "INVIT", "ID": "INVIT", "MF": "MF", "ME": "MF"}
_BY_LETTER = {
    "P": "PREF", "O": "PREF", "Q": "PREF", "F": "PREF",
    "W": "OTHER", "K": "OTHER",  # warrants
    "E": "OTHER", "X": "OTHER",  # partly paid shares
}  # fmt: skip
_BY_SYMBOL = {**dict.fromkeys(_SHARES, "EQUITY"), **_UNITS}  # in a file without ISINs
# Block deals, buybacks and same-day settlement: more trades in a security of another series.
_SIDE = frozenset({"BL", "BO", "T0"})


def asset_class(isin: str, series: str) -> str:
    """Shares and fund units by their ISIN, the rest by the series they trade in."""
    if isin.startswith("INE") and isin[7:ISIN_LINE] == "01":
        return "EQUITY"
    if series in _UNITS:
        return _UNITS[series]
    if isin.startswith("INF"):
        return "ETF"
    return "OTHER" if series in _SHARES else _BY_LETTER.get(series[0], "DEBT")


class Change(NamedTuple):
    kind: Literal["NEW", "ISIN", "SYMBOL", "SERIES", "SYMBOL_LOST"]
    security_id: int
    asset_class: str
    before: str | None
    after: str | None


def register(
    master: SecurityMaster,
    bhavcopy: ParseResult,
    *,
    series_order: Sequence[str],
    published_at: dt.datetime,
    source_doc_id: int | None = None,
) -> list[Change]:
    """Bring the master up to the session of ``bhavcopy``; every row with an ISIN attaches
    afterwards, and of a file without them every share. ``series_order`` are the series of
    shares, the main one first."""
    session = bhavcopy.trade_date
    securities = master.securities()
    latest = max((last for _, last in securities.values() if last), default=None)
    if latest is not None and session < latest:
        raise SecurityMasterError(f"{session} comes after {latest}: take the sessions in order")
    held = master.rows_as_of(ATTACH_ATTRS)
    index = IdentifierIndex(held)
    ranks = {name: i for i, name in enumerate(series_order)}

    def rank(series: str) -> int:
        return ranks.get(series, len(ranks) + (series in _SIDE))

    main: dict[str, EqEodRow] = {}  # the main row of each ISIN, main series first
    ordered = sorted(bhavcopy.rows, key=lambda r: (rank(r.series), -r.turnover_inr))
    for row in ordered:
        if row.isin and is_valid_isin(row.isin):
            main.setdefault(row.isin, row)
    since = session - dt.timedelta(days=MAX_BREAK_DAYS)
    gone = {
        fact.value[:ISIN_LINE]: fact
        for fact in held
        if fact.attr == Attr.ISIN
        and fact.period.contains(session)
        and fact.value not in main
        and (securities[fact.security_id][1] or dt.date.min) >= since
    }
    changes: list[Change] = []

    def note(attr: Attr, security_id: int, value: str) -> None:
        master.set_attr(
            security_id,
            attr,
            value,
            valid_from=session,
            published_at=published_at,
            source_doc_id=source_doc_id,
        )

    def new(kind: str, row: EqEodRow, issuer: int | None = None) -> int:
        security_id = master.create_security(
            asset_class=kind,
            issuer_id=issuer,
            first_trade_date=None if latest is None else session,
        )
        securities[security_id] = (kind, None)
        changes.append(Change("NEW", security_id, kind, None, f"{row.symbol} {row.series}"))
        return security_id

    nameless = {sid for sid, (_, last) in securities.items() if last is not None and last >= since}
    nameless -= {fact.security_id for fact in held if fact.attr == Attr.ISIN}
    ids: dict[str, int] = {}
    for isin, row in main.items():
        known = index.lookup(Attr.ISIN, isin, session)
        kind = asset_class(isin, row.series)
        old = gone.get(isin[:ISIN_LINE]) if known is None and kind == "EQUITY" else None
        if known is not None:
            ids[isin] = known
            continue
        if old is not None:
            ids[isin] = old.security_id
            changes.append(Change("ISIN", old.security_id, kind, old.value, isin))
        else:
            by_name = index.lookup(Attr.NSE_SYMBOL, row.symbol, session)
            issuer = _issuer(master, isin)
            if kind in OWNS_SYMBOL and by_name in nameless:
                ids[isin] = by_name
                nameless.remove(by_name)
                master.identify(by_name, asset_class=kind, issuer_id=issuer)
                securities[by_name] = (kind, session)
            else:
                ids[isin] = new(kind, row, issuer)
        note(Attr.ISIN, ids[isin], isin)

    owners: dict[str, tuple[int, EqEodRow]] = {}
    for isin, row in main.items():
        if securities[ids[isin]][0] in OWNS_SYMBOL:
            owners.setdefault(row.symbol, (ids[isin], row))
    for row in () if bhavcopy.has_isins else ordered:
        if row.series in _BY_SYMBOL and row.symbol not in owners:
            known = index.lookup(Attr.NSE_SYMBOL, row.symbol, session)
            if known is None:
                known = new(_BY_SYMBOL[row.series], row)
            owners[row.symbol] = (known, row)
    master.traded([*ids.values(), *(security_id for security_id, _ in owners.values())], session)
    before = {
        security_id: index.value_of(security_id, Attr.NSE_SYMBOL, session)
        for security_id, _ in owners.values()
    }
    moved = {name: sid for name, (sid, _) in owners.items() if before[sid] != name}
    movers = set(moved.values())
    # Every old name is given up before a new one is taken: names can pass on in one day.
    for name, security_id in moved.items():
        holder = index.lookup(Attr.NSE_SYMBOL, name, session)
        if holder is not None and holder not in movers:
            master.end_attr(holder, Attr.NSE_SYMBOL, valid_to=session)
            changes.append(Change("SYMBOL_LOST", holder, securities[holder][0], name, None))
        if before[security_id] is not None:
            master.end_attr(security_id, Attr.NSE_SYMBOL, valid_to=session)
    for name, security_id in moved.items():
        note(Attr.NSE_SYMBOL, security_id, name)
        if before[security_id] is not None:
            kind = securities[security_id][0]
            changes.append(Change("SYMBOL", security_id, kind, before[security_id], name))
    for security_id, row in owners.values():
        series = index.value_of(security_id, Attr.NSE_SERIES, session)
        # A day with nothing but block deals says nothing about the series of the share.
        if row.series == series or row.series in _SIDE:
            continue
        note(Attr.NSE_SERIES, security_id, row.series)
        if series is not None:
            kind = securities[security_id][0]
            changes.append(Change("SERIES", security_id, kind, series, row.series))
    return changes


def _issuer(master: SecurityMaster, isin: str) -> int | None:
    """The company or fund house behind an ISIN; governments have none."""
    code = isin_issuer_code(isin) if isin[:3] in ("INE", "IN9", "INF") else None
    if code is None:
        return None
    known = master.issuers_with_code(code)
    return known[0] if known else master.create_issuer(isin_issuer_code=code)


class ListRow(Protocol):
    @property
    def symbol(self) -> str: ...

    @property
    def series(self) -> str: ...


def by_security[R: ListRow](
    rows: Iterable[R], index: IdentifierIndex, day: dt.date, *, series_order: Sequence[str]
) -> dict[int, R]:
    """The row of each security in a list by symbol and series. When the list knows the
    share under another series than the master (a move shows in the lists before the first
    trade), the first of ``series_order`` counts."""
    ranks = {name: i for i, name in enumerate(series_order)}
    found: dict[int, tuple[int, R]] = {}
    for row in rows:
        security_id = index.lookup(Attr.NSE_SYMBOL, row.symbol, day)
        if security_id is None:
            continue
        on_record = row.series == index.value_of(security_id, Attr.NSE_SERIES, day)
        rank = -1 if on_record else ranks.get(row.series)
        if rank is not None and (security_id not in found or rank < found[security_id][0]):
            found[security_id] = (rank, row)
    return {security_id: row for security_id, (_, row) in found.items()}


def keep(
    master: SecurityMaster,
    attr: Attr,
    wanted: Mapping[int, str],
    day: dt.date,
    *,
    published_at: dt.datetime,
    source_doc_id: int | None = None,
    complete: bool = True,
) -> int:
    """From ``day`` on ``attr`` is what ``wanted`` says; returns how many values changed.
    A security that is not in the list has no value any more, unless the list is not
    ``complete``: then it keeps the last one."""
    rows = master.rows_as_of([attr])
    latest = max((row.period.start for row in rows), default=day)
    if day < latest:
        raise SecurityMasterError(f"{attr}: {day} comes after {latest}: take the days in order")
    held = {row.security_id: row.value for row in rows if row.period.contains(day)}
    news = {sid: value for sid, value in wanted.items() if held.get(sid) != value}
    ended = held.keys() - wanted.keys() if complete else set()
    for security_id, value in sorted(news.items()):
        master.set_attr(
            security_id,
            attr,
            value,
            valid_from=day,
            published_at=published_at,
            source_doc_id=source_doc_id,
        )
    for security_id in sorted(ended):
        master.end_attr(security_id, attr, valid_to=day)
    return len(news) + len(ended)
