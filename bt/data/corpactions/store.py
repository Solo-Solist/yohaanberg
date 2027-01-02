"""``ref.corporate_action``: versioned store and the manual override table (P1-09).

A corporate action keeps one ``ca_id`` for life. Every change writes a new version and
closes the system period of the one before; nothing is updated in place, so a past run can
be reproduced.

Reading "as of":

- ``system_ts`` picks what this database held then (versions written by that time);
- ``knowledge_ts`` picks what the market knew then (``published_at`` at or before it).

Of the versions passing both, the highest version of each action is returned. A revision
published later (an ex-date moved by the exchange) therefore does not hide the original
announcement from an earlier ``knowledge_ts``; a data correction keeps the ``published_at``
of the version it corrects and replaces it for every ``knowledge_ts`` since.

The caller owns the transaction.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from typing import Any

import psycopg

from bt.common.errors import BTError
from bt.data.corpactions.subject import CaType

USABLE_STATUSES = ("auto", "verified", "manual_override")  # spec 02 s6.4
HELD_STATUSES = ("manual_override", "rejected")  # a feed never overwrites these


class CorporateActionError(BTError):
    """A corporate-action store rule was violated."""


@dataclass(frozen=True, slots=True)
class CaRecord:
    """Everything of one version except its identity and system period."""

    security_id: int
    ca_type: CaType
    ex_date: dt.date
    factor_status: str
    exchange: str
    published_at: dt.datetime
    published_basis: str
    record_date: dt.date | None = None
    ratio_new: Decimal | None = None
    ratio_old: Decimal | None = None
    fv_old: Decimal | None = None
    fv_new: Decimal | None = None
    cash_per_share: Decimal | None = None
    rights_price: Decimal | None = None
    child_security_id: int | None = None
    child_ratio: Decimal | None = None
    price_factor: Decimal | None = None
    share_factor: Decimal | None = None
    factor_method: str | None = None
    raw_subject: str | None = None
    note: str | None = None
    source_doc_id: int | None = None

    @property
    def key(self) -> tuple[int, CaType, dt.date]:
        return (self.security_id, self.ca_type, self.ex_date)

    @property
    def lacks_amount(self) -> bool:
        """A dividend, and nobody has said yet how much."""
        dividend = self.ca_type in (CaType.DIVIDEND, CaType.SPECIAL_DIVIDEND)
        return dividend and self.cash_per_share is None and self.price_factor is None

    def terms(self) -> tuple[Decimal | None, ...]:
        """The economic terms: what two sources must agree on."""
        return tuple(
            None if value is None else value.normalize()
            for value in (
                _reduced(self.ratio_new, self.ratio_old),
                self.fv_old,
                self.fv_new,
                self.cash_per_share,
                self.rights_price,
            )
        )


def _reduced(new: Decimal | None, old: Decimal | None) -> Decimal | None:
    """A ratio as one number, so that 2:2 and 1:1 compare equal."""
    if new is None or old is None or old == 0:
        return None
    return (new / old).quantize(Decimal("1E-12"))


@dataclass(frozen=True, slots=True)
class StoredCa:
    ca_id: int
    version: int
    record: CaRecord
    recorded_at: dt.datetime  # start of this version's system period
    superseded_at: dt.datetime | None


@dataclass(frozen=True, slots=True)
class Override:
    """An analyst's assertion about one action. ``None`` keeps the feed's value."""

    security_id: int
    ca_type: CaType
    ex_date: dt.date
    reason: str
    entered_by: str
    new_ex_date: dt.date | None = None
    record_date: dt.date | None = None
    ratio_new: Decimal | None = None
    ratio_old: Decimal | None = None
    fv_old: Decimal | None = None
    fv_new: Decimal | None = None
    cash_per_share: Decimal | None = None
    rights_price: Decimal | None = None
    child_security_id: int | None = None
    child_ratio: Decimal | None = None
    price_factor: Decimal | None = None
    share_factor: Decimal | None = None
    factor_method: str | None = None
    published_at: dt.datetime | None = None
    reject: bool = False


_FIELDS = (
    "security_id", "ca_type", "ex_date", "record_date", "ratio_new", "ratio_old", "fv_old",
    "fv_new", "cash_per_share", "rights_price", "child_security_id", "child_ratio",
    "price_factor", "share_factor", "factor_method", "factor_status", "raw_subject", "exchange",
    "published_at", "published_basis", "note", "source_doc_id",
)  # fmt: skip
_COLUMNS = "ca_id, version, lower(sys_period), upper(sys_period), " + ", ".join(_FIELDS)
_SELECT = f"SELECT {_COLUMNS} FROM ref.corporate_action"  # noqa: S608 - fixed column list
_OVERRIDE_FIELDS = (
    "new_ex_date", "record_date", "ratio_new", "ratio_old", "fv_old", "fv_new",
    "cash_per_share", "rights_price", "child_security_id", "child_ratio", "price_factor",
    "share_factor", "factor_method", "published_at", "reject",
)  # fmt: skip
_COPIED = (
    "record_date", "ratio_new", "ratio_old", "fv_old", "fv_new", "cash_per_share",
    "rights_price", "child_security_id", "child_ratio", "price_factor", "share_factor",
    "factor_method",
)  # fmt: skip


def _stored(row: Sequence[Any]) -> StoredCa:
    values = dict(zip(_FIELDS, row[4:], strict=True))
    values["ca_type"] = CaType(values["ca_type"])
    return StoredCa(row[0], row[1], CaRecord(**values), row[2], row[3])


class CorporateActionStore:
    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    def _now(self) -> dt.datetime:
        # clock_timestamp(): two versions written in one transaction need distinct times.
        row = self._conn.execute("SELECT clock_timestamp()").fetchone()
        if row is None:  # pragma: no cover
            raise CorporateActionError("no clock")
        stamp: dt.datetime = row[0]
        return stamp

    def _write(self, ca_id: int, version: int, record: CaRecord, stamp: dt.datetime) -> StoredCa:
        values = asdict(record)
        values["ca_type"] = record.ca_type.value
        placeholders = ", ".join(["%s"] * len(_FIELDS))
        self._conn.execute(
            f"INSERT INTO ref.corporate_action (ca_id, version, sys_period, {', '.join(_FIELDS)}) "  # noqa: S608 - fixed column list
            f"VALUES (%s, %s, tstzrange(%s, NULL), {placeholders})",
            (ca_id, version, stamp, *(values[name] for name in _FIELDS)),
        )
        return StoredCa(ca_id, version, record, stamp, None)

    # -- writes ---------------------------------------------------------------------

    def insert(self, record: CaRecord) -> StoredCa:
        """A new action, version 1."""
        with self._conn.transaction():
            row = self._conn.execute("SELECT nextval('ref.corporate_action_ca_id_seq')").fetchone()
            if row is None:  # pragma: no cover
                raise CorporateActionError("no ca_id")
            try:
                return self._write(int(row[0]), 1, record, self._now())
            except psycopg.errors.UniqueViolation:
                raise CorporateActionError(
                    f"a live action already exists for {record.key}; revise it instead"
                ) from None

    def revise(self, ca_id: int, record: CaRecord) -> StoredCa:
        """Supersede the current version of ``ca_id`` with ``record``."""
        with self._conn.transaction():
            current = self._conn.execute(
                "SELECT version, security_id FROM ref.corporate_action "
                "WHERE ca_id = %s AND upper_inf(sys_period) FOR UPDATE",
                (ca_id,),
            ).fetchone()
            if current is None:
                raise CorporateActionError(f"no current version of corporate action {ca_id}")
            if current[1] != record.security_id:
                raise CorporateActionError(
                    f"corporate action {ca_id} belongs to security {current[1]}"
                )
            stamp = self._now()
            self._conn.execute(
                "UPDATE ref.corporate_action SET sys_period = tstzrange(lower(sys_period), %s) "
                "WHERE ca_id = %s AND upper_inf(sys_period)",
                (stamp, ca_id),
            )
            try:
                return self._write(ca_id, int(current[0]) + 1, record, stamp)
            except psycopg.errors.UniqueViolation:
                raise CorporateActionError(
                    f"another live action already holds {record.key}"
                ) from None

    # -- reads ----------------------------------------------------------------------

    def current(
        self,
        security_id: int | None = None,
        *,
        ex_from: dt.date | None = None,
        ex_to: dt.date | None = None,
        status: str | None = None,
    ) -> list[StoredCa]:
        rows = self._conn.execute(
            _SELECT + " WHERE upper_inf(sys_period) "
            "AND (%(sid)s::bigint IS NULL OR security_id = %(sid)s) "
            "AND (%(lo)s::date IS NULL OR ex_date >= %(lo)s) "
            "AND (%(hi)s::date IS NULL OR ex_date <= %(hi)s) "
            "AND (%(status)s::text IS NULL OR factor_status = %(status)s) "
            "ORDER BY security_id, ex_date, ca_type, ca_id",
            {"sid": security_id, "lo": ex_from, "hi": ex_to, "status": status},
        ).fetchall()
        return [_stored(row) for row in rows]

    def get(self, ca_id: int) -> StoredCa:
        rows = self._conn.execute(
            _SELECT + " WHERE ca_id = %s AND upper_inf(sys_period)", (ca_id,)
        ).fetchall()
        if not rows:
            raise CorporateActionError(f"no current version of corporate action {ca_id}")
        return _stored(rows[0])

    def history(self, ca_id: int) -> list[StoredCa]:
        rows = self._conn.execute(
            _SELECT + " WHERE ca_id = %s ORDER BY version", (ca_id,)
        ).fetchall()
        return [_stored(row) for row in rows]

    def as_of(
        self,
        security_id: int | None = None,
        *,
        system_ts: dt.datetime | None = None,
        knowledge_ts: dt.datetime | None = None,
        usable_only: bool = False,
    ) -> list[StoredCa]:
        """One version per action, as this database and the market stood (module docstring)."""
        rows = self._conn.execute(
            f"SELECT * FROM (SELECT DISTINCT ON (ca_id) {_COLUMNS} "  # noqa: S608 - fixed column list
            "FROM ref.corporate_action "
            "WHERE lower(sys_period) <= coalesce(%(s)s, clock_timestamp()) "
            "AND published_at <= coalesce(%(k)s, clock_timestamp()) "
            "AND (%(sid)s::bigint IS NULL OR security_id = %(sid)s) "
            "ORDER BY ca_id, version DESC) latest "
            "ORDER BY security_id, ex_date, ca_type, ca_id",
            {"s": system_ts, "k": knowledge_ts, "sid": security_id},
        ).fetchall()
        found = [_stored(row) for row in rows]
        if usable_only:
            found = [ca for ca in found if ca.record.factor_status in USABLE_STATUSES]
        return found

    # -- overrides ------------------------------------------------------------------

    def add_override(self, override: Override) -> int:
        """Record an analyst's assertion, replacing an earlier one for the same action."""
        if not override.reason.strip() or not override.entered_by.strip():
            raise CorporateActionError("an override needs a reason and an author")
        values = asdict(override)
        values["ca_type"] = override.ca_type.value
        names = ("security_id", "ca_type", "ex_date", "reason", "entered_by", *_OVERRIDE_FIELDS)
        with self._conn.transaction():
            self._conn.execute(
                "UPDATE ref.corporate_action_override SET active = false "
                "WHERE security_id = %s AND ca_type = %s AND ex_date = %s AND active",
                (override.security_id, override.ca_type.value, override.ex_date),
            )
            row = self._conn.execute(
                f"INSERT INTO ref.corporate_action_override ({', '.join(names)}) "  # noqa: S608 - fixed column list
                f"VALUES ({', '.join(['%s'] * len(names))}) RETURNING override_id",
                tuple(values[name] for name in names),
            ).fetchone()
        if row is None:  # pragma: no cover
            raise CorporateActionError("override not stored")
        return int(row[0])

    def active_overrides(self) -> list[Override]:
        names = ("security_id", "ca_type", "ex_date", "reason", "entered_by", *_OVERRIDE_FIELDS)
        rows = self._conn.execute(
            f"SELECT {', '.join(names)} FROM ref.corporate_action_override "  # noqa: S608 - fixed column list
            "WHERE active ORDER BY override_id"
        ).fetchall()
        out: list[Override] = []
        for row in rows:
            values = dict(zip(names, row, strict=True))
            values["ca_type"] = CaType(values["ca_type"])
            out.append(Override(**values))
        return out

    def apply_override(self, override: Override, *, now: dt.datetime) -> StoredCa:
        """Write the override as a new version of the action, or as a new action.

        ``now`` is used as ``published_at`` only for an action no feed ever reported and
        for which the analyst gave no publication time.
        """
        live = [
            ca
            for ca in self.current(
                override.security_id, ex_from=override.ex_date, ex_to=override.ex_date
            )
            if ca.record.ca_type is override.ca_type
        ]
        status = "rejected" if override.reject else "manual_override"
        note = f"override by {override.entered_by}: {override.reason}"
        changes: dict[str, Any] = {
            name: getattr(override, name) for name in _COPIED if getattr(override, name) is not None
        }
        if override.price_factor is not None and override.factor_method is None:
            changes["factor_method"] = "MANUAL"
        if override.new_ex_date is not None:
            changes["ex_date"] = override.new_ex_date
        if override.published_at is not None:
            changes.update(published_at=override.published_at, published_basis="MANUAL")
        if not live:
            if override.reject:
                raise CorporateActionError(
                    f"nothing to reject for {(override.security_id, override.ca_type)} "
                    f"on {override.ex_date}"
                )
            base = CaRecord(
                security_id=override.security_id,
                ca_type=override.ca_type,
                ex_date=override.ex_date,
                factor_status=status,
                exchange="BOTH",
                published_at=now,
                published_basis="MANUAL",
            )
            return self.insert(replace(base, note=note, **changes))
        current = live[0]
        return self.revise(
            current.ca_id, replace(current.record, factor_status=status, note=note, **changes)
        )
