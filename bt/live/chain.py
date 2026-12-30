"""Append-only, hash-chained logs (spec 11 D11 and s4.2; ticket P4-02).

The database chains every row to the one before it and refuses changes (migration 0010).
``verify_chain`` works the hashes out again with code of its own. ``check_anchors``
compares the log with heads that were stored outside the database: only they show that
the end of a log was cut off, or that all of it was written anew.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from bt.common.hashing import canonical_json
from bt.data.store.raw import BlobBackend

Connection = psycopg.Connection[tuple[Any, ...]]

# Every append-only log of the database.
LOGS = (
    "live.signal_log",
    "live.paper_nav_daily",
    "live.paper_decisions",
    "live.ticket_sheets",
    "live.fills",
    "live.overrides",
    "live.recon_runs",
    "live.money",
    "live.nav_daily",
    "live.alarms",
    "live.plans",
)

_ROWS = """
SELECT seq, prev_hash, row_hash, (to_jsonb(log) - '{{seq,prev_hash,row_hash}}'::text[])::text
  FROM {} AS log WHERE seq >= %s ORDER BY seq
"""


def _number(value: Decimal) -> str:
    sign, figures, exponent = value.as_tuple()
    if not isinstance(exponent, int):
        raise ValueError(f"{value} has no JSON form")
    digits = "".join(map(str, figures)).lstrip("0")
    if not digits:
        return "0"
    n = len(digits) + exponent  # digits before the decimal point
    digits = digits.rstrip("0")
    if len(digits) <= n <= 21:
        text = digits.ljust(n, "0")
    elif 0 < n <= 21:
        text = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        text = f"0.{'0' * -n}{digits}"
    else:
        text = f"{digits[0]}{'.' if len(digits) > 1 else ''}{digits[1:]}e{n - 1:+d}"
    return "-" * sign + text


def canonical(value: object) -> str:
    """JSON as in RFC 8785 (JCS). Numbers are ``int`` or ``Decimal`` and keep every digit."""
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: item[0].encode("utf-16-be"))
        return "{" + ",".join(f"{canonical(k)}:{canonical(v)}" for k, v in items) + "}"
    if isinstance(value, list):
        return "[" + ",".join(map(canonical, value)) + "]"
    if value is None or isinstance(value, bool | str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int | Decimal):
        return _number(Decimal(value))
    raise TypeError(f"no canonical form for {type(value).__name__}")


# ------------------------------------------------------------------------------ the chain


@dataclass(frozen=True)
class Break:
    seq: int
    problem: str


@dataclass(frozen=True)
class Chain:
    log: str
    rows: int
    head: tuple[int, bytes] | None  # seq and hash of the last row
    breaks: tuple[Break, ...]


def _table(log: str) -> sql.Identifier:
    return sql.Identifier(*log.split("."))


def verify_chain(conn: Connection, log: str, first: int = 1) -> Chain:
    """Every row from ``first`` on: numbers without a gap, each row linked to the one
    before it, and its content as it was when its hash was made."""
    breaks: list[Break] = []
    expected, count = first, 0
    previous = hashlib.sha256(log.encode()).digest()
    head: tuple[int, bytes] | None = None
    with conn.transaction(), conn.cursor(name="chain") as rows:
        # the text of times and floats must be what it was in the trigger
        conn.execute("SET LOCAL timezone = 'UTC'")
        conn.execute("SET LOCAL extra_float_digits = 1")
        if first > 1:
            query = sql.SQL("SELECT row_hash FROM {} WHERE seq = %s").format(_table(log))
            before = conn.execute(query, (first - 1,)).fetchone()
            previous = before[0] if before else b""
        rows.execute(sql.SQL(_ROWS).format(_table(log)), (first,))
        for seq, prev_hash, row_hash, body in rows:
            if seq != expected:
                breaks.append(Break(expected, f"rows {expected} to {seq - 1} are missing"))
            if prev_hash != previous:
                breaks.append(Break(seq, "does not follow from the row before it"))
            text = canonical(json.loads(body, parse_float=Decimal))
            if hashlib.sha256(prev_hash + text.encode()).digest() != row_hash:
                breaks.append(Break(seq, "is not what was written"))
            head, previous, expected, count = (seq, row_hash), row_hash, seq + 1, count + 1
    return Chain(log, count, head, tuple(breaks))


# --------------------------------------------------------------- heads outside the database


@dataclass(frozen=True)
class Anchor:
    """The head of a log at the end of a day."""

    log: str
    date: dt.date
    last_seq: int
    last_row_hash: str

    @property
    def key(self) -> str:
        return f"{self.log}/{self.date}-{self.last_seq}-{self.last_row_hash[:12]}.json"


def write_anchor(stores: Iterable[BlobBackend], anchor: Anchor) -> None:
    """To every store; one that has it already keeps what it has."""
    for store in stores:
        store.write_new(anchor.key, canonical_json(asdict(anchor)))


def read_anchors(root: Path, log: str) -> list[Anchor]:
    found = (json.loads(path.read_bytes()) for path in sorted((root / log).glob("*.json")))
    return [Anchor(**{**item, "date": dt.date.fromisoformat(item["date"])}) for item in found]


def check_anchors(conn: Connection, log: str, anchors: Iterable[Anchor]) -> tuple[Break, ...]:
    """The rows that were the head of the log on an earlier day must still be there."""
    anchors = list(anchors)
    query = sql.SQL("SELECT seq, row_hash FROM {} WHERE seq = ANY(%s)").format(_table(log))
    known: dict[int, bytes] = dict(
        conn.execute(query, ([anchor.last_seq for anchor in anchors],)).fetchall()
    )
    return tuple(
        Break(anchor.last_seq, f"is not the head that was stored on {anchor.date}")
        for anchor in anchors
        if known.get(anchor.last_seq) != bytes.fromhex(anchor.last_row_hash)
    )
