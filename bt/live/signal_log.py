"""The one way to write ``live.signal_log`` (spec 11 s4.2; ticket P4-02)."""

from __future__ import annotations

import datetime as dt
import functools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from uuid import UUID

from psycopg.types.json import Jsonb

from bt.common.timeutil import to_utc
from bt.live.chain import Connection

SIGNAL_LOG = "live.signal_log"
_dumps = functools.partial(json.dumps, allow_nan=False)


@dataclass(frozen=True)
class Signal:
    """One number of one strategy for one name, as it was known at ``as_of``."""

    as_of: dt.datetime
    strategy_id: str
    strategy_version: str
    code_git_sha: str
    data_snapshot_id: str  # release of the lake
    symbol: str
    signal_name: str
    value: float | None = None
    target_weight: float | None = None
    security_id: int | None = None
    feature_refs: Sequence[str] = ()
    payload: Mapping[str, object] = field(default_factory=dict)


def append_signals(conn: Connection, run_id: UUID, signals: Sequence[Signal]) -> None:
    """All of them or none, in the transaction of the caller. Other writers wait until it
    ends, so commit soon."""
    rows = [{**vars(signal), "as_of": to_utc(signal.as_of).isoformat()} for signal in signals]
    conn.execute("SELECT live.append_signals(%s, %s)", (run_id, Jsonb(rows, dumps=_dumps)))
