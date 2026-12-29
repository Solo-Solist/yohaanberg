"""Adjust on read: corporate actions as the store knew them, applied to raw prices (P1-10).

The store picks the version of each action that was known at ``knowledge_ts`` (and held
by this database at ``system_ts``); the engine then applies those with an ex-date up to
``as_of``. Loading the current versions instead would lose an action whose ex-date was
revised after ``knowledge_ts``.
"""

from __future__ import annotations

import datetime as dt

import pyarrow as pa

from bt.data.adjust.engine import Event, Mode, adjust_table
from bt.data.corpactions.store import CorporateActionStore
from bt.data.store.release import Release, ReleaseBuilder


def events_as_of(
    store: CorporateActionStore,
    *,
    knowledge_ts: dt.datetime | None = None,
    system_ts: dt.datetime | None = None,
    security_id: int | None = None,
) -> list[Event]:
    """Usable actions as of the two times; ``None`` means now."""
    stored = store.as_of(
        security_id, system_ts=system_ts, knowledge_ts=knowledge_ts, usable_only=True
    )
    return [Event.from_stored(s) for s in stored]


def events_for_release(
    store: CorporateActionStore,
    release: Release | ReleaseBuilder,
    *,
    knowledge_ts: dt.datetime | None = None,
) -> list[Event]:
    """Usable actions as this database held them at the release's cutoff (spec 02 s10).

    Pass the builder while a release is being made and the release afterwards: both give
    the same rows, which is what makes its derived files recomputable.
    """
    cutoff = release.cutoff if isinstance(release, ReleaseBuilder) else release.created_at
    return events_as_of(store, knowledge_ts=knowledge_ts, system_ts=cutoff)


def adjusted_eq_eod(
    eq_eod: pa.Table,
    store: CorporateActionStore,
    *,
    as_of: dt.date,
    knowledge_ts: dt.datetime,
    mode: Mode,
    system_ts: dt.datetime | None = None,
) -> pa.Table:
    """Raw ``eq_eod`` rows adjusted as of ``as_of`` with what was known at ``knowledge_ts``."""
    events = events_as_of(store, knowledge_ts=knowledge_ts, system_ts=system_ts)
    return adjust_table(eq_eod, events, as_of=as_of, knowledge_ts=knowledge_ts, mode=mode)
