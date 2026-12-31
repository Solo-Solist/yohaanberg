"""A data release together with the reference data of its moment (ticket P4-03).

The prices are files that never change. Who a security is, the members of an index and the
corporate actions are in the database, which keeps what it believed at every earlier time.
They are read as they stood when the release was made, so that a release gives the same data
on any later day.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from bt.data.adjust.engine import Event
from bt.data.corpactions.store import CorporateActionStore
from bt.data.evening import UNIVERSE, Rules, last_session
from bt.data.master.identifiers import Attr
from bt.data.master.index_membership_store import IndexMembershipStore
from bt.data.master.security_master import SecurityMaster
from bt.data.portal import DataPortal
from bt.data.store.publish import EQ_SIZE, INDEX_EOD
from bt.data.store.release import LakeReader, Release, ReleaseError
from bt.live.chain import Connection

ATTRS = (
    Attr.NSE_SYMBOL,
    Attr.SECTOR,
    Attr.FO_ELIGIBLE,
    Attr.PRICE_BAND,
    Attr.SURV_GSM,
    Attr.SURV_ASM_LT,
    Attr.SURV_ASM_ST,
    Attr.SURV_ESM,
)
_CHOICE = (Attr.SECTOR, Attr.FO_ELIGIBLE)  # what makes a share one to choose from


def open_portal(
    conn: Connection,
    lake_root: Path,
    rules: Rules,
    release: Release,
    sessions: int,
    held: Collection[int] = (),
) -> DataPortal:
    """The last ``sessions`` of the release: shares with a sector or a future, what was ever in
    the index, and what is ``held``."""
    last, then = last_session(release), release.created_at
    if last is None:
        raise ReleaseError(f"release {release.release_id} holds no session")
    members = IndexMembershipStore(conn).intervals(UNIVERSE, system_ts=then)
    facts = SecurityMaster(conn).rows_as_of(ATTRS, system_ts=then)
    ids = {fact.security_id for fact in facts if fact.attr in _CHOICE}
    ids |= {one.security_id for one in members if not one.is_dummy}
    # Also those that wait for a decision: a view has to know that a price is in doubt.
    actions = CorporateActionStore(conn).as_of(system_ts=then)
    return DataPortal.from_release(
        LakeReader(lake_root),
        release.release_id,
        calendar=rules.calendar,
        config=rules.portal,
        adjustment=rules.adjustment,
        start=rules.calendar.shift(last, 1 - sessions),
        events=[Event.from_stored(one) for one in actions],
        memberships={UNIVERSE: members},
        daily=(EQ_SIZE.name, INDEX_EOD.name),
        facts=facts,
        security_ids={*ids, *held},
    )
