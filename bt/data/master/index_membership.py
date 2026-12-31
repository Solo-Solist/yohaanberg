"""Historical index membership rebuilt from change events (spec 02 s6.6; P1-12).

The exchange publishes today's constituents and, in press releases, every change. Walking
back from a known list ("the seed") and undoing each change gives the list on any earlier
day; changes after the seed are applied forward.

- An interval is ``[start, end)``: ``start`` is the first session as a member, ``end`` the
  first session no longer a member.
- ``announced_at`` and ``exit_announced_at`` are when the entry and the exit were made
  public. Announcement-effect research uses those; replication uses the interval.
- Members already present at the horizon have ``entry_observed = False``: they were
  members on the horizon date, and nothing is claimed about when they entered.
- A demerger's dummy constituent is an ordinary interval with ``is_dummy = True``; the
  index then has one member more than its target (Nifty 50 had 51 from 2023-07-20 until
  Jio Financial left on 2023-09-07).

A change that does not fit (including a security that is already in, excluding one that is
not) is an error, never skipped: a silent skip would shift every earlier list.
"""

from __future__ import annotations

import bisect
import datetime as dt
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, model_validator

from bt.common.config import ConfigModel, PositiveInt, load_yaml_model
from bt.common.errors import BTError

SOURCES = ("SEED", "PRESS_RELEASE", "MANUAL", "PROXY")


class MembershipError(BTError):
    """Change events and the seed list contradict each other."""


class IndicesConfig(ConfigModel):
    target_count: dict[str, PositiveInt]
    default_announcement_time_ist: dt.time
    replication_tolerance_bps: Annotated[float, Field(gt=0)]
    names: dict[str, tuple[str, ...]]
    needed: tuple[str, ...]

    @model_validator(mode="after")
    def _one_code_per_name(self) -> Self:
        names = [name.upper() for names in self.names.values() for name in names]
        twice = {name for name in names if names.count(name) > 1}
        if twice:
            raise ValueError(f"names of two indices: {sorted(twice)}")
        if unnamed := set(self.needed) - self.names.keys():
            raise ValueError(f"needed, but without a name: {sorted(unnamed)}")
        return self

    def code_of(self, name: str) -> str | None:
        """The index behind a name of the daily file, old names included."""
        wanted = name.upper()
        for code, names in self.names.items():
            if wanted in (known.upper() for known in names):
                return code
        return None


def load_indices(config_dir: Path) -> IndicesConfig:
    return load_yaml_model(config_dir / "indices.yaml", IndicesConfig)


@dataclass(frozen=True, slots=True)
class Change:
    """One announcement's effect on one index, with securities already identified."""

    index_code: str
    effective_date: dt.date  # first session with the new composition
    announced_at: dt.datetime | None
    included: tuple[int, ...] = ()
    excluded: tuple[int, ...] = ()
    dummies: frozenset[int] = frozenset()  # included ids that are dummy constituents
    source: str = "PRESS_RELEASE"
    source_doc_id: int | None = None


@dataclass(frozen=True, slots=True)
class Interval:
    index_code: str
    security_id: int
    start: dt.date
    end: dt.date | None  # exclusive; None while still a member
    entry_observed: bool
    announced_at: dt.datetime | None
    exit_announced_at: dt.datetime | None = None
    is_dummy: bool = False
    source: str = "PRESS_RELEASE"
    source_doc_id: int | None = None

    def covers(self, day: dt.date) -> bool:
        return self.start <= day and (self.end is None or day < self.end)


def _check(change: Change, index_code: str) -> None:
    if change.index_code != index_code:
        raise MembershipError(f"change for {change.index_code} given to {index_code}")
    both = set(change.included) & set(change.excluded)
    if both:
        raise MembershipError(
            f"{index_code} {change.effective_date}: {sorted(both)} both included and excluded"
        )
    if len(set(change.included)) != len(change.included) or len(set(change.excluded)) != len(
        change.excluded
    ):
        raise MembershipError(f"{index_code} {change.effective_date}: a security is listed twice")
    if not change.dummies <= set(change.included):
        raise MembershipError(f"{index_code} {change.effective_date}: dummy that is not included")
    if change.source not in SOURCES:
        raise MembershipError(f"unknown source {change.source!r}")


def rebuild(
    index_code: str,
    seed_date: dt.date,
    seed_members: Collection[int],
    changes: Iterable[Change],
    *,
    horizon: dt.date,
) -> list[Interval]:
    """Membership intervals from ``horizon`` on.

    ``seed_members`` is the list in force on ``seed_date``. Changes effective on or before
    the seed date are undone walking back to ``horizon``; later ones are applied forward.
    """
    ordered = sorted(changes, key=lambda c: c.effective_date)
    for change in ordered:
        _check(change, index_code)
        if change.effective_date < horizon:
            raise MembershipError(
                f"{index_code}: change effective {change.effective_date} is before the "
                f"horizon {horizon}"
            )
    if seed_date < horizon:
        raise MembershipError(f"{index_code}: seed {seed_date} is before the horizon {horizon}")

    done: list[Interval] = []
    # Walking back: for every current member, when and how its present stay ends.
    ending: dict[int, tuple[dt.date | None, dt.datetime | None]] = dict.fromkeys(
        seed_members, (None, None)
    )
    if len(ending) != len(seed_members):
        raise MembershipError(f"{index_code}: a security is listed twice in the seed")
    open_now: dict[int, Interval] = {}
    for change in reversed([c for c in ordered if c.effective_date <= seed_date]):
        where = f"{index_code} {change.effective_date}"
        for security_id in change.included:
            if security_id not in ending:
                raise MembershipError(
                    f"{where}: {security_id} was included but is not a member afterwards"
                )
            end, exit_announced = ending.pop(security_id)
            interval = Interval(
                index_code=index_code,
                security_id=security_id,
                start=change.effective_date,
                end=end,
                entry_observed=True,
                announced_at=change.announced_at,
                exit_announced_at=exit_announced,
                is_dummy=security_id in change.dummies,
                source=change.source,
                source_doc_id=change.source_doc_id,
            )
            if end is None:
                open_now[security_id] = interval
            else:
                done.append(interval)
        for security_id in change.excluded:
            if security_id in ending:
                raise MembershipError(
                    f"{where}: {security_id} was excluded but is a member afterwards"
                )
            ending[security_id] = (change.effective_date, change.announced_at)
    for security_id, (end, exit_announced) in ending.items():
        interval = Interval(
            index_code=index_code,
            security_id=security_id,
            start=horizon,
            end=end,
            entry_observed=False,
            announced_at=None,
            exit_announced_at=exit_announced,
            source="SEED",
        )
        if end is None:
            open_now[security_id] = interval
        else:
            done.append(interval)

    for change in (c for c in ordered if c.effective_date > seed_date):
        where = f"{index_code} {change.effective_date}"
        for security_id in change.excluded:
            if security_id not in open_now:
                raise MembershipError(f"{where}: {security_id} was excluded but is not a member")
            done.append(
                replace(
                    open_now.pop(security_id),
                    end=change.effective_date,
                    exit_announced_at=change.announced_at,
                )
            )
        for security_id in change.included:
            if security_id in open_now:
                raise MembershipError(f"{where}: {security_id} was included but is a member")
            open_now[security_id] = Interval(
                index_code=index_code,
                security_id=security_id,
                start=change.effective_date,
                end=None,
                entry_observed=True,
                announced_at=change.announced_at,
                is_dummy=security_id in change.dummies,
                source=change.source,
                source_doc_id=change.source_doc_id,
            )
    done.extend(open_now.values())
    return sorted(done, key=lambda i: (i.security_id, i.start))


def follow(
    index_code: str,
    intervals: Iterable[Interval],
    members: Collection[int],
    day: dt.date,
    *,
    known_at: dt.datetime,
    source_doc_id: int | None = None,
) -> list[Interval]:
    """The history after the list of ``day``, taken day by day: who is new on the list enters
    on ``day``, who is gone leaves. The members of the very first list were there before.
    Taking a day again replaces what an earlier list of that day said."""
    out: list[Interval] = []
    for interval in intervals:
        if interval.start == day and interval.source == "SEED":
            continue
        if interval.end == day and interval.security_id in members:
            interval = replace(interval, end=None, exit_announced_at=None)
        elif interval.covers(day) and interval.security_id not in members:
            interval = replace(interval, end=day, exit_announced_at=known_at)
        out.append(interval)
    first = not out
    for security_id in sorted(set(members) - {i.security_id for i in out if i.covers(day)}):
        out.append(
            Interval(
                index_code,
                security_id,
                start=day,
                end=None,
                entry_observed=not first,
                announced_at=None if first else known_at,
                source="SEED",
                source_doc_id=source_doc_id,
            )
        )
    return out


def members_on(intervals: Iterable[Interval], day: dt.date) -> list[Interval]:
    return sorted((i for i in intervals if i.covers(day)), key=lambda i: i.security_id)


@dataclass(frozen=True, slots=True)
class CountBreak:
    day: dt.date
    members: int  # without dummies
    dummies: int


def count_breaks(
    intervals: Sequence[Interval], sessions: Sequence[dt.date], target: int
) -> list[CountBreak]:
    """Sessions on which the index does not have ``target`` real members (rule Q16)."""
    if not intervals:
        return [CountBreak(day, 0, 0) for day in sessions]
    first = min(i.start for i in intervals)
    deltas: dict[dt.date, list[int]] = defaultdict(lambda: [0, 0])
    for interval in intervals:
        slot = 1 if interval.is_dummy else 0
        deltas[interval.start][slot] += 1
        if interval.end is not None:
            deltas[interval.end][slot] -= 1
    change_days = sorted(deltas)
    running: list[tuple[int, int]] = []
    members = dummies = 0
    for day in change_days:
        members += deltas[day][0]
        dummies += deltas[day][1]
        running.append((members, dummies))
    breaks: list[CountBreak] = []
    for session in sessions:
        if session < first:
            continue  # before the rebuilt history starts
        at = bisect.bisect_right(change_days, session) - 1
        members, dummies = running[at]
        if members != target:
            breaks.append(CountBreak(session, members, dummies))
    return breaks


@dataclass(frozen=True, slots=True)
class Residual:
    day: dt.date
    replicated: float | None  # None when a member lacks a return or a weight
    official: float
    missing: tuple[int, ...] = ()

    @property
    def bps(self) -> float | None:
        return None if self.replicated is None else (self.replicated - self.official) * 1e4


def replication_residuals(
    intervals: Sequence[Interval],
    sessions: Sequence[dt.date],
    *,
    returns: Mapping[tuple[int, dt.date], float],
    weights: Mapping[tuple[int, dt.date], float],
    official: Mapping[dt.date, float],
) -> list[Residual]:
    """Index return rebuilt from its members against the official one (rule Q17).

    ``weights[(security, day)]`` is the member's weight basis going into ``day`` (its
    free-float market value at the previous close). A dummy constituent needs a weight
    and, having a constant price, a return of zero. A day on which any member lacks a
    return or a weight is reported with ``replicated = None`` instead of a partial sum.
    """
    out: list[Residual] = []
    for day in sessions:
        if day not in official:
            continue
        members = members_on(intervals, day)
        missing = tuple(
            m.security_id
            for m in members
            if (m.security_id, day) not in weights
            or (not m.is_dummy and (m.security_id, day) not in returns)
        )
        total = 0.0 if missing else sum(weights[(m.security_id, day)] for m in members)
        if missing or total <= 0:
            out.append(Residual(day, None, official[day], missing))
            continue
        replicated = (
            sum(
                weights[(m.security_id, day)] * returns.get((m.security_id, day), 0.0)
                for m in members
            )
            / total
        )
        out.append(Residual(day, replicated, official[day]))
    return out


def breaches(residuals: Iterable[Residual], tolerance_bps: float) -> list[Residual]:
    """Days to investigate for a missing change: residual above the tolerance, or unknown."""
    return [r for r in residuals if r.bps is None or abs(r.bps) > tolerance_bps]
