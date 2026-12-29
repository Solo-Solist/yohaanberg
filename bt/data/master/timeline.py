"""Pure valid-time arithmetic for bitemporal attribute rows (spec 02 s5.1; P1-03).

A period is ``[start, end)`` on calendar dates; ``end=None`` means open-ended. The
functions here decide which current rows to close and which rows to insert when a new
fact arrives. They touch no database, so every rule is unit-tested.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from bt.common.errors import BTError
from bt.common.timeutil import ensure_aware


class TimelineError(BTError, ValueError):
    """A period or fact is malformed."""


@dataclass(frozen=True, slots=True, order=True)
class Period:
    start: dt.date
    end: dt.date | None = None  # exclusive; None = open-ended

    def __post_init__(self) -> None:
        if self.end is not None and self.end <= self.start:
            raise TimelineError(f"empty or inverted period: [{self.start}, {self.end})")

    def contains(self, day: dt.date) -> bool:
        return self.start <= day and (self.end is None or day < self.end)

    def overlaps(self, other: Period) -> bool:
        return (other.end is None or self.start < other.end) and (
            self.end is None or other.start < self.end
        )

    def covers(self, other: Period) -> bool:
        return self.start <= other.start and (
            self.end is None or (other.end is not None and other.end <= self.end)
        )

    def minus(self, other: Period) -> list[Period]:
        """The parts of ``self`` outside ``other`` (zero, one or two periods)."""
        if not self.overlaps(other):
            return [self]
        parts: list[Period] = []
        if self.start < other.start:
            parts.append(Period(self.start, other.start))
        if other.end is not None and (self.end is None or other.end < self.end):
            parts.append(Period(other.end, self.end))
        return parts


@dataclass(frozen=True, slots=True)
class AttrRow:
    """One row of ``ref.security_attr`` in the current system-time belief."""

    security_id: int
    attr: str
    value: str
    period: Period
    published_at: dt.datetime
    source_doc_id: int | None = None

    def __post_init__(self) -> None:
        ensure_aware(self.published_at)
        if not self.value:
            raise TimelineError(f"{self.attr}: empty value")


@dataclass(frozen=True, slots=True)
class Plan:
    close: tuple[AttrRow, ...]  # current rows whose sys_period ends now
    insert: tuple[AttrRow, ...]  # rows that start a new sys_period now

    @property
    def is_noop(self) -> bool:
        return not self.close and not self.insert


def plan_assertion(current: list[AttrRow], fact: AttrRow) -> Plan:
    """Rows to close and insert so that ``fact`` holds over its whole period.

    ``current`` holds the open-system-time rows of the same ``(security_id, attr)``.

    - Where a current row already says the same value, nothing changes: the earlier
      ``published_at`` is kept, so knowledge-time queries still see when it was first known.
    - Where a current row says something else, it is closed and its parts outside the new
      period are re-inserted unchanged.
    - The new fact is inserted only over the sub-periods no same-valued row covers.
    """
    for row in current:
        if (row.security_id, row.attr) != (fact.security_id, fact.attr):
            raise TimelineError("plan_assertion needs rows of one (security_id, attr)")
    overlapping = [r for r in current if r.period.overlaps(fact.period)]
    close: list[AttrRow] = []
    insert: list[AttrRow] = []
    uncovered = [fact.period]
    for row in sorted(overlapping, key=lambda r: r.period):
        if row.value == fact.value:
            uncovered = [piece for part in uncovered for piece in part.minus(row.period)]
            continue
        close.append(row)
        insert.extend(
            AttrRow(row.security_id, row.attr, row.value, rest, row.published_at, row.source_doc_id)
            for rest in row.period.minus(fact.period)
        )
    insert.extend(
        AttrRow(
            fact.security_id, fact.attr, fact.value, piece, fact.published_at, fact.source_doc_id
        )
        for piece in uncovered
    )
    return Plan(tuple(close), tuple(sorted(insert, key=lambda r: r.period)))


def plan_end(current: list[AttrRow], end: dt.date) -> Plan:
    """Rows to close and insert so that no value holds on or after ``end``."""
    close: list[AttrRow] = []
    insert: list[AttrRow] = []
    for row in sorted(current, key=lambda r: r.period):
        if row.period.end is not None and row.period.end <= end:
            continue
        close.append(row)
        if row.period.start < end:
            insert.append(
                AttrRow(
                    row.security_id,
                    row.attr,
                    row.value,
                    Period(row.period.start, end),
                    row.published_at,
                    row.source_doc_id,
                )
            )
    return Plan(tuple(close), tuple(insert))
