"""Rule Q20: has each feed arrived when it should have, and which data is stale.

Two kinds of feed (``config/dq.yaml``):

- a session feed arrives once after each trading session. For the latest session that
  should have arrived by ``now``, it is ON_TIME, DUE (not here yet, before the deadline),
  STALE (deadline passed) or ESCALATE (escalation time passed).
- a poll feed is asked on a schedule. It is STALE when the last successful poll is older
  than its maximum age, measured inside its active hours only.

A STALE or ESCALATE feed means the newest data of that kind must not be taken for current.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from bt.common.calendars import TradingCalendar
from bt.common.timeutil import IST, ist_date, to_ist
from bt.data.quality.config import Freshness, PollFeed, SessionFeed, clock
from bt.data.quality.result import CheckResult, Severity, result


class FeedState(StrEnum):
    ON_TIME = "ON_TIME"
    DUE = "DUE"
    LATE = "LATE"  # arrived, after the deadline
    STALE = "STALE"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True, slots=True)
class FeedStatus:
    feed: str
    state: FeedState
    business_date: dt.date | None  # the session judged, for a session feed
    deadline: dt.datetime | None
    arrived_at: dt.datetime | None

    @property
    def stale(self) -> bool:
        return self.state in (FeedState.STALE, FeedState.ESCALATE)


def _at(day: dt.date, text: str) -> dt.datetime:
    return dt.datetime.combine(day, clock(text), tzinfo=IST)


def session_times(
    rule: SessionFeed, session: dt.date
) -> tuple[dt.datetime, dt.datetime, dt.datetime]:
    """``(expected, sla, escalate)`` for the feed of ``session``."""
    day = session + dt.timedelta(days=rule.next_day)
    later = day + dt.timedelta(days=rule.escalate_next_day)
    return _at(day, rule.expected), _at(day, rule.sla), _at(later, rule.escalate)


def session_feed_status(
    feed: str,
    rule: SessionFeed,
    calendar: TradingCalendar,
    now: dt.datetime,
    arrivals: Mapping[dt.date, dt.datetime],
) -> FeedStatus:
    """State of the feed for the latest session whose file is expected by ``now``.

    ``arrivals`` maps a session to the time its data was published to a release.
    """
    session = calendar.session_on_or_before(ist_date(now))
    if now < session_times(rule, session)[0]:
        session = calendar.previous_session(session)  # the file is not expected yet
    _, sla, escalate = session_times(rule, session)
    arrived = arrivals.get(session)
    if arrived is not None:
        state = FeedState.ON_TIME if arrived <= sla else FeedState.LATE
    elif now >= escalate:
        state = FeedState.ESCALATE
    elif now >= sla:
        state = FeedState.STALE
    else:
        state = FeedState.DUE
    return FeedStatus(feed, state, session, sla, arrived)


def _active_minutes(rule: PollFeed, start: dt.datetime, end: dt.datetime) -> float:
    """Minutes between two instants that fall inside the feed's active hours (IST)."""
    start, end = to_ist(start), to_ist(end)
    total = 0.0
    day = start.date()
    while day <= end.date():
        opens = _at(day, rule.active_from)
        closes = _at(day, rule.active_to)
        low, high = max(start, opens), min(end, closes)
        if high > low:
            total += (high - low).total_seconds() / 60
        day += dt.timedelta(days=1)
    return total


def poll_feed_status(
    feed: str, rule: PollFeed, now: dt.datetime, last_success: dt.datetime | None
) -> FeedStatus:
    """A feed never polled successfully is STALE."""
    if last_success is None:
        return FeedStatus(feed, FeedState.STALE, None, None, None)
    age = _active_minutes(rule, last_success, now)
    state = FeedState.STALE if age > rule.max_age_minutes else FeedState.ON_TIME
    return FeedStatus(feed, state, None, None, last_success)


def freshness(
    config: Freshness,
    calendar: TradingCalendar,
    now: dt.datetime,
    *,
    session_arrivals: Mapping[str, Mapping[dt.date, dt.datetime]],
    poll_successes: Mapping[str, dt.datetime | None],
) -> list[FeedStatus]:
    """The status of every configured feed. A feed with no entry has never arrived."""
    statuses = [
        session_feed_status(feed, rule, calendar, now, session_arrivals.get(feed, {}))
        for feed, rule in sorted(config.session.items())
    ]
    statuses += [
        poll_feed_status(feed, rule, now, poll_successes.get(feed))
        for feed, rule in sorted(config.poll.items())
    ]
    return statuses


def stale_feeds(statuses: list[FeedStatus]) -> list[str]:
    return [s.feed for s in statuses if s.stale]


def q20_freshness(statuses: list[FeedStatus], now: dt.datetime) -> CheckResult:
    """One result over all feeds: fails for each feed that is stale or arrived late."""
    bad = [
        {
            "feed": s.feed,
            "state": s.state.value,
            "business_date": s.business_date,
            "deadline": s.deadline,
            "arrived_at": s.arrived_at,
            "page": s.state is FeedState.ESCALATE,
        }
        for s in statuses
        if s.state in (FeedState.STALE, FeedState.ESCALATE, FeedState.LATE)
    ]
    return result("Q20", "all", ist_date(now), Severity.WARN, bad, len(statuses))
