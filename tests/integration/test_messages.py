"""Messages that a job says only once (P4-13): each goes out, however late."""

from __future__ import annotations

import datetime as dt

import psycopg
import pytest

from bt.live.messages import say_once
from bt.live.notifier import Alert, Outcome, Severity
from tests.integration.test_executions import clock, own

pytestmark = pytest.mark.integration
__all__ = ["own"]


def test_what_does_not_go_out_is_kept_for_the_job_that_said_it(own: str) -> None:
    sent: list[Alert] = []
    lost: set[str] = set()

    def out(alert: Alert) -> Outcome:
        sent.append(alert)
        return Outcome.FAILED if alert.title in lost else Outcome.SENT

    def say(source: str, now: dt.datetime, *alerts: Alert) -> list[tuple[str, str, str]]:
        sent.clear()
        with psycopg.connect(own) as conn:
            say_once(conn, now, source, out, *alerts)
            conn.rollback()
        return [(alert.severity, alert.title, alert.body) for alert in sent]

    old, new = (Alert("k", severity, title, "text", "a") for severity, title in
                ((Severity.P1, "old"), (Severity.P2, "new")))  # fmt: skip
    other = Alert("l", Severity.P3, "other", "text", "a")
    lost |= {"old", "new"}
    assert say("a", clock(9), old, other) == [("P1", "old", "text"), ("P3", "other", "text")]
    assert say("b", clock(10)) == []
    late = "text\nFrom Tue 02 Jun 09:00, when it could not be sent."
    assert say("a", clock(10)) == [("P1", "old", late)]
    # what is said now under the same key takes its place
    assert say("a", clock(11), new) == [("P2", "new", "text")]
    assert say("a", clock(12), other)[0][1:] == ("new", late.replace("09:00", "11:00"))
    lost.clear()
    assert [title for _, title, _ in say("a", clock(13))] == ["new"]
    assert say("a", clock(14)) == []

    def stopped(alert: Alert) -> Outcome:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt), psycopg.connect(own) as conn:
        say_once(conn, clock(15), "a", stopped, new)
    assert [title for _, title, _ in say("a", clock(16))] == ["new"]
