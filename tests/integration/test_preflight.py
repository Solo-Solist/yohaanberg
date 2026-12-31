"""The check at 05:30 (P4-13): one message with everything that is wrong. A morning on which all
is well is in tests/integration/test_trading_days.py."""

from __future__ import annotations

import datetime as dt
import shutil
from types import SimpleNamespace

import psycopg
import pytest

from bt.common.settings import Settings
from bt.common.timeutil import FixedClock
from bt.jobs import preflight
from bt.live import schedule
from bt.live.notifier import Alert, Severity
from tests.integration.test_alarms import TOMORROW, begin
from tests.integration.test_executions import at, clock, own
from tests.integration.test_terminal_paper import BOOK, plan_for

pytestmark = pytest.mark.integration
__all__ = ["own"]
EARLY = clock(5, 30, day=TOMORROW)


@pytest.fixture(autouse=True)
def machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(total=100, free=50))
    monkeypatch.setattr(shutil, "which", lambda _: None)


def check(dsn: str, now: dt.datetime = EARLY) -> tuple[int, Alert]:
    sent: list[Alert] = []
    settings = Settings(
        _env_file=None, env="test", postgres_dsn=at(dsn, now), telegram_bot_token="1:x",
        telegram_chat_id="7", telegram_dry_run=False,
    )  # fmt: skip
    code = preflight.main([], settings, lambda alert, _: sent.append(alert), FixedClock(now))
    (alert,) = sent
    return code, alert


def test_before_there_is_a_book(own: str, capsys: pytest.CaptureFixture[str]) -> None:
    code, alert = check(own)
    assert (code, alert.key, alert.severity) == (1, "preflight", Severity.P2)
    assert alert.title == "Before the day: 3 to look at"
    lines = [
        "Schedule: never (python -m bt.jobs.schedule, all the time; it starts everything else)",
        "Data of the day: never (python -m bt.jobs.evening, after 19:00)",
        "Copy of the night: never (docker compose logs backup; docs/recovery.md)",
    ]
    assert alert.body.splitlines() == lines
    assert capsys.readouterr().out.splitlines()[-3:] == lines


def test_what_is_wrong_with_each_book(own: str) -> None:
    begin(own)
    monday = clock(20, day=dt.date(2026, 6, 1))
    with psycopg.connect(at(own, monday)) as conn:
        plan_for(conn, monday, {})
        schedule.alive(conn, EARLY)
    code, alert = check(own)
    assert (code, alert.title) == (1, "Before the day: 8 to look at")
    names = [line.partition(" (")[0] for line in alert.body.splitlines()]
    assert names == [
        "E1: Watch: never",
        "E1: Comparison with the broker: never",
        "E1: Value of the day: never",
        "Data of the day: never",
        "Heads of the logs stored: never",
        "Copy of the night: never",
        "E1: Kite on this machine: not found",
        f"{BOOK}: Targets: for Tue 2 Jun, Mon 1 Jun 20:00",
    ]
