from __future__ import annotations

import datetime as dt
import json

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from bt.common.settings import Settings
from bt.common.timeutil import UTC
from bt.live.notifier import (
    Alert,
    AmAlert,
    NotifierError,
    Outcome,
    Severity,
    TelegramNotifier,
    create_notifier_app,
    from_alertmanager,
    send_alert,
)

TOKEN = "0000000000:" + "T" * 35  # built at run time; not a real token


class StepClock:
    def __init__(self) -> None:
        self.t = dt.datetime(2026, 12, 8, 4, 0, tzinfo=UTC)

    def now(self) -> dt.datetime:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += dt.timedelta(seconds=seconds)


class Harness:
    def __init__(self, *, status: int = 200, fail: bool = False, dry_run: bool = False) -> None:
        self.requests: list[httpx.Request] = []
        self.slept: list[float] = []
        self.clock = StepClock()
        self.status = status
        self.fail = fail

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if self.fail:
                raise httpx.ConnectError(f"cannot reach {request.url}")
            return httpx.Response(self.status, json={"ok": self.status == 200})

        async def sleep(seconds: float) -> None:
            self.slept.append(seconds)
            self.clock.advance(seconds)

        self.notifier = TelegramNotifier(
            token=SecretStr(TOKEN),
            chat_id="-100123",
            dry_run=dry_run,
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            clock=self.clock,
            sleep=sleep,
        )


def _alert(key: str = "k1", severity: Severity = Severity.P1) -> Alert:
    return Alert(key=key, severity=severity, title="Recon mismatch", body="INFY qty differs")


async def test_send_posts_to_telegram() -> None:
    h = Harness()
    assert await h.notifier.send(_alert()) is Outcome.SENT
    (request,) = h.requests
    assert request.method == "POST"
    assert str(request.url) == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    body = json.loads(request.content)
    assert body["chat_id"] == "-100123"
    assert body["text"] == ("[P1] Recon mismatch\nINFY qty differs\nbt | 2026-12-08T09:30:00+05:30")


async def test_same_key_is_suppressed_for_five_minutes() -> None:
    h = Harness()
    assert await h.notifier.send(_alert()) is Outcome.SENT
    h.clock.advance(299)
    assert await h.notifier.send(_alert()) is Outcome.DEDUPED
    assert await h.notifier.send(_alert("other")) is Outcome.SENT
    h.clock.advance(2)
    assert await h.notifier.send(_alert()) is Outcome.SENT
    assert len(h.requests) == 3


async def test_rate_limit_is_one_message_per_second() -> None:
    h = Harness()
    for i in range(3):
        assert await h.notifier.send(_alert(f"k{i}")) is Outcome.SENT
    assert h.slept == [1.0, 1.0]
    h.clock.advance(5)
    assert await h.notifier.send(_alert("later")) is Outcome.SENT
    assert h.slept == [1.0, 1.0]


@pytest.mark.parametrize("kwargs", [{"status": 429}, {"status": 500}, {"fail": True}])
async def test_failures_are_reported_retried_and_never_leak_the_token(
    kwargs: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    from bt.common.logging import configure_logging

    configure_logging(level="DEBUG", json=True)
    h = Harness(**kwargs)  # type: ignore[arg-type]
    assert await h.notifier.send(_alert()) is Outcome.FAILED
    # A failed send is not deduped: the next occurrence tries again.
    h.status, h.fail = 200, False
    assert await h.notifier.send(_alert()) is Outcome.SENT
    out = capsys.readouterr().out
    assert "telegram_send_failed" in out
    assert TOKEN not in out
    assert "T" * 35 not in out


async def test_dry_run_never_calls_telegram(capsys: pytest.CaptureFixture[str]) -> None:
    from bt.common.logging import configure_logging

    configure_logging(level="INFO", json=True)
    h = Harness(dry_run=True)
    assert await h.notifier.send(_alert()) is Outcome.DRY_RUN
    assert await h.notifier.send(_alert()) is Outcome.DEDUPED
    assert h.requests == []
    assert "alert_dry_run" in capsys.readouterr().out


def test_live_mode_requires_token_and_chat() -> None:
    client = httpx.AsyncClient()
    cases = ((None, "-1"), (SecretStr(""), "-1"), (SecretStr(TOKEN), None), (SecretStr(TOKEN), ""))
    for token, chat in cases:
        with pytest.raises(NotifierError, match="BT_TELEGRAM_BOT_TOKEN"):
            TelegramNotifier(token=token, chat_id=chat, dry_run=False, client=client)
    TelegramNotifier(token=None, chat_id=None, dry_run=True, client=client)


def test_long_messages_are_truncated() -> None:
    text = Alert("k", Severity.P2, "t", "x" * 10_000).render(dt.datetime(2026, 1, 1, tzinfo=UTC))
    assert len(text) == 4000


def test_alertmanager_mapping() -> None:
    firing = from_alertmanager(
        AmAlert(
            status="firing",
            labels={"alertname": "ReconDiff", "severity": "p1"},
            annotations={
                "summary": "Broker and book differ",
                "description": "2 symbols",
                "action": "Stop new tickets; reconcile by hand",
            },
            fingerprint="abc",
        )
    )
    assert firing == Alert(
        key="abc:firing",
        severity=Severity.P1,
        title="Broker and book differ",
        body="2 symbols\nAction: Stop new tickets; reconcile by hand",
        source="alertmanager/ReconDiff",
    )
    resolved = from_alertmanager(
        AmAlert(status="resolved", labels={"alertname": "ReconDiff", "severity": "P2"})
    )
    assert (resolved.key, resolved.severity, resolved.title) == (
        "ReconDiff:resolved",
        Severity.P2,
        "RESOLVED: ReconDiff",
    )
    # Unknown or missing severity escalates instead of being dropped.
    assert from_alertmanager(AmAlert(status="firing", labels={"severity": "info"})).severity is (
        Severity.P1
    )


def test_http_app_end_to_end() -> None:
    h = Harness()
    settings = Settings(_env_file=None, _secrets_dir=None, env="test")  # type: ignore[call-arg]
    client = TestClient(create_notifier_app(settings, h.notifier))
    assert client.get("/health").json() == {"status": "ok", "service": "notifier", "dry_run": False}

    payload = {
        "version": "4",
        "status": "firing",
        "receiver": "bt",
        "alerts": [
            {
                "status": "firing",
                "labels": {"alertname": "A", "severity": "P2"},
                "fingerprint": "1",
            },
            {
                "status": "firing",
                "labels": {"alertname": "A", "severity": "P2"},
                "fingerprint": "1",
            },
        ],
    }
    assert client.post("/alertmanager", json=payload).json() == {"outcomes": ["sent", "deduped"]}
    assert client.post("/test", json={}).json() == {"outcomes": ["sent"]}
    assert len(h.requests) == 2
    assert json.loads(h.requests[1].content)["text"].startswith("[P3] Test alert")
    metrics = client.get("/metrics/").text
    assert 'bt_alerts_total{outcome="sent",severity="P2"}' in metrics
    assert client.post("/alertmanager", json={"alerts": [{"status": "bogus"}]}).status_code == 422


def test_default_app_is_dry_run() -> None:
    settings = Settings(_env_file=None, _secrets_dir=None, env="test")  # type: ignore[call-arg]
    client = TestClient(create_notifier_app(settings))
    assert client.get("/health").json()["dry_run"] is True
    assert client.post("/test", json={"severity": "P1"}).json() == {"outcomes": ["dry_run"]}


def test_a_batch_job_sends_one_alert(monkeypatch: pytest.MonkeyPatch) -> None:
    alert = Alert("k", Severity.P1, "Title")
    settings = Settings(_env_file=None, env="test")  # type: ignore[call-arg]
    assert send_alert(alert, settings) is Outcome.DRY_RUN
    posted: list[str] = []

    async def post(self: TelegramNotifier, text: str) -> bool:
        posted.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "_post", post)
    live = settings.model_copy(
        update={
            "telegram_dry_run": False,
            "telegram_bot_token": SecretStr("t"),
            "telegram_chat_id": "1",
        }
    )
    assert send_alert(alert, live) is Outcome.SENT
    assert posted[0].startswith("[P1] Title")
