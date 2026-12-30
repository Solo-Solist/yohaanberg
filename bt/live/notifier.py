"""Alert notifier: Alertmanager webhook in, Telegram message out (spec 11 s2.2, s4.7).

Dedupe: the same alert key is suppressed for 5 minutes. Rate limit: at most one message
per second per chat (Telegram's limit). Dry run (the default) logs the alert instead of
calling Telegram, so the stack works before a bot token exists.

The bot token is part of the Telegram URL. It is never logged: httpx's own request
logging is silenced and errors are reported by type and status code only.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import httpx2 as httpx
from fastapi import FastAPI
from prometheus_client import make_asgi_app
from pydantic import BaseModel, SecretStr

from bt.common.errors import BTError
from bt.common.logging import configure_logging, get_logger
from bt.common.metrics import ALERTS_TOTAL, set_build_info
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, format_ist

SERVICE = "notifier"
TELEGRAM_API = "https://api.telegram.org"
DEDUPE_WINDOW = dt.timedelta(minutes=5)
MIN_INTERVAL = dt.timedelta(seconds=1)
MAX_TEXT = 4000  # Telegram hard limit is 4096 characters

log = get_logger(__name__)


class NotifierError(BTError):
    """The notifier is misconfigured (for example live mode without a token)."""


class Severity(StrEnum):
    P1 = "P1"  # act now
    P2 = "P2"  # act today
    P3 = "P3"  # review


class Outcome(StrEnum):
    SENT = "sent"
    DRY_RUN = "dry_run"
    DEDUPED = "deduped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Alert:
    key: str
    severity: Severity
    title: str
    body: str = ""
    source: str = "bt"

    def render(self, now: dt.datetime) -> str:
        text = f"[{self.severity}] {self.title}"
        if self.body:
            text += f"\n{self.body}"
        text += f"\n{self.source} | {format_ist(now)}"
        return text[:MAX_TEXT]


Sleep = Callable[[float], Awaitable[None]]


@dataclass
class TelegramNotifier:
    token: SecretStr | None
    chat_id: str | None
    dry_run: bool
    client: httpx.AsyncClient
    clock: Clock = field(default_factory=SystemClock)
    sleep: Sleep = asyncio.sleep
    _last_sent: dict[str, dt.datetime] = field(default_factory=dict, init=False)
    _next_slot: dt.datetime | None = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    def __post_init__(self) -> None:
        has_token = self.token is not None and bool(self.token.get_secret_value())
        if not self.dry_run and not (has_token and self.chat_id):
            raise NotifierError(
                "live mode needs BT_TELEGRAM_BOT_TOKEN and BT_TELEGRAM_CHAT_ID; "
                "set BT_TELEGRAM_DRY_RUN=true to run without them"
            )
        # httpx2 logs full request URLs at INFO, and the URL contains the bot token.
        logging.getLogger("httpx2").setLevel(logging.WARNING)

    async def send(self, alert: Alert) -> Outcome:
        async with self._lock:
            outcome = await self._send_locked(alert)
        ALERTS_TOTAL.labels(severity=alert.severity.value, outcome=outcome.value).inc()
        return outcome

    async def _send_locked(self, alert: Alert) -> Outcome:
        now = self.clock.now()
        last = self._last_sent.get(alert.key)
        if last is not None and now - last < DEDUPE_WINDOW:
            return Outcome.DEDUPED
        self._prune(now)
        text = alert.render(now)
        if self.dry_run:
            self._last_sent[alert.key] = now
            log.info("alert_dry_run", key=alert.key, severity=alert.severity.value, text=text)
            return Outcome.DRY_RUN
        if self._next_slot is not None and now < self._next_slot:
            await self.sleep((self._next_slot - now).total_seconds())
        self._next_slot = max(now, self._next_slot or now) + MIN_INTERVAL
        if not await self._post(text):
            return Outcome.FAILED  # not recorded: the next occurrence retries
        self._last_sent[alert.key] = now
        return Outcome.SENT

    def _prune(self, now: dt.datetime) -> None:
        expired = [k for k, t in self._last_sent.items() if now - t >= DEDUPE_WINDOW]
        for key in expired:
            del self._last_sent[key]

    async def _post(self, text: str) -> bool:
        assert self.token is not None
        url = f"{TELEGRAM_API}/bot{self.token.get_secret_value()}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": text, "disable_web_page_preview": True}
        try:
            response = await self.client.post(url, json=payload, timeout=10.0)
        except httpx.HTTPError as exc:
            # str(exc) may contain the URL and therefore the token.
            log.error("telegram_send_failed", error_type=type(exc).__name__)
            return False
        if response.status_code != httpx.codes.OK:
            log.error("telegram_send_failed", status_code=response.status_code)
            return False
        return True


unsent: list[str] = []  # titles of the alerts of this process that did not go out


def send_alert(alert: Alert, settings: Settings) -> Outcome:
    """One alert from a job; logged only in a dry run. One that does not go out makes a failure
    of the job (``bt/jobs/__main__.py``), so that the schedule starts it again."""

    async def send() -> Outcome:
        async with httpx.AsyncClient() as client:
            notifier = TelegramNotifier(
                settings.telegram_bot_token,
                settings.telegram_chat_id,
                settings.telegram_dry_run,
                client,
            )
            return await notifier.send(alert)

    outcome = asyncio.run(send())
    if outcome is Outcome.FAILED:
        unsent.append(alert.title)
    return outcome


def sign_of_life(settings: Settings, *, well: bool) -> None:
    """Tell the service outside that the schedule runs, or that nobody hears of what is wrong.
    Nothing about a book goes there. In a thread, because it must not hold up a job."""
    url = settings.alive_url
    if not url:
        return

    def knock(address: str) -> None:
        try:
            httpx.get(address, timeout=10.0).raise_for_status()
        except httpx.HTTPError as error:  # its text has the address
            log.warning("nobody_outside_heard", error_type=type(error).__name__)

    address = url.get_secret_value() + ("" if well else "/fail")
    threading.Thread(target=knock, args=[address], daemon=True).start()


# ---------------------------------------------------------------- Alertmanager webhook


class AmAlert(BaseModel):
    status: Literal["firing", "resolved"]
    labels: dict[str, str] = {}
    annotations: dict[str, str] = {}
    fingerprint: str = ""


class AmWebhook(BaseModel):
    """Alertmanager webhook payload, version 4. Unknown fields are ignored."""

    version: str = "4"
    status: str = ""
    alerts: list[AmAlert]


class TestAlertRequest(BaseModel):
    severity: Severity = Severity.P3
    title: str = "Test alert"
    body: str = "Notifier path check."


class Results(BaseModel):
    outcomes: list[Outcome]


def from_alertmanager(item: AmAlert) -> Alert:
    name = item.labels.get("alertname", "unnamed")
    raw = item.labels.get("severity", "").upper()
    # An alert without a valid severity label is treated as P1 so that it is never lost.
    severity = Severity(raw) if raw in Severity.__members__ else Severity.P1
    prefix = "RESOLVED: " if item.status == "resolved" else ""
    title = prefix + item.annotations.get("summary", name)
    body_parts = []
    if item.status == "firing":  # neither of them is true any more when it is over
        body_parts = [item.annotations.get("description")]
        if action := item.annotations.get("action"):
            body_parts.append(f"Action: {action}")
    key = f"{item.fingerprint or name}:{item.status}"
    return Alert(
        key=key,
        severity=severity,
        title=title,
        body="\n".join(p for p in body_parts if p),
        source=f"alertmanager/{name}",
    )


def create_notifier_app(
    settings: Settings | None = None, notifier: TelegramNotifier | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service=SERVICE)
    set_build_info(SERVICE)
    notifier = notifier or TelegramNotifier(
        token=settings.telegram_bot_token,
        chat_id=settings.telegram_chat_id,
        dry_run=settings.telegram_dry_run,
        client=httpx.AsyncClient(),
    )
    app = FastAPI(title="BharatTerminal notifier", docs_url=None, redoc_url=None)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "service": SERVICE, "dry_run": notifier.dry_run}

    @app.post("/alertmanager")
    async def alertmanager(payload: AmWebhook) -> Results:
        return Results(outcomes=[await notifier.send(from_alertmanager(a)) for a in payload.alerts])

    @app.post("/test")
    async def test_alert(request: TestAlertRequest) -> Results:
        """Send one alert end to end (P0-08 acceptance: 'test alert reaches Telegram')."""
        now = notifier.clock.now()
        alert = Alert(
            key=f"test:{now.isoformat()}",
            severity=request.severity,
            title=request.title,
            body=request.body,
            source="notifier/test",
        )
        return Results(outcomes=[await notifier.send(alert)])

    app.mount("/metrics", make_asgi_app())
    return app


def main() -> None:
    import uvicorn

    uvicorn.run(
        "bt.live.notifier:create_notifier_app",
        factory=True,
        host="0.0.0.0",  # noqa: S104 - container-internal only
        port=8010,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
