"""The login of the terminal and its API (spec 11 s6; ticket P4-11).

There is one trader, so there are no accounts and no roles. A code of six digits from an
authenticator app (TOTP, RFC 6238) opens the terminal until 06:00 of the next morning, when the
login at Kite ends too. The key of the codes is the secret ``login_key``. Without one, only the
machine that the terminal runs on gets an answer. A script sends a token of
``python -m bt.jobs.login token`` instead: it can read and nothing else.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import hmac
import ipaddress
import threading
from collections.abc import Callable
from contextlib import suppress
from typing import Literal

from fastapi import Request
from pydantic import SecretStr

from bt.common.errors import BTError, ConfigError
from bt.common.logging import get_logger
from bt.common.timeutil import Clock, ist_date, ist_datetime, to_ist
from bt.live.notifier import Alert, Severity

COOKIE = "bt_session"
STEP, DIGITS = 30, 6  # seconds and digits of a code, those that every authenticator app knows
TRIES, PAUSE = 5, dt.timedelta(minutes=10)  # so many wrong codes, then none for so long
MORNING = dt.time(6)
SHORTEST = 16  # bytes of a key (RFC 4226)

Kind = Literal["trader", "reader"]
log = get_logger(__name__)


class LoginError(BTError):
    """The code is not taken."""


def code(key: bytes, step: int) -> str:
    """That of the ``step``-th half minute since 1970."""
    digest = hmac.digest(key, step.to_bytes(8, "big"), "sha1")
    at = digest[-1] & 0xF
    number = int.from_bytes(digest[at : at + 4], "big") & 0x7FFFFFFF
    return f"{number % 10**DIGITS:0{DIGITS}}"


def _bytes(key: SecretStr | None) -> bytes | None:
    if not key:
        return None
    try:
        found = base64.b32decode(key.get_secret_value())
    except binascii.Error:
        found = b""
    if len(found) < SHORTEST:
        raise ConfigError("BT_LOGIN_KEY is not a key: make one with python -m bt.jobs.login new")
    return found


def _closed(until: dt.datetime) -> str:
    return f"No code is taken until {to_ist(until):%H:%M}, because {TRIES} were wrong"


class Login:
    """``tell``: sends a message to the trader."""

    def __init__(
        self, key: SecretStr | None, clock: Clock, tell: Callable[[Alert], object]
    ) -> None:
        self._key = _bytes(key)
        self._clock, self._tell = clock, tell
        self._lock = threading.Lock()
        self._used = 0  # the last step whose code was taken: none is good twice
        self._wrong = 0
        self._closed_until: dt.datetime | None = None

    @property
    def needed(self) -> bool:
        return self._key is not None

    def take(self, typed: str, sender: str) -> None:
        """Uses a code up, or says why it is not taken."""
        if self._key is None:
            raise LoginError("there is no login: make a key with python -m bt.jobs.login new")
        now = self._clock.now()
        step, digits = int(now.timestamp()) // STEP, "".join(typed.split()).encode()
        with self._lock:
            if self._closed_until and now < self._closed_until:
                raise LoginError(_closed(self._closed_until))
            for near in (step - 1, step, step + 1):  # the clock of a phone is not exact
                if hmac.compare_digest(code(self._key, near).encode(), digits):
                    if near <= self._used:
                        raise LoginError("this code was used already: wait for the next one")
                    self._used, self._wrong = near, 0
                    return
            self._wrong += 1
            if self._wrong < TRIES:
                raise LoginError("this is not the code of this minute")
            self._wrong, self._closed_until = 0, now + PAUSE
        closed = _closed(now + PAUSE)
        text = f"{closed}. The last one came from {sender}: if it was not you, find out who it was."
        try:
            self._tell(Alert("login", Severity.P2, "Wrong codes at the terminal", text, "terminal"))
        except Exception as error:  # it has to stay closed all the same
            log.warning("login_alert_failed", error_type=type(error).__name__)
        raise LoginError(closed)

    def morning(self) -> dt.datetime:
        """When a login ends that begins now."""
        now = self._clock.now()
        today = ist_datetime(ist_date(now), MORNING)
        return today if now < today else today + dt.timedelta(days=1)

    def token(self, kind: Kind, until: dt.datetime) -> str:
        text = f"{kind}.{int(until.timestamp())}"
        return f"{text}.{self._sign(text)}"

    def _sign(self, text: str) -> str:
        assert self._key is not None
        return hmac.digest(self._key, text.encode(), "sha256").hex()

    def _holds(self, token: str) -> Kind | None:
        text, _, sign = token.rpartition(".")
        if not hmac.compare_digest(self._sign(text).encode(), sign.encode()):
            return None
        kind, _, until = text.partition(".")
        if self._clock.now().timestamp() >= int(until):
            return None
        return "trader" if kind == "trader" else "reader"

    def who(self, request: Request) -> Kind | None:
        """Who asks; None when nobody has logged in."""
        if self._key is None:
            return "trader" if from_here(request) else None
        scheme, _, sent = request.headers.get("authorization", "").partition(" ")
        bearer = scheme.lower() == "bearer"
        return self._holds(sent if bearer else request.cookies.get(COOKIE, ""))


def sender(request: Request) -> str:
    """For a message, not for a decision: a proxy in front of us says it."""
    passed_on = request.headers.get("x-forwarded-for", "")
    return passed_on.rpartition(",")[2].strip() or (request.client.host if request.client else "?")


def from_here(request: Request) -> bool:
    """The browser runs on the machine of the terminal, and no proxy stands between them."""
    if request.client is None or {"x-forwarded-for", "forwarded"} & set(request.headers):
        return False
    with suppress(ValueError):
        return ipaddress.ip_address(request.client.host).is_loopback
    return False
