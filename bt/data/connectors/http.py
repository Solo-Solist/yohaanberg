"""Polite HTTP client for exchange and regulator sources (spec 02 s3.4, AT-15; P1-02).

What it guarantees, per host entry in ``config/sources.yaml``:

- Rate limit: requests in a rate group are spaced at least ``1/rate`` seconds apart,
  retries, redirects and warm-up calls included. There is no burst allowance.
- Retries: 403/429/5xx and transport errors back off exponentially with jitter and honour
  ``Retry-After``. A ``Retry-After`` longer than the cap stops the retries.
- Circuit breaker: N consecutive 403s from a host open its circuit for the configured
  pause. While open, calls fail at once with :class:`CircuitOpenError`; nothing is sent.
  The first call after the pause is a probe: one more 403 re-opens the circuit.
- Redirects are followed only to the same host or to hosts the config allows (the
  ``.com`` -> ``.in`` move); anything else raises.
- Cookie warm-up: hosts with ``warmup_urls`` get those pages fetched once before the first
  request, and once more after a 401/403.

Time, sleep and randomness are injected, so tests run without waiting.
"""

from __future__ import annotations

import datetime as dt
import importlib
import random
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from urllib.parse import urlencode, urljoin, urlsplit

import httpx2 as httpx

from bt.common.errors import BTError, ConfigError
from bt.common.logging import get_logger
from bt.common.metrics import HTTP_CIRCUIT_OPENED, HTTP_REQUESTS, HTTP_THROTTLE_SECONDS
from bt.common.timeutil import UTC, Clock, SystemClock, to_utc
from bt.data.connectors.config import HostConfig, SourcesConfig

log = get_logger(__name__)

_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_REWARM_ON = frozenset({401, 403})


class HttpError(BTError):
    """Base class for client failures."""


class TransportError(HttpError):
    """No HTTP response: DNS, connect, TLS, timeout or a broken stream."""


class RetriesExhaustedError(HttpError):
    def __init__(self, host: str, url: str, attempts: int, last: str) -> None:
        super().__init__(f"{host}: gave up on {url} after {attempts} attempt(s); last: {last}")
        self.host = host
        self.url = url
        self.attempts = attempts
        self.last = last


class CircuitOpenError(HttpError):
    def __init__(self, host: str, retry_in_s: float) -> None:
        super().__init__(f"{host}: circuit open after repeated 403s; retry in {retry_in_s:.0f}s")
        self.host = host
        self.retry_in_s = retry_in_s


class RedirectNotAllowedError(HttpError):
    """The server redirected to a host that the config does not allow."""


class WarmupError(HttpError):
    """A cookie warm-up page did not answer 2xx."""


@dataclass(frozen=True, slots=True)
class TransportResponse:
    status: int
    headers: Mapping[str, str]
    content: bytes
    url: str


class Transport(Protocol):
    """One HTTP session: sends a request, keeps cookies, never follows redirects."""

    def request(
        self, method: str, url: str, *, headers: Mapping[str, str], timeout: float
    ) -> TransportResponse: ...

    def close(self) -> None: ...


class HttpxTransport:
    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(follow_redirects=False, transport=transport)

    def request(
        self, method: str, url: str, *, headers: Mapping[str, str], timeout: float
    ) -> TransportResponse:
        try:
            response = self._client.request(method, url, headers=dict(headers), timeout=timeout)
        except httpx.HTTPError as exc:
            raise TransportError(f"{type(exc).__name__}: {exc}") from exc
        return TransportResponse(
            status=response.status_code,
            headers={k.lower(): v for k, v in response.headers.items()},
            content=response.content,
            url=str(response.url),
        )

    def close(self) -> None:
        self._client.close()


class CurlCffiTransport:
    """Optional transport with a browser TLS fingerprint (needs the ``impersonate`` extra)."""

    def __init__(self, impersonate: str) -> None:
        try:
            requests: Any = importlib.import_module("curl_cffi.requests")
        except ImportError as exc:
            raise ConfigError(
                "a host sets `impersonate` but curl_cffi is missing: uv sync --extra impersonate"
            ) from exc
        self._session: Any = requests.Session(impersonate=impersonate)

    def request(
        self, method: str, url: str, *, headers: Mapping[str, str], timeout: float
    ) -> TransportResponse:
        try:
            response = self._session.request(
                method, url, headers=dict(headers), timeout=timeout, allow_redirects=False
            )
        except Exception as exc:
            raise TransportError(f"{type(exc).__name__}: {exc}") from exc
        return TransportResponse(
            status=int(response.status_code),
            headers={str(k).lower(): str(v) for k, v in response.headers.items()},
            content=bytes(response.content),
            url=str(response.url),
        )

    def close(self) -> None:
        self._session.close()


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]  # lower-case names
    content: bytes
    url: str  # final URL, after redirects
    requested_url: str
    attempts: int
    redirects: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def last_modified(self) -> dt.datetime | None:
        """``Last-Modified`` as an aware UTC datetime: the best public dissemination time."""
        return parse_http_date(self.headers.get("last-modified"))


def parse_http_date(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:  # "-0000": RFC 5322 says UTC with unknown local zone
        parsed = parsed.replace(tzinfo=UTC)
    return to_utc(parsed)


class RateLimiter:
    """Minimum spacing between calls; shared by every host in a rate group."""

    def __init__(
        self, rate_per_s: float, clock: Callable[[], float], sleep: Callable[[float], None]
    ) -> None:
        self._interval = 1.0 / rate_per_s
        self._clock = clock
        self._sleep = sleep
        self._next = float("-inf")
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until the next slot. Returns the seconds waited."""
        with self._lock:
            now = self._clock()
            wait = max(0.0, self._next - now)
            if wait > 0:
                self._sleep(wait)
            # Slots are measured from when the request really goes out, so a sleep that
            # overruns never lets two requests land closer than the interval.
            self._next = max(self._clock(), now + wait) + self._interval
            return wait


class CircuitBreaker:
    """Opens after N consecutive 403s; half-open probe after the pause."""

    def __init__(self, threshold: int, pause_s: float, clock: Callable[[], float]) -> None:
        self._threshold = threshold
        self._pause_s = pause_s
        self._clock = clock
        self._consecutive = 0
        self._open_until: float | None = None
        self._probing = False
        self._lock = threading.Lock()

    def retry_in(self) -> float:
        """Seconds until requests are allowed again; 0 when the circuit is not open."""
        with self._lock:
            if self._open_until is None:
                return 0.0
            remaining = self._open_until - self._clock()
            if remaining > 0:
                return remaining
            self._open_until = None
            self._probing = True
            return 0.0

    def record(self, status: int) -> bool:
        """Feed a response status. True if this response opened the circuit."""
        with self._lock:
            if status != 403:
                self._consecutive = 0
                self._probing = False
                return False
            self._consecutive += 1
            if self._probing or self._consecutive >= self._threshold:
                self._open_until = self._clock() + self._pause_s
                self._consecutive = 0
                self._probing = False
                return True
            return False


@dataclass(slots=True)
class _HostState:
    name: str
    config: HostConfig
    transport: Transport
    limiter: RateLimiter
    breaker: CircuitBreaker
    warmed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


TransportFactory = Callable[[str, HostConfig], Transport]


def default_transport(name: str, host: HostConfig) -> Transport:
    return CurlCffiTransport(host.impersonate) if host.impersonate else HttpxTransport()


class PoliteClient:
    def __init__(
        self,
        config: SourcesConfig,
        *,
        transport_factory: TransportFactory = default_transport,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        clock: Clock | None = None,
        rng: random.Random | None = None,
        on_circuit_open: Callable[[str, float], None] | None = None,
    ) -> None:
        self._config = config
        self._policy = config.http
        self._transport_factory = transport_factory
        self._monotonic = monotonic
        self._sleep = sleep
        self._clock: Clock = clock or SystemClock()
        # Jitter only spreads retries; it is not part of any result, so it is not seeded
        # from the run manifest.
        self._rng = rng or random.Random()  # noqa: S311 - not security-relevant
        self._on_circuit_open = on_circuit_open
        self._limiters = {
            group: RateLimiter(rate, monotonic, sleep) for group, rate in config.rate_limits.items()
        }
        self._hosts: dict[str, _HostState] = {}
        self._lock = threading.Lock()

    # -- public ---------------------------------------------------------------------

    def get(
        self,
        host: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        """GET ``base_url + path``. Returns any final non-retryable response (404 included)."""
        state = self._state(host)
        if not path.startswith("/"):
            raise ValueError(f"path must start with '/': {path!r}")
        url = state.config.base_url + path
        if params:
            url = f"{url}?{urlencode(sorted(params.items()))}"
        self._warm_up(state, force=False)
        return self._get_with_retries(state, url, headers or {}, warmup=False)

    def retry_in(self, host: str) -> float:
        """Seconds until ``host`` accepts requests again (0 if its circuit is closed)."""
        return self._state(host).breaker.retry_in()

    def close(self) -> None:
        with self._lock:
            for state in self._hosts.values():
                state.transport.close()
            self._hosts.clear()

    def __enter__(self) -> PoliteClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- internals ------------------------------------------------------------------

    def _state(self, host: str) -> _HostState:
        with self._lock:
            state = self._hosts.get(host)
            if state is None:
                try:
                    config = self._config.hosts[host]
                except KeyError:
                    raise ConfigError(f"sources.yaml: unknown host {host!r}") from None
                breaker = self._config.circuit_breaker
                state = _HostState(
                    name=host,
                    config=config,
                    transport=self._transport_factory(host, config),
                    limiter=self._limiters[config.rate_limit],
                    breaker=CircuitBreaker(
                        breaker.consecutive_403, breaker.pause_s, self._monotonic
                    ),
                )
                self._hosts[host] = state
            return state

    def _warm_up(self, state: _HostState, *, force: bool) -> None:
        if not state.config.warmup_urls:
            return
        with state.lock:
            if state.warmed and not force:
                return
            for url in state.config.warmup_urls:
                response = self._get_with_retries(state, url, {}, warmup=True)
                if not response.ok:
                    raise WarmupError(f"{state.name}: warm-up {url} answered {response.status}")
            state.warmed = True

    def _get_with_retries(
        self, state: _HostState, url: str, headers: Mapping[str, str], *, warmup: bool
    ) -> HttpResponse:
        policy = self._policy
        rewarmed = False
        last = "no attempt made"
        for attempt in range(1, policy.max_attempts + 1):
            try:
                response = self._send_following_redirects(state, url, headers, attempt, warmup)
            except TransportError as exc:
                last = str(exc)
                HTTP_REQUESTS.labels(host=state.name, status="error").inc()
                if attempt == policy.max_attempts:
                    break
                self._pause(state, url, attempt, last, self._backoff(attempt))
                continue
            if response.status not in policy.retry_statuses:
                return response
            last = f"HTTP {response.status}"
            if attempt == policy.max_attempts:
                break
            delay = self._backoff(attempt)
            retry_after = self._retry_after(response)
            if retry_after is not None:
                if retry_after > policy.retry_after_cap_s:
                    last = f"{last}, Retry-After {retry_after:.0f}s exceeds the cap"
                    break
                delay = max(delay, retry_after)
            self._pause(state, url, attempt, last, delay)
            if not warmup and not rewarmed and response.status in _REWARM_ON:
                rewarmed = True
                self._warm_up(state, force=True)
        raise RetriesExhaustedError(state.name, url, attempt, last)

    def _send_following_redirects(
        self,
        state: _HostState,
        url: str,
        headers: Mapping[str, str],
        attempt: int,
        warmup: bool,
    ) -> HttpResponse:
        requested = url
        hops: list[str] = []
        allowed = {
            state.config.hostname,
            urlsplit(requested).hostname or "",
            *state.config.allowed_redirect_hosts,
        }
        while True:
            response = self._send_once(state, url, headers, warmup)
            location = response.headers.get("location")
            if response.status not in _REDIRECTS or not location:
                return HttpResponse(
                    status=response.status,
                    headers=response.headers,
                    content=response.content,
                    url=url,
                    requested_url=requested,
                    attempts=attempt,
                    redirects=tuple(hops),
                )
            target = urljoin(url, location)
            parts = urlsplit(target)
            if parts.scheme != "https" or (parts.hostname or "") not in allowed:
                raise RedirectNotAllowedError(
                    f"{state.name}: {url} redirects to {target}, which sources.yaml does not allow"
                )
            if len(hops) >= self._policy.max_redirects:
                raise RedirectNotAllowedError(f"{state.name}: more than {len(hops)} redirects")
            if parts.hostname != urlsplit(url).hostname:
                log.warning("http.redirect.host_changed", host=state.name, src=url, dst=target)
            hops.append(target)
            url = target

    def _send_once(
        self, state: _HostState, url: str, headers: Mapping[str, str], warmup: bool
    ) -> TransportResponse:
        retry_in = state.breaker.retry_in()
        if retry_in > 0:
            raise CircuitOpenError(state.name, retry_in)
        waited = state.limiter.acquire()
        if waited:
            HTTP_THROTTLE_SECONDS.labels(group=state.config.rate_limit).inc(waited)
        merged = {"User-Agent": self._policy.user_agent, **state.config.headers, **headers}
        response = state.transport.request(
            "GET", url, headers=merged, timeout=self._policy.timeout_s
        )
        HTTP_REQUESTS.labels(host=state.name, status=str(response.status)).inc()
        # A warm-up page that loads does not prove the block is over (the API can keep
        # answering 403), so it must not reset the streak; a 403 from it still counts.
        counts = response.status == 403 or not warmup
        if counts and state.breaker.record(response.status):
            pause = self._config.circuit_breaker.pause_s
            HTTP_CIRCUIT_OPENED.labels(host=state.name).inc()
            log.error("http.circuit_open", host=state.name, pause_s=pause, url=url)
            if self._on_circuit_open is not None:
                self._on_circuit_open(state.name, pause)
            raise CircuitOpenError(state.name, pause)
        return response

    def _backoff(self, attempt: int) -> float:
        ceiling = min(
            self._policy.backoff_cap_s, self._policy.backoff_base_s * 2.0 ** (attempt - 1)
        )
        return ceiling * self._rng.uniform(0.5, 1.0)

    def _retry_after(self, response: HttpResponse) -> float | None:
        value = response.headers.get("retry-after")
        if not value:
            return None
        if value.strip().isdigit():
            return float(value.strip())
        when = parse_http_date(value)
        if when is None:
            return None
        return max(0.0, (when - to_utc(self._clock.now())).total_seconds())

    def _pause(self, state: _HostState, url: str, attempt: int, why: str, delay: float) -> None:
        log.warning(
            "http.retry", host=state.name, url=url, attempt=attempt, reason=why, delay_s=delay
        )
        self._sleep(delay)
