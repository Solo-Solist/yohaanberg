from __future__ import annotations

import datetime as dt
import itertools
import random
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest

from bt.common.errors import ConfigError
from bt.common.timeutil import UTC, FixedClock
from bt.data.connectors.config import SourcesConfig, load_sources, path_tokens
from bt.data.connectors.http import (
    CircuitBreaker,
    CircuitOpenError,
    CurlCffiTransport,
    HttpxTransport,
    PoliteClient,
    RateLimiter,
    RedirectNotAllowedError,
    RetriesExhaustedError,
    TransportError,
    WarmupError,
    default_transport,
    parse_http_date,
)
from tests.conftest import CONFIG_DIR

NOW = dt.datetime(2026, 12, 8, 6, 0, tzinfo=UTC)
Handler = Callable[[httpx.Request], httpx.Response]


class FakeTime:
    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.sleeps.append(seconds)
        self.t += seconds


class Harness:
    """A PoliteClient wired to a mock transport and fake time."""

    def __init__(self, handler: Handler, config: SourcesConfig | None = None) -> None:
        self.time = FakeTime()
        self.sent: list[tuple[float, httpx.Request]] = []
        self.opened: list[tuple[str, float]] = []

        def record(request: httpx.Request) -> httpx.Response:
            self.sent.append((self.time.t, request))
            return handler(request)

        self.client = PoliteClient(
            config or load_sources(CONFIG_DIR),
            transport_factory=lambda name, host: HttpxTransport(httpx.MockTransport(record)),
            monotonic=self.time.monotonic,
            sleep=self.time.sleep,
            clock=FixedClock(NOW),
            rng=random.Random(7),
            on_circuit_open=lambda host, pause: self.opened.append((host, pause)),
        )

    def urls(self) -> list[str]:
        return [str(r.url) for _, r in self.sent]

    def times(self, host: str | None = None) -> list[float]:
        return [t for t, r in self.sent if host is None or r.url.host == host]


def ok(body: bytes = b"data") -> Handler:
    return lambda request: httpx.Response(200, content=body)


def sequence(*responses: httpx.Response | Exception, then: int = 200) -> Handler:
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if not queue:
            return httpx.Response(then, content=b"data")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return handler


def api_only(handler: Handler) -> Handler:
    """Answer the warm-up page with 200 and route everything else to ``handler``."""

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(200, content=b"<html></html>")
        return handler(request)

    return route


# --- rate limits (AT-15) ---------------------------------------------------------------


def test_at15_burst_of_100_never_exceeds_one_request_per_second_to_api() -> None:
    h = Harness(ok())
    for i in range(100):
        assert h.client.get("nse_api", "/holiday-master", params={"type": str(i)}).ok

    times = h.times()
    assert len(times) == 101  # one warm-up page plus 100 calls
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert min(gaps) >= 1.0
    for start in times:
        assert sum(1 for t in times if start <= t < start + 1.0) == 1


def test_static_hosts_share_one_three_per_second_budget() -> None:
    h = Harness(ok())
    for i in range(30):
        h.client.get("nse_archives" if i % 2 else "nse_archives_legacy", f"/f{i}.csv")
    times = h.times()
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert min(gaps) >= 1 / 3 - 1e-9
    assert times[-1] - times[0] == pytest.approx(29 / 3)
    assert {r.url.host for _, r in h.sent} == {"nsearchives.nseindia.com", "archives.nseindia.com"}


def test_rate_groups_do_not_block_each_other() -> None:
    h = Harness(ok())
    h.client.get("nse_archives", "/a.csv")
    h.client.get("nse_api", "/x")
    assert h.time.sleeps == [1.0]  # only between the warm-up page and the API call


def test_rate_limiter_counts_from_the_real_send_time() -> None:
    t = FakeTime()

    def slow_sleep(seconds: float) -> None:
        t.t += seconds + 0.25  # the OS overslept

    limiter = RateLimiter(2.0, t.monotonic, slow_sleep)
    assert limiter.acquire() == 0.0
    assert limiter.acquire() == pytest.approx(0.5)
    sent_at = t.t
    limiter.acquire()
    assert t.t - sent_at >= 0.5


# --- retries ---------------------------------------------------------------------------


def test_429_honours_retry_after_seconds() -> None:
    h = Harness(sequence(httpx.Response(429, headers={"Retry-After": "7"})))
    response = h.client.get("nse_archives", "/a.csv")
    assert (response.status, response.attempts) == (200, 2)
    assert h.time.sleeps == [7.0]


def test_retry_after_http_date_and_cap() -> None:
    soon = "Tue, 08 Dec 2026 06:00:30 GMT"
    h = Harness(sequence(httpx.Response(503, headers={"Retry-After": soon})))
    assert h.client.get("nse_archives", "/a.csv").ok
    assert h.time.sleeps == [30.0]

    h = Harness(sequence(httpx.Response(429, headers={"Retry-After": "3600"})))
    with pytest.raises(RetriesExhaustedError, match="exceeds the cap") as err:
        h.client.get("nse_archives", "/a.csv")
    assert err.value.attempts == 1
    assert h.time.sleeps == []

    h = Harness(sequence(httpx.Response(503, headers={"Retry-After": "soon"})))
    assert h.client.get("nse_archives", "/a.csv").ok
    assert len(h.time.sleeps) == 1
    assert 0.5 <= h.time.sleeps[0] <= 1.0


def test_5xx_backs_off_exponentially_with_jitter_then_gives_up() -> None:
    h = Harness(lambda request: httpx.Response(502))
    with pytest.raises(RetriesExhaustedError, match="HTTP 502") as err:
        h.client.get("nse_archives", "/a.csv")
    assert err.value.attempts == 5
    assert len(h.sent) == 5
    backoffs = h.time.sleeps
    assert len(backoffs) == 4
    for n, delay in enumerate(backoffs):
        assert 0.5 * 2**n <= delay + 1 / 3 <= 2**n + 1 / 3  # sleep may include the limiter


def test_backoff_is_capped() -> None:
    config = load_sources(CONFIG_DIR)
    policy = config.http.model_copy(update={"max_attempts": 10, "backoff_cap_s": 4.0})
    h = Harness(lambda request: httpx.Response(500), config.model_copy(update={"http": policy}))
    with pytest.raises(RetriesExhaustedError):
        h.client.get("nse_archives", "/a.csv")
    assert len(h.sent) == 10
    assert max(h.time.sleeps) <= 4.0


def test_transport_errors_are_retried_then_surface() -> None:
    h = Harness(sequence(httpx.ConnectError("boom"), httpx.ReadTimeout("slow")))
    response = h.client.get("nse_archives", "/a.csv")
    assert (response.status, response.attempts) == (200, 3)

    def always(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    h = Harness(always)
    with pytest.raises(RetriesExhaustedError, match="ConnectError"):
        h.client.get("nse_archives", "/a.csv")
    assert len(h.sent) == 5


def test_404_and_other_final_statuses_are_returned_without_retry() -> None:
    for status in (404, 400, 304):
        h = Harness(lambda request, s=status: httpx.Response(s))
        response = h.client.get("nse_archives", "/a.csv")
        assert (response.status, response.ok, response.attempts) == (status, False, 1)
        assert len(h.sent) == 1


# --- warm-up and 403 -------------------------------------------------------------------


def test_warmup_runs_once_and_its_cookies_are_sent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(200, headers={"Set-Cookie": "nsit=abc; Path=/"})
        return httpx.Response(200, content=request.headers.get("cookie", "").encode())

    h = Harness(handler)
    assert h.client.get("nse_api", "/a").content == b"nsit=abc"
    assert h.client.get("nse_api", "/b").content == b"nsit=abc"
    assert h.urls() == [
        "https://www.nseindia.com/",
        "https://www.nseindia.com/api/a",
        "https://www.nseindia.com/api/b",
    ]


def test_403_rewarms_cookies_once_then_retries() -> None:
    h = Harness(api_only(sequence(httpx.Response(403), httpx.Response(403))))
    response = h.client.get("nse_api", "/a")
    assert (response.status, response.attempts) == (200, 3)
    assert h.urls().count("https://www.nseindia.com/") == 2  # initial + one re-warm


def test_failed_warmup_raises() -> None:
    h = Harness(lambda request: httpx.Response(404))
    with pytest.raises(WarmupError, match="404"):
        h.client.get("nse_api", "/a")


# --- circuit breaker (AT-15) -----------------------------------------------------------


def test_five_consecutive_403s_open_the_circuit_for_30_minutes() -> None:
    status = {"code": 403}
    h = Harness(lambda request: httpx.Response(status["code"], content=b"x"))

    with pytest.raises(CircuitOpenError) as err:
        h.client.get("nse_archives", "/a.csv")
    assert err.value.retry_in_s == 1800
    assert len(h.sent) == 5
    assert h.opened == [("nse_archives", 1800)]

    # While open: fails at once, nothing is sent, other hosts are unaffected.
    for _ in range(3):
        with pytest.raises(CircuitOpenError):
            h.client.get("nse_archives", "/b.csv")
    assert len(h.sent) == 5
    assert 0 < h.client.retry_in("nse_archives") <= 1800
    assert h.client.retry_in("nse_archives_legacy") == 0

    # Just before the pause ends it is still open.
    h.time.t += h.client.retry_in("nse_archives") - 1
    with pytest.raises(CircuitOpenError):
        h.client.get("nse_archives", "/b.csv")
    assert len(h.sent) == 5

    # After the pause one probe goes out; a 403 re-opens immediately.
    h.time.t += 2
    with pytest.raises(CircuitOpenError):
        h.client.get("nse_archives", "/b.csv")
    assert len(h.sent) == 6
    assert len(h.opened) == 2

    # Next probe succeeds: circuit closes and the count starts again.
    h.time.t += 1801
    status["code"] = 200
    assert h.client.get("nse_archives", "/b.csv").ok
    assert h.client.retry_in("nse_archives") == 0


def test_a_non_403_response_resets_the_count() -> None:
    breaker = CircuitBreaker(5, 1800, lambda: 0.0)
    for _ in range(3):
        assert [breaker.record(403) for _ in range(4)] == [False] * 4
        assert not breaker.record(200)
    assert [breaker.record(403) for _ in range(5)] == [False] * 4 + [True]


def test_circuit_open_during_burst_stops_sending() -> None:
    h = Harness(api_only(lambda request: httpx.Response(403)))
    failures = 0
    for i in range(100):
        try:
            h.client.get("nse_api", f"/x{i}")
        except CircuitOpenError:
            failures += 1
    assert failures == 100
    api_calls = [u for u in h.urls() if "/api/" in u]
    assert len(api_calls) == 5
    assert h.time.t - 1000.0 < 60  # nobody slept through the 30 minute pause


# --- redirects -------------------------------------------------------------------------


def test_redirect_to_the_in_domain_is_followed_when_config_allows_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.nseindia.com" and request.url.path.startswith("/api"):
            target = str(request.url).replace("nseindia.com", "nseindia.in")
            return httpx.Response(302, headers={"Location": target})
        return httpx.Response(200, content=request.url.host.encode())

    h = Harness(handler)
    response = h.client.get("nse_api", "/holiday-master", params={"type": "trading"})
    assert response.content == b"www.nseindia.in"
    assert response.url == "https://www.nseindia.in/api/holiday-master?type=trading"
    assert response.requested_url == "https://www.nseindia.com/api/holiday-master?type=trading"
    assert response.redirects == (response.url,)
    times = h.times()
    assert all(b - a >= 1.0 for a, b in itertools.pairwise(times))


@pytest.mark.parametrize(
    "location",
    ["https://evil.example/x", "http://nsearchives.nseindia.com/a.csv", "//other.example/a"],
)
def test_redirect_elsewhere_is_refused(location: str) -> None:
    h = Harness(lambda request: httpx.Response(301, headers={"Location": location}))
    with pytest.raises(RedirectNotAllowedError):
        h.client.get("nse_archives", "/a.csv")
    assert len(h.sent) == 1


def test_relative_redirect_and_loop_limit() -> None:
    h = Harness(
        sequence(httpx.Response(307, headers={"Location": "/moved/a.csv"}), httpx.Response(200))
    )
    response = h.client.get("nse_archives", "/a.csv")
    assert response.url == "https://nsearchives.nseindia.com/moved/a.csv"

    h = Harness(lambda request: httpx.Response(302, headers={"Location": "/loop"}))
    with pytest.raises(RedirectNotAllowedError, match="more than 3"):
        h.client.get("nse_archives", "/a.csv")
    assert len(h.sent) == 4

    h = Harness(lambda request: httpx.Response(302))  # no Location: returned as is
    assert h.client.get("nse_archives", "/a.csv").status == 302


# --- request shape and plumbing --------------------------------------------------------


def test_headers_and_params() -> None:
    h = Harness(api_only(ok()))
    h.client.get("nse_api", "/x", params={"b": "2 3", "a": "1"}, headers={"X-Test": "1"})
    request = h.sent[-1][1]
    assert str(request.url) == "https://www.nseindia.com/api/x?a=1&b=2+3"
    assert request.headers["user-agent"].startswith("Mozilla/5.0")
    assert request.headers["referer"] == "https://www.nseindia.com/all-reports"
    assert request.headers["x-test"] == "1"


def test_bad_calls() -> None:
    h = Harness(ok())
    with pytest.raises(ConfigError, match="unknown host"):
        h.client.get("nope", "/a")
    with pytest.raises(ValueError, match="must start with"):
        h.client.get("nse_archives", "a.csv")


def test_context_manager_closes_transports() -> None:
    closed: list[str] = []

    class Spy(HttpxTransport):
        def close(self) -> None:
            closed.append("x")
            super().close()

    config = load_sources(CONFIG_DIR)
    with PoliteClient(
        config, transport_factory=lambda n, c: Spy(httpx.MockTransport(ok()))
    ) as client:
        assert client.get("nse_archives", "/a.csv").ok
    assert closed == ["x"]


def test_last_modified_parsing() -> None:
    h = Harness(
        lambda r: httpx.Response(200, headers={"Last-Modified": "Mon, 08 Jul 2024 12:35:10 GMT"})
    )
    response = h.client.get("nse_archives", "/a.csv")
    assert response.last_modified == dt.datetime(2024, 7, 8, 12, 35, 10, tzinfo=UTC)
    assert parse_http_date(None) is None
    assert parse_http_date("garbage") is None
    assert parse_http_date("Mon, 08 Jul 2024 12:35:10 -0000") == response.last_modified


def test_default_transport_and_curl_cffi(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_sources(CONFIG_DIR)
    plain = default_transport("nse_archives", config.hosts["nse_archives"])
    assert isinstance(plain, HttpxTransport)
    plain.close()

    impersonating = config.hosts["nse_api"].model_copy(update={"impersonate": "chrome"})
    monkeypatch.setitem(sys.modules, "curl_cffi", None)
    monkeypatch.setitem(sys.modules, "curl_cffi.requests", None)
    with pytest.raises(ConfigError, match="--extra impersonate"):
        default_transport("nse_api", impersonating)

    calls: list[dict[str, Any]] = []

    class FakeResponse:
        status_code = 200
        headers = {"Content-Type": "text/csv"}  # noqa: RUF012
        content = b"ok"
        url = "https://www.nseindia.com/api/x"

    class FakeSession:
        def __init__(self, impersonate: str) -> None:
            self.impersonate = impersonate
            self.closed = False

        def request(self, method: str, url: str, **kw: Any) -> FakeResponse:
            calls.append({"method": method, "url": url, **kw})
            if "fail" in url:
                raise OSError("curl: (35) TLS error")
            return FakeResponse()

        def close(self) -> None:
            self.closed = True

    package = types.ModuleType("curl_cffi")
    module = types.ModuleType("curl_cffi.requests")
    module.Session = FakeSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "curl_cffi", package)
    monkeypatch.setitem(sys.modules, "curl_cffi.requests", module)

    transport = default_transport("nse_api", impersonating)
    assert isinstance(transport, CurlCffiTransport)
    response = transport.request("GET", "https://www.nseindia.com/api/x", headers={}, timeout=5)
    assert (response.status, response.content) == (200, b"ok")
    assert response.headers == {"content-type": "text/csv"}
    assert calls[0]["allow_redirects"] is False
    with pytest.raises(TransportError, match="TLS error"):
        transport.request("GET", "https://www.nseindia.com/fail", headers={}, timeout=5)
    transport.close()


# --- config/sources.yaml ---------------------------------------------------------------


def test_real_sources_file_loads_and_renders_urls() -> None:
    config = load_sources(CONFIG_DIR)
    assert config.rate_limits == {"nse_api": 1.0, "nse_static": 3.0, "bse_static": 1.0}
    assert (config.circuit_breaker.consecutive_403, config.circuit_breaker.pause_s) == (5, 1800)
    assert config.routing.cm_udiff_switch_date == dt.date(2024, 7, 8)
    assert config.url_for("NSE_CM_LEGACY", dt.date(2024, 7, 5)) == (
        "nse_archives",
        "/content/historical/EQUITIES/2024/JUL/cm05JUL2024bhav.csv.zip",
    )
    assert config.url_for("NSE_CM_UDIFF", dt.date(2024, 7, 8)) == (
        "nse_archives",
        "/content/cm/BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip",
    )
    legacy = config.sources["NSE_CM_LEGACY"]
    assert legacy.covers(dt.date(2024, 7, 5))
    assert not legacy.covers(dt.date(2024, 7, 8))
    assert not config.sources["NSE_CM_UDIFF"].covers(dt.date(2023, 12, 29))


def test_path_tokens() -> None:
    tokens = path_tokens(dt.date(2005, 3, 9))
    assert tokens == {
        "yyyy": "2005",
        "yy": "05",
        "mm": "03",
        "dd": "09",
        "MON": "MAR",
        "Mon": "Mar",
        "yyyymmdd": "20050309",
        "ddmmyyyy": "09032005",
        "ddmmyy": "090305",
    }


def _write(tmp_path: Path, mutate: Callable[[str], str]) -> Path:
    text = (CONFIG_DIR / "sources.yaml").read_text()
    changed = mutate(text)
    assert changed != text
    (tmp_path / "sources.yaml").write_text(changed)
    return tmp_path


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("rate_limit: nse_api", "rate_limit: missing", "unknown group"),
        (
            'host: nse_archives\n    path: "/content/cm',
            'host: nowhere\n    path: "/content/cm',
            "unknown host",
        ),
        ("{yyyymmdd}_F_0000", "{julian}_F_0000", "unknown path tokens"),
        ("{yyyymmdd}_F_0000", "{yyyymmdd_F_0000", "bad pattern"),
        ('path: "/content/cm', 'path: "content/cm', "must start with"),
        (
            "base_url: https://nsearchives.nseindia.com",
            "base_url: http://nsearchives.nseindia.com",
            "https URL",
        ),
        (
            "base_url: https://www.nseindia.com/api",
            "base_url: https://www.nseindia.com/api/",
            "must not end",
        ),
        ("- https://www.nseindia.com/", "- http://www.nseindia.com/", "must be https"),
        ("retry_statuses: [403, 429,", "retry_statuses: [404, 403, 429,", "not retryable"),
        ("nse_static: 3.0", "nse_static: 0", "greater than 0"),
        ("max_attempts: 5", "max_attempts: 0", "greater than or equal to 1"),
    ],
)
def test_sources_schema_rejects_mistakes(tmp_path: Path, old: str, new: str, message: str) -> None:
    folder = _write(tmp_path, lambda text: text.replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        load_sources(folder)
