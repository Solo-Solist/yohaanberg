"""Prometheus metrics shared by every service. Names follow spec 11 s8.2."""

from __future__ import annotations

import os

from prometheus_client import Counter, Gauge, Histogram

BUILD_INFO = Gauge("bt_build_info", "Build identity; value is always 1", ["service", "git_sha"])
DEP_UP = Gauge("bt_dependency_up", "1 if the dependency check passed", ["service", "dependency"])
DEP_LATENCY = Histogram(
    "bt_dependency_check_seconds", "Dependency check duration", ["service", "dependency"]
)
ALERTS_TOTAL = Counter("bt_alerts_total", "Alerts handled by the notifier", ["severity", "outcome"])

# Outbound HTTP to data sources (P1-02). `host` is the config name, never a URL.
HTTP_REQUESTS = Counter(
    "bt_http_requests_total", "Requests sent to a data source", ["host", "status"]
)
HTTP_THROTTLE_SECONDS = Counter(
    "bt_http_throttle_wait_seconds_total", "Time spent waiting for the rate limiter", ["group"]
)
HTTP_CIRCUIT_OPENED = Counter(
    "bt_http_circuit_opened_total", "Times the 403 circuit breaker opened", ["host"]
)

# Backtest engine runs admitted by the trial registry (P2-08); pitfall P25 compares this
# with the number of runs on record.
ENGINE_INVOCATIONS = Counter(
    "bt_engine_invocations_total", "Backtest runs admitted by the trial registry", ["engine"]
)


def git_sha() -> str:
    """Code version baked into the image at build time; 'unknown' outside containers."""
    return os.environ.get("BT_GIT_SHA", "unknown")


def set_build_info(service: str) -> None:
    BUILD_INFO.labels(service=service, git_sha=git_sha()).set(1)
