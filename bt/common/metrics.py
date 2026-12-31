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

# What docker/prometheus/rules.yml looks at besides (P4-14). The API sets them. Nobody has to log
# in to read a metric, so none of them is about a book. The labels keep a process that knows
# nothing of it from reporting a zero.
HEARTBEAT = Gauge(
    "bt_heartbeat_timestamp_seconds", "Last sign of life, 0 if there was none", ["name"]
)
DISK_FREE = Gauge("bt_disk_free_bytes", "Free room on the disk that a folder is on", ["folder"])
DISK_SHARE = Gauge("bt_disk_free_ratio", "Free share of the disk that a folder is on", ["folder"])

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
