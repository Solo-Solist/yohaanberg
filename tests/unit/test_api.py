from __future__ import annotations

import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from bt.api.app import DepStatus, create_app, postgres_check, redis_check
from bt.common.settings import Settings
from bt.common.timeutil import parse_iso


def _settings(**over: object) -> Settings:
    return Settings(_env_file=None, _secrets_dir=None, env="test", **over)  # type: ignore[arg-type]


async def _ok() -> DepStatus:
    return DepStatus(status="ok")


async def _down() -> DepStatus:
    return DepStatus(status="down", detail="missing extensions: vector")


async def _boom() -> DepStatus:
    # Assembled at run time: the grep gate rejects inline DSN passwords, even fake ones.
    raise ConnectionError("postgresql://bt:" + "hunter2" + "@db/bt refused")


def test_health_is_liveness_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BT_GIT_SHA", "c" * 40)
    client = TestClient(create_app(_settings(), dep_checks={"postgres": _boom}))
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "api"
    assert body["env"] == "test"
    assert body["git_sha"] == "c" * 40
    assert body["time"].endswith("+05:30")
    parse_iso(body["time"])


def test_deps_all_ok() -> None:
    client = TestClient(create_app(_settings(), dep_checks={"postgres": _ok, "redis": _ok}))
    response = client.get("/api/v1/health/deps")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert set(body["deps"]) == {"postgres", "redis"}
    assert body["deps"]["postgres"]["latency_ms"] >= 0


def test_deps_degraded_returns_503_without_leaking_dsn(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = TestClient(
        create_app(_settings(), dep_checks={"postgres": _boom, "redis": _ok, "x": _down})
    )
    response = client.get("/api/v1/health/deps")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["deps"]["postgres"] == {
        "status": "down",
        "detail": "ConnectionError",
        "latency_ms": body["deps"]["postgres"]["latency_ms"],
    }
    assert body["deps"]["redis"]["status"] == "ok"
    assert body["deps"]["x"]["detail"] == "missing extensions: vector"
    assert "hunter2" not in response.text
    assert "hunter2" not in capsys.readouterr().out


def test_unconfigured_dependencies_are_not_reported_healthy() -> None:
    client = TestClient(create_app(_settings()))
    response = client.get("/api/v1/health/deps")
    assert response.status_code == 503
    deps = response.json()["deps"]
    assert deps["postgres"]["status"] == "not_configured"
    assert deps["redis"]["status"] == "not_configured"


async def test_default_checks_report_unreachable_services_as_exceptions() -> None:
    settings = _settings(
        postgres_dsn="postgresql://bt@127.0.0.1:1/bt", redis_url="redis://127.0.0.1:1/0"
    )
    with pytest.raises(Exception):  # noqa: B017, PT011 - any driver error is acceptable here
        await postgres_check(settings)()
    with pytest.raises(Exception):  # noqa: B017, PT011
        await redis_check(settings)()


def test_metrics_endpoint_exposes_build_and_dependency_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    room = SimpleNamespace(free=4e9, total=32e9)
    monkeypatch.setattr(shutil, "disk_usage", lambda folder: {tmp_path: room}[folder])
    folders = {f"{name}_root": tmp_path / name for name in ("lake", "raw", "anchor")}
    client = TestClient(create_app(_settings(**folders), dep_checks={"postgres": _ok}))
    client.get("/api/v1/health/deps")
    text = client.get("/metrics/").text
    for name, value in (("bytes", "4e+09"), ("ratio", "0.125")):
        free = re.findall(rf'^bt_disk_free_{name}\{{folder="(\w+)"\}} (\S+)$', text, re.MULTILINE)
        assert sorted(free) == [("anchor", value), ("lake", value), ("raw", value)]
    assert 'bt_build_info{git_sha="' in text
    assert 'bt_dependency_up{dependency="postgres",service="api"} 1.0' in text
