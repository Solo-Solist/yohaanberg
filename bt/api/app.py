"""Liveness, dependency health and metrics (spec 11 s6), and at ``/`` the terminal with its own
API (P4-11, P4-12).

What is here needs no login and tells nothing about a book: Docker, Caddy and Prometheus ask for
it.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping
from importlib import metadata
from typing import Literal

import psycopg
import redis.asyncio as aioredis
from fastapi import APIRouter, FastAPI, Response, status
from prometheus_client import make_asgi_app
from pydantic import BaseModel

from bt.common.disk import Room
from bt.common.logging import configure_logging, get_logger
from bt.common.metrics import (
    DEP_LATENCY,
    DEP_UP,
    DISK_FREE,
    DISK_SHARE,
    HEARTBEAT,
    git_sha,
    set_build_info,
)
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import SystemClock, format_ist
from bt.jobs.backup import LAST_CHANGE
from bt.live.schedule import LAST_SIGN
from bt.terminal.app import create_terminal

SERVICE = "api"
REQUIRED_EXTENSIONS = frozenset({"btree_gist", "vector"})
_TIMEOUT_S = 2.0

log = get_logger(__name__)


class Health(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    git_sha: str
    env: str
    time: str


class DepStatus(BaseModel):
    status: Literal["ok", "down", "not_configured"]
    detail: str = ""
    latency_ms: float | None = None


class DepsHealth(BaseModel):
    status: Literal["ok", "degraded"]
    deps: dict[str, DepStatus]


DepCheck = Callable[[], Awaitable[DepStatus]]


def postgres_check(settings: Settings) -> DepCheck:
    async def check() -> DepStatus:
        if settings.postgres_dsn is None:
            return DepStatus(status="not_configured", detail="BT_POSTGRES_DSN is not set")
        async with (
            await psycopg.AsyncConnection.connect(
                str(settings.postgres_dsn), connect_timeout=int(_TIMEOUT_S), autocommit=True
            ) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT extname FROM pg_extension")
            present = {row[0] for row in await cur.fetchall()}
            await cur.execute(LAST_SIGN)
            last = await cur.fetchone()
            HEARTBEAT.labels(name="schedule").set(last[0].timestamp() if last else 0)
            await cur.execute(LAST_CHANGE)
            last = await cur.fetchone()
            HEARTBEAT.labels(name="backup").set(last[0].timestamp() if last else 0)
        missing = sorted(REQUIRED_EXTENSIONS - present)
        if missing:
            return DepStatus(status="down", detail=f"missing extensions: {', '.join(missing)}")
        return DepStatus(status="ok")

    return check


def redis_check(settings: Settings) -> DepCheck:
    async def check() -> DepStatus:
        if settings.redis_url is None:
            return DepStatus(status="not_configured", detail="BT_REDIS_URL is not set")
        client = aioredis.Redis.from_url(
            str(settings.redis_url), socket_timeout=_TIMEOUT_S, socket_connect_timeout=_TIMEOUT_S
        )
        try:
            await client.ping()
        finally:
            await client.aclose()
        return DepStatus(status="ok")

    return check


async def _run_check(name: str, check: DepCheck) -> DepStatus:
    started = time.perf_counter()
    try:
        result = await check()
    except Exception as exc:  # a failing dependency must never take the endpoint down
        # Only the exception type is reported: driver messages can contain the DSN.
        log.warning("dependency_check_failed", dependency=name, error_type=type(exc).__name__)
        result = DepStatus(status="down", detail=type(exc).__name__)
    elapsed = time.perf_counter() - started
    DEP_LATENCY.labels(service=SERVICE, dependency=name).observe(elapsed)
    DEP_UP.labels(service=SERVICE, dependency=name).set(1 if result.status == "ok" else 0)
    return result.model_copy(update={"latency_ms": round(elapsed * 1000, 2)})


def create_app(
    settings: Settings | None = None, dep_checks: Mapping[str, DepCheck] | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service=SERVICE)
    set_build_info(SERVICE)
    checks: Mapping[str, DepCheck] = (
        dep_checks
        if dep_checks is not None
        else {"postgres": postgres_check(settings), "redis": redis_check(settings)}
    )
    clock = SystemClock()
    version = metadata.version("bharatterminal")

    # No page of documentation: it would run a script of another site next to the terminal.
    app = FastAPI(title="BharatTerminal API", version=version, docs_url=None, redoc_url=None)
    router = APIRouter(prefix="/api/v1")

    @router.get("/health")
    async def health() -> Health:
        """Liveness: the process is up. Does not touch any dependency."""
        return Health(
            status="ok",
            service=SERVICE,
            version=version,
            git_sha=git_sha(),
            env=settings.env,
            time=format_ist(clock.now()),
        )

    @router.get("/health/deps")
    async def health_deps(response: Response) -> DepsHealth:
        """Readiness: 200 only if every dependency is reachable and correctly set up. Docker asks
        every 15 seconds, which keeps the metrics up to date."""
        deps = {name: await _run_check(name, check) for name, check in checks.items()}
        for folder in ("lake", "raw", "anchor"):
            room = Room.of(getattr(settings, f"{folder}_root"))
            DISK_FREE.labels(folder=folder).set(room.free)
            DISK_SHARE.labels(folder=folder).set(room.share)
        healthy = all(dep.status == "ok" for dep in deps.values())
        if not healthy:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return DepsHealth(status="ok" if healthy else "degraded", deps=deps)

    app.include_router(router)
    app.mount("/metrics", make_asgi_app())
    app.mount("/", create_terminal(settings))
    return app
