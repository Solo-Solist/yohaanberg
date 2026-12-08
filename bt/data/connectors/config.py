"""Schema for ``config/sources.yaml``: hosts, politeness limits and URL patterns (P1-02)."""

from __future__ import annotations

import datetime as dt
import string
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from bt.common.config import ConfigModel, load_yaml_model

_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
PATH_TOKENS = frozenset({"yyyy", "yy", "mm", "dd", "MON", "Mon", "yyyymmdd", "ddmmyyyy", "ddmmyy"})

PositiveFloat = Annotated[float, Field(gt=0)]


def path_tokens(day: dt.date) -> dict[str, str]:
    """Date tokens for URL patterns. Month names are fixed English, never locale-driven."""
    mon = _MONTHS[day.month - 1]
    return {
        "yyyy": f"{day.year:04d}",
        "yy": f"{day.year % 100:02d}",
        "mm": f"{day.month:02d}",
        "dd": f"{day.day:02d}",
        "MON": mon,
        "Mon": mon.capitalize(),
        "yyyymmdd": f"{day.year:04d}{day.month:02d}{day.day:02d}",
        "ddmmyyyy": f"{day.day:02d}{day.month:02d}{day.year:04d}",
        "ddmmyy": f"{day.day:02d}{day.month:02d}{day.year % 100:02d}",
    }


class HttpPolicy(ConfigModel):
    timeout_s: PositiveFloat
    max_attempts: Annotated[int, Field(ge=1, le=10)]
    backoff_base_s: PositiveFloat
    backoff_cap_s: PositiveFloat
    retry_after_cap_s: PositiveFloat
    retry_statuses: Annotated[tuple[int, ...], Field(min_length=1)]
    max_redirects: Annotated[int, Field(ge=0, le=10)]
    user_agent: Annotated[str, Field(min_length=1)]

    @field_validator("retry_statuses")
    @classmethod
    def _retryable(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        bad = [s for s in value if not (s in (403, 408, 429) or 500 <= s <= 599)]
        if bad:
            raise ValueError(f"not retryable statuses: {bad}")
        return value


class CircuitBreakerConfig(ConfigModel):
    consecutive_403: Annotated[int, Field(ge=1)]
    pause_s: PositiveFloat


class HostConfig(ConfigModel):
    base_url: str
    rate_limit: str
    allowed_redirect_hosts: tuple[str, ...] = ()
    warmup_urls: tuple[str, ...] = ()
    headers: dict[str, str] = Field(default_factory=dict)
    impersonate: str | None = None

    @field_validator("base_url")
    @classmethod
    def _https_no_trailing_slash(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme != "https" or not parts.hostname or parts.query or parts.fragment:
            raise ValueError("must be an https URL without query or fragment")
        if value.endswith("/"):
            raise ValueError("must not end with '/'")
        return value

    @field_validator("warmup_urls")
    @classmethod
    def _warmup_https(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for url in value:
            if urlsplit(url).scheme != "https":
                raise ValueError(f"warm-up URL must be https: {url}")
        return value

    @property
    def hostname(self) -> str:
        return urlsplit(self.base_url).hostname or ""


class SourceSpec(ConfigModel):
    host: str
    path: str
    ext: str
    available_from: dt.date | None
    available_to: dt.date | None

    @field_validator("path")
    @classmethod
    def _known_tokens(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError("must start with '/'")
        try:
            fields = [f for _, f, spec, conv in string.Formatter().parse(value) if f is not None]
        except ValueError as exc:
            raise ValueError(f"bad pattern: {exc}") from exc
        unknown = sorted(set(fields) - PATH_TOKENS)
        if unknown:
            raise ValueError(f"unknown path tokens: {unknown}")
        return value

    def render_path(self, day: dt.date) -> str:
        return self.path.format(**path_tokens(day))

    def covers(self, day: dt.date) -> bool:
        return (self.available_from is None or day >= self.available_from) and (
            self.available_to is None or day <= self.available_to
        )


class FeedSpec(ConfigModel):
    """A JSON endpoint queried for a date window (corporate actions and similar)."""

    host: str
    path: str
    params: dict[str, str] = Field(default_factory=dict)
    from_param: str
    to_param: str
    date_format: str  # strftime
    max_window_days: int = Field(gt=0)

    def query(self, start: dt.date, end: dt.date) -> dict[str, str]:
        if end < start:
            raise ValueError(f"window ends {end} before it starts {start}")
        if (end - start).days + 1 > self.max_window_days:
            raise ValueError(f"window {start}..{end} is longer than {self.max_window_days} days")
        return {
            **self.params,
            self.from_param: start.strftime(self.date_format),
            self.to_param: end.strftime(self.date_format),
        }


class Routing(ConfigModel):
    cm_udiff_switch_date: dt.date
    fo_udiff_switch_date: dt.date
    bse_udiff_switch_date: dt.date


FoInstrument = Literal["FUTIDX", "FUTSTK", "OPTIDX", "OPTSTK", "FUTIVX"]


class FoUdiffFormat(ConfigModel):
    instrument_types: Annotated[dict[str, FoInstrument], Field(min_length=1)]
    volume_unit: Literal["quantity", "contracts"]


class Formats(ConfigModel):
    fo_udiff: FoUdiffFormat


class SourcesConfig(ConfigModel):
    http: HttpPolicy
    rate_limits: dict[str, PositiveFloat]
    circuit_breaker: CircuitBreakerConfig
    hosts: dict[str, HostConfig]
    sources: dict[str, SourceSpec]
    feeds: dict[str, FeedSpec] = Field(default_factory=dict)
    formats: Formats
    routing: Routing

    @model_validator(mode="after")
    def _references_resolve(self) -> Self:
        for name, host in self.hosts.items():
            if host.rate_limit not in self.rate_limits:
                raise ValueError(f"hosts.{name}.rate_limit: unknown group {host.rate_limit!r}")
        for name, feed in self.feeds.items():
            if feed.host not in self.hosts:
                raise ValueError(f"feeds.{name}.host: unknown host {feed.host!r}")
        for name, source in self.sources.items():
            if source.host not in self.hosts:
                raise ValueError(f"sources.{name}.host: unknown host {source.host!r}")
        return self

    def url_for(self, source: str, day: dt.date) -> tuple[str, str]:
        """``(host name, path)`` of ``source`` for ``day``."""
        spec = self.sources[source]
        return spec.host, spec.render_path(day)


def load_sources(config_dir: Path) -> SourcesConfig:
    return load_yaml_model(config_dir / "sources.yaml", SourcesConfig)
