"""Schema for ``config/dq.yaml`` (P1-18)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, model_validator

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model

_Series = dict[str, Annotated[tuple[str, ...], Field(min_length=1)]]
_Clock = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$|^24:00$")]


def clock(text: str) -> dt.time:
    """``HH:MM``; ``24:00`` is the end of the day."""
    return dt.time.max if text == "24:00" else dt.time.fromisoformat(text)


class RowCount(ConfigModel):
    window_sessions: PositiveInt
    min_history_sessions: PositiveInt
    tolerance: Fraction

    @model_validator(mode="after")
    def _enough_room(self) -> Self:
        if self.min_history_sessions > self.window_sessions:
            raise ValueError("min_history_sessions cannot exceed window_sessions")
        return self


class Jump(ConfigModel):
    threshold: Fraction
    at_open: Fraction
    series: _Series = Field(default_factory=dict)


class CrossExchange(ConfigModel):
    pair: tuple[str, str]
    tolerance: Fraction
    series: _Series = Field(default_factory=dict)


class EqEodChecks(ConfigModel):
    ohlc_block_fraction: Fraction
    row_count: RowCount
    jump: Jump
    unmapped_publish_fraction: Fraction
    cross_exchange: CrossExchange
    sequence_fraction: Fraction


class EqSizeChecks(ConfigModel):
    tolerance: Fraction


class Basis(ConfigModel):
    index: Fraction
    stock: Fraction


class Parity(ConfigModel):
    tolerance: Fraction
    annual_rate: Annotated[float, Field(ge=0, lt=1)]


class FoEodChecks(ConfigModel):
    basis: Basis
    parity: Parity


class CorporateActionChecks(ConfigModel):
    max_factor: Annotated[float, Field(gt=1)]


class FundamentalsChecks(ConfigModel):
    balance_tolerance: Fraction


class RawAudit(ConfigModel):
    weekly_fraction: Fraction
    monthly_refetch_fraction: Fraction


class SessionFeed(ConfigModel):
    expected: _Clock
    sla: _Clock
    escalate: _Clock
    next_day: bool = False  # all of it is on the day after the session
    escalate_next_day: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if clock(self.expected) > clock(self.sla):
            raise ValueError("expected is after sla")
        if not self.escalate_next_day and clock(self.sla) > clock(self.escalate):
            raise ValueError("sla is after escalate")
        return self


class PollFeed(ConfigModel):
    max_age_minutes: PositiveInt
    active_from: _Clock
    active_to: _Clock

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if clock(self.active_from) >= clock(self.active_to):
            raise ValueError("active_from is not before active_to")
        return self


class Freshness(ConfigModel):
    session: dict[str, SessionFeed]
    poll: dict[str, PollFeed]

    @model_validator(mode="after")
    def _one_kind_per_feed(self) -> Self:
        both = sorted(self.session.keys() & self.poll.keys())
        if both:
            raise ValueError(f"feeds listed as both session and poll: {both}")
        return self


class DqConfig(ConfigModel):
    eq_eod: EqEodChecks
    fo_eod: FoEodChecks
    eq_size: EqSizeChecks
    corporate_action: CorporateActionChecks
    fundamentals: FundamentalsChecks
    raw_audit: RawAudit
    freshness: Freshness


def load_dq(config_dir: Path) -> DqConfig:
    return load_yaml_model(config_dir / "dq.yaml", DqConfig)
