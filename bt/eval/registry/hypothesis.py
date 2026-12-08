"""The hypothesis a researcher registers before the first backtest (spec 08 s8.2).

The file is frozen at registration: the registry keeps its content hash and refuses a
different text under the same id. A changed idea is a new hypothesis.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bt.common.errors import ConfigError
from bt.common.hashing import hash_object

MIN_VAULT_MONTHS = 12
DEFAULT_VAULT_MONTHS = 18

_TEXT_FIELDS = (
    "title",
    "author",
    "economic_rationale",
    "universe",
    "signal_definition",
    "primary_metric",
    "benchmark",
    "execution",
    "kill_criteria",
)


class DataPeriod(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dev_start: dt.date
    dev_end: dt.date | Literal["auto"] = "auto"  # auto: up to the start of the vault
    vault_months: int = Field(DEFAULT_VAULT_MONTHS, ge=MIN_VAULT_MONTHS)


class Hypothesis(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    hypothesis_id: str = Field(pattern=r"^H-[A-Z0-9]+-[0-9]{4}$")
    title: str
    family: str = Field(pattern=r"^[a-z0-9_]+$")  # trials are counted over the family
    author: str
    economic_rationale: str
    universe: str
    signal_definition: str
    horizon_days: int = Field(ge=1)
    expected_sign: Literal["positive", "negative"]
    primary_metric: str
    benchmark: str
    execution: str
    planned_variants: dict[str, list[Any]] = Field(default_factory=dict)
    max_trials: int = Field(ge=1)
    data_period: DataPeriod
    kill_criteria: str
    related_literature: list[str] = Field(default_factory=list)
    derived_from: str | None = None

    @field_validator(*_TEXT_FIELDS)
    @classmethod
    def _filled_in(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("must not be empty")
        if text.startswith("<") and text.endswith(">"):
            raise ValueError("still holds the template's placeholder")
        return text

    def content_hash(self) -> str:
        return hash_object(self.model_dump(mode="json"))


def load_hypothesis(path: Path) -> Hypothesis:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read hypothesis file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"hypothesis file {path} must be a mapping")
    try:
        return Hypothesis.model_validate(raw)
    except ValueError as exc:
        raise ConfigError(f"hypothesis file {path} is not valid: {exc}") from exc
