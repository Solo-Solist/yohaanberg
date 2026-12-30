"""Versioned YAML config under ``config/``: strict schemas, fail-fast errors, config hash.

Rules (spec section 1.1): config, not constants; unknown keys are errors; a bad value
fails at load time with ``<file>: <dotted.field.path>: <reason>``.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Hashable
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from bt.common.errors import ConfigError
from bt.common.hashing import canonical_json, hash_object, sha256_file

Fraction = Annotated[float, Field(gt=0, le=1)]
PositiveInt = Annotated[int, Field(gt=0)]


class ConfigModel(BaseModel):
    """Base for every config schema: immutable, strict types, no unknown keys."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


# --------------------------------------------------------------------------- universe


class ResearchUniverse(ConfigModel):
    index_membership: Literal["NIFTY500"]
    include_fno_eligible: bool
    series: Annotated[tuple[str, ...], Field(min_length=1)]


class TradableUniverse(ConfigModel):
    traded_value_median_window_sessions: PositiveInt
    min_median_traded_value_inr: PositiveInt
    min_history_sessions: PositiveInt
    circuit_hit_lookback_sessions: PositiveInt
    max_circuit_hit_ratio: Fraction
    exclude_surveillance: tuple[Literal["ASM", "GSM", "ESM"], ...]


class UniverseConfig(ConfigModel):
    research: ResearchUniverse
    tradable: TradableUniverse


# --------------------------------------------------------------------------- horizons


class HorizonsConfig(ConfigModel):
    horizons_sessions: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    primary_horizon_sessions: PositiveInt
    label_skip_sessions: Annotated[int, Field(ge=1)]
    embargo_extra_sessions: Annotated[int, Field(ge=0)]
    signal_smoothing_half_life_sessions: PositiveInt
    blend_initial: dict[int, float]
    blend_manual_mode: dict[int, float]

    @model_validator(mode="after")
    def _check(self) -> Self:
        horizons = self.horizons_sessions
        if list(horizons) != sorted(set(horizons)):
            raise ValueError("horizons_sessions must be strictly increasing")
        if self.primary_horizon_sessions not in horizons:
            raise ValueError("primary_horizon_sessions must be one of horizons_sessions")
        for name in ("blend_initial", "blend_manual_mode"):
            blend: dict[int, float] = getattr(self, name)
            if set(blend) != set(horizons):
                raise ValueError(f"{name} keys must equal horizons_sessions")
            if any(w < 0 for w in blend.values()):
                raise ValueError(f"{name} weights must be non-negative")
            if abs(sum(blend.values()) - 1.0) > 1e-9:
                raise ValueError(f"{name} weights must sum to 1")
        return self


# ------------------------------------------------------------------------------- risk


class SoftHard(ConfigModel):
    """A limit with an alert level and a blocking level; soft may not exceed hard."""

    soft: Annotated[float, Field(gt=0)]
    hard: Annotated[float, Field(gt=0)]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.soft > self.hard:
            raise ValueError("soft limit must not exceed hard limit")
        return self


class LiquidationConfig(ConfigModel):
    adv_participation: Fraction
    book_fraction: Fraction
    book_max_days: PositiveInt


class Limits(ConfigModel):
    ex_ante_vol_annual: SoftHard
    net_exposure_abs: SoftHard
    predicted_beta_abs: SoftHard
    gross: SoftHard
    single_name_long: SoftHard
    single_name_short: SoftHard
    top10_gross: SoftHard
    sector_net_abs: SoftHard
    sector_gross: SoftHard
    style_exposure_abs_std: SoftHard
    business_group_net_abs: SoftHard
    business_group_gross: SoftHard
    non_fno_gross: SoftHard
    var_1d_99: SoftHard
    cvar_1d_975: SoftHard
    worst_historical_stress: SoftHard
    worst_hypothetical_stress: SoftHard
    margin_utilisation: SoftHard
    days_to_liquidate_name: SoftHard
    liquidation: LiquidationConfig
    ssf_mwpl_no_increase_above: Fraction

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        if self.single_name_long.hard > self.top10_gross.hard:
            raise ValueError("single_name_long.hard exceeds top10_gross.hard")
        if self.margin_utilisation.hard > 1:
            raise ValueError("margin_utilisation.hard must be <= 1")
        return self


class LongOnlyLimits(ConfigModel):
    tracking_error_annual: SoftHard
    active_beta_abs_hard: Fraction
    gross_hard: Annotated[float, Field(gt=0, le=1)]
    overlay_gross_hard: Annotated[float, Field(ge=0, le=1)]
    single_name_active_abs: SoftHard


class VolatilityScaleConfig(ConfigModel):
    realised_sessions: Annotated[int, Field(ge=2)]
    realised_weight: Annotated[float, Field(ge=0, le=1)]
    smoothing: Fraction  # weight of today's value
    lowest: Fraction


class SleeveConfig(ConfigModel):
    window_sessions: PositiveInt
    half_life: PositiveInt
    max_weight_change: Fraction
    drawdown_floor_fraction_of_hwm: Annotated[float, Field(gt=0, lt=1)]


class SizingConfig(ConfigModel):
    kelly_fraction_ceiling: Annotated[float, Field(gt=0, lt=1)]  # never full Kelly
    drawdown_floor_fraction_of_hwm: Annotated[float, Field(gt=0, lt=1)]
    drawdown_lowest_multiplier: Fraction
    volatility_scale: VolatilityScaleConfig
    sleeves: SleeveConfig


class K0Ticket(ConfigModel):
    max_price_deviation: Fraction
    max_signal_age_minutes: PositiveInt


class K1SleeveIntraday(ConfigModel):
    pnl_sigma_multiple: Annotated[float, Field(gt=0)]
    position_mismatch_seconds: PositiveInt
    stale_quote_seconds: PositiveInt
    stale_quote_held_fraction: Fraction
    urgent_fill_fraction: Fraction
    urgent_fill_from: dt.time


class K2BookIntraday(ConfigModel):
    loss_nav: Fraction
    loss_daily_vol_multiple: Annotated[float, Field(gt=0)]
    india_vix_intraday_jump: Annotated[float, Field(gt=0)]


class K3Drawdown(ConfigModel):
    drawdown_from_hwm: Fraction
    gross_multiplier: Fraction


class K4Drawdown(ConfigModel):
    drawdown_from_hwm: Fraction
    var_red_day_loss_nav: Fraction


class KillLadder(ConfigModel):
    warning_loss_nav: Fraction
    k0_ticket: K0Ticket
    k1_sleeve_intraday: K1SleeveIntraday
    k2_book_intraday: K2BookIntraday
    k3_drawdown: K3Drawdown
    k4_drawdown: K4Drawdown

    @model_validator(mode="after")
    def _escalating(self) -> Self:
        if self.k3_drawdown.drawdown_from_hwm >= self.k4_drawdown.drawdown_from_hwm:
            raise ValueError("k3_drawdown must trigger before k4_drawdown")
        if self.warning_loss_nav >= self.k2_book_intraday.loss_nav:
            raise ValueError("the warning must come before k2_book_intraday")
        return self


class TicketConfig(ConfigModel):
    max_per_day: PositiveInt
    max_price_deviation_futures: Fraction
    crossing: Fraction
    max_order_inr: PositiveInt
    max_order_nav: Fraction
    max_order_shares: PositiveInt


class RiskConfig(ConfigModel):
    book_mode: Literal["neutral", "long_only"]
    limits: Limits
    long_only: LongOnlyLimits
    sizing: SizingConfig
    tickets: TicketConfig
    kill_ladder: KillLadder

    @model_validator(mode="after")
    def _floor_consistent_with_kills(self) -> Self:
        floor_dd = 1 - self.sizing.drawdown_floor_fraction_of_hwm
        if self.kill_ladder.k4_drawdown.drawdown_from_hwm > floor_dd:
            raise ValueError("k4 drawdown must not exceed the drawdown floor (1 - floor fraction)")
        return self


# ----------------------------------------------------------------------------- loader


class _UniqueKeyLoader(yaml.CSafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of keeping the last one. The one
    in C is ten times as fast, and a job reads thirty files."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _format_errors(path: Path, exc: ValidationError) -> str:
    lines = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(part) for part in err["loc"]) or "<root>"
        lines.append(f"{path.name}: {loc}: {err['msg']}")
    return "\n".join(lines)


def load_yaml_model[M: ConfigModel](path: Path, model: type[M]) -> M:
    """Parse ``path`` and validate it against ``model``; raise ConfigError with field paths."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError(f"{path.name}: file not found at {path}") from exc
    try:
        raw = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - subclass of SafeLoader
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: <root>: expected a mapping")
    # Validate through canonical JSON so that strict mode applies with JSON semantics:
    # lists fill tuples and ISO strings fill dates, but "0.03" is never read as a number.
    try:
        return model.model_validate_json(canonical_json(raw))
    except ValidationError as exc:
        raise ConfigError(_format_errors(path, exc)) from exc
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path.name}: <root>: {exc}") from exc


class ConfigBundle(ConfigModel):
    """All validated config plus hashes that identify it in run manifests."""

    universe: UniverseConfig
    horizons: HorizonsConfig
    risk: RiskConfig
    file_sha256: dict[str, str]
    config_hash: str


_FILES: dict[str, type[ConfigModel]] = {
    "universe": UniverseConfig,
    "horizons": HorizonsConfig,
    "risk": RiskConfig,
}


def load_config(config_dir: Path) -> ConfigBundle:
    """Load every config file. ``config_hash`` covers validated values, not formatting."""
    parsed: dict[str, ConfigModel] = {}
    file_sha: dict[str, str] = {}
    for name, model in _FILES.items():
        path = config_dir / f"{name}.yaml"
        parsed[name] = load_yaml_model(path, model)
        file_sha[path.name] = sha256_file(path)
    semantic = {name: cfg.model_dump(mode="json") for name, cfg in parsed.items()}
    return ConfigBundle.model_validate(
        {**parsed, "file_sha256": file_sha, "config_hash": hash_object(semantic)}
    )
