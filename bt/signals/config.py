"""Schema of ``config/members.yaml``: the ML members of spec 04 s4.5 and the rule that
lets one into the blend (T14)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model

SESSIONS_PER_YEAR = 252


class WindowConfig(ConfigModel):
    min_train_sessions: Annotated[int, Field(ge=7 * SESSIONS_PER_YEAR)]
    validation_sessions: Annotated[int, Field(ge=2 * SESSIONS_PER_YEAR)]


class GBDTConfig(ConfigModel):
    num_leaves: Annotated[int, Field(ge=2)]
    max_depth: PositiveInt
    learning_rate: Annotated[float, Field(gt=0, le=1)]
    max_rounds: Annotated[int, Field(gt=0, le=3000)]
    early_stopping_rounds: PositiveInt
    min_data_in_leaf: PositiveInt
    feature_fraction: Fraction
    bagging_fraction: Fraction
    bagging_freq: Annotated[int, Field(ge=0)]
    lambda_l2: Annotated[float, Field(ge=0)]
    monotone: dict[str, Literal[1, -1]]
    seed: int
    num_threads: PositiveInt


class RankConfig(ConfigModel):
    relevance_levels: Annotated[int, Field(ge=2, le=31)]
    truncation_level: PositiveInt
    ndcg_at: PositiveInt


class MLPConfig(ConfigModel):
    hidden: Annotated[tuple[PositiveInt, ...], Field(min_length=1, max_length=3)]
    dropout: Annotated[float, Field(ge=0, lt=1)]
    l1_first_layer: Annotated[float, Field(ge=0)]
    learning_rate: Annotated[float, Field(gt=0, le=1)]
    loss: Literal["ic", "mse"]
    max_epochs: PositiveInt
    patience_epochs: PositiveInt
    batch_norm_momentum: Annotated[float, Field(gt=0, le=1)]
    seeds: PositiveInt
    first_seed: Annotated[int, Field(ge=0)]


class PromotionConfig(ConfigModel):
    since: dt.date
    min_ir_gain: Annotated[float, Field(ge=0.10)]
    max_p_value: Annotated[float, Field(gt=0, le=0.10)]
    max_pbo: Annotated[float, Field(ge=0, le=0.20)]
    bootstrap_block_sessions: PositiveInt
    bootstrap_draws: Annotated[int, Field(ge=1000)]
    bootstrap_seed: int


class MembersConfig(ConfigModel):
    window: WindowConfig
    gbdt: GBDTConfig
    rank: RankConfig
    mlp: MLPConfig
    promotion: PromotionConfig


def load_members(config_dir: Path) -> MembersConfig:
    return load_yaml_model(config_dir / "members.yaml", MembersConfig)
