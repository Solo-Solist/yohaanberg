from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from bt.common.config import (
    HorizonsConfig,
    RiskConfig,
    SoftHard,
    load_config,
    load_yaml_model,
)
from bt.common.errors import ConfigError
from tests.conftest import CONFIG_DIR


@pytest.fixture
def cfg_dir(tmp_path: Path) -> Path:
    for name in ("universe.yaml", "horizons.yaml", "risk.yaml"):
        shutil.copy(CONFIG_DIR / name, tmp_path / name)
    return tmp_path


def _edit(path: Path, mutate: object) -> None:
    data = yaml.safe_load(path.read_text())
    mutate(data)  # type: ignore[operator]
    path.write_text(yaml.safe_dump(data))


def test_repo_config_loads_and_matches_the_decision_register() -> None:
    cfg = load_config(CONFIG_DIR)
    # README R3 / spec 04 D1
    assert cfg.universe.tradable.traded_value_median_window_sessions == 63
    assert cfg.universe.tradable.min_median_traded_value_inr == 10 * 10_000_000
    assert cfg.universe.tradable.min_history_sessions == 240
    assert cfg.universe.tradable.max_circuit_hit_ratio == 0.20
    assert set(cfg.universe.tradable.exclude_surveillance) == {"ASM", "GSM"}
    # README R10
    assert cfg.horizons.horizons_sessions == (5, 21, 63)
    assert cfg.horizons.blend_initial == {5: 0.2, 21: 0.6, 63: 0.2}
    assert cfg.horizons.blend_manual_mode[5] == 0.1  # README R21
    # README R7 / spec 07 s6.1
    assert cfg.risk.limits.single_name_long == SoftHard(soft=0.03, hard=0.04)
    assert cfg.risk.limits.single_name_short == SoftHard(soft=0.02, hard=0.03)
    assert cfg.risk.limits.gross == SoftHard(soft=1.60, hard=1.80)
    assert cfg.risk.kill_ladder.k3_drawdown.drawdown_from_hwm == 0.10
    assert cfg.risk.kill_ladder.k4_drawdown.drawdown_from_hwm == 0.15
    assert len(cfg.config_hash) == 64
    assert set(cfg.file_sha256) == {"universe.yaml", "horizons.yaml", "risk.yaml"}


def test_hash_ignores_formatting_but_not_values(cfg_dir: Path) -> None:
    base = load_config(cfg_dir)
    risk = cfg_dir / "risk.yaml"
    risk.write_text("# a new comment\n" + risk.read_text())
    reformatted = load_config(cfg_dir)
    assert reformatted.config_hash == base.config_hash
    assert reformatted.file_sha256["risk.yaml"] != base.file_sha256["risk.yaml"]

    _edit(risk, lambda d: d["limits"]["gross"].update(hard=1.79))
    assert load_config(cfg_dir).config_hash != base.config_hash


@pytest.mark.parametrize(
    ("file", "mutate", "expected"),
    [
        (
            "risk.yaml",
            lambda d: d["limits"]["single_name_long"].update(hard=0.01),
            "risk.yaml: limits.single_name_long: Value error, soft limit must not exceed hard",
        ),
        (
            "risk.yaml",
            lambda d: d["limits"]["gross"].update(soft="1.6"),
            "risk.yaml: limits.gross.soft: Input should be a valid number",
        ),
        (
            "risk.yaml",
            lambda d: d["limits"].update(typo_limit={"soft": 1, "hard": 2}),
            "risk.yaml: limits.typo_limit: Extra inputs are not permitted",
        ),
        (
            "risk.yaml",
            lambda d: d["limits"].pop("var_1d_99"),
            "risk.yaml: limits.var_1d_99: Field required",
        ),
        (
            "risk.yaml",
            lambda d: d.update(book_mode="market_neutral"),
            "risk.yaml: book_mode: Input should be 'neutral' or 'long_only'",
        ),
        (
            "risk.yaml",
            lambda d: d["kill_ladder"]["k3_drawdown"].update(drawdown_from_hwm=0.2),
            "k3_drawdown must trigger before k4_drawdown",
        ),
        (
            "risk.yaml",
            lambda d: d["kill_ladder"].update(warning_loss_nav=0.015),
            "the warning must come before k2_book_intraday",
        ),
        (
            "horizons.yaml",
            lambda d: d["blend_initial"].update({5: 0.3}),
            "horizons.yaml: <root>: Value error, blend_initial weights must sum to 1",
        ),
        (
            "horizons.yaml",
            lambda d: d.update(primary_horizon_sessions=10),
            "primary_horizon_sessions must be one of horizons_sessions",
        ),
        (
            "universe.yaml",
            lambda d: d["tradable"].update(max_circuit_hit_ratio=1.5),
            "tradable.max_circuit_hit_ratio: Input should be less than or equal to 1",
        ),
        (
            "universe.yaml",
            lambda d: d["tradable"].update(min_history_sessions=240.5),
            "universe.yaml: tradable.min_history_sessions: Input should be a valid integer",
        ),
    ],
)
def test_invalid_config_fails_fast_with_field_path(
    cfg_dir: Path, file: str, mutate: object, expected: str
) -> None:
    _edit(cfg_dir / file, mutate)
    with pytest.raises(ConfigError) as err:
        load_config(cfg_dir)
    assert expected in str(err.value)


def test_missing_file_malformed_yaml_and_duplicate_keys(cfg_dir: Path) -> None:
    (cfg_dir / "risk.yaml").unlink()
    with pytest.raises(ConfigError, match=r"risk\.yaml: file not found"):
        load_config(cfg_dir)

    bad = cfg_dir / "horizons.yaml"
    bad.write_text("horizons_sessions: [5, 21\n")
    with pytest.raises(ConfigError, match=r"horizons\.yaml: invalid YAML"):
        load_yaml_model(bad, HorizonsConfig)

    bad.write_text("- just\n- a list\n")
    with pytest.raises(ConfigError, match=r"<root>: expected a mapping"):
        load_yaml_model(bad, HorizonsConfig)

    dup = cfg_dir / "dup.yaml"
    dup.write_text("book_mode: neutral\nbook_mode: long_only\n")
    with pytest.raises(ConfigError, match="duplicate key 'book_mode'"):
        load_yaml_model(dup, RiskConfig)

    dup.write_text("blend_initial:\n  5: 0.2\n  '5': 0.3\n")
    with pytest.raises(ConfigError, match="duplicate key after normalisation"):
        load_yaml_model(dup, HorizonsConfig)


def test_config_is_immutable() -> None:
    cfg = load_config(CONFIG_DIR)
    with pytest.raises(Exception, match="frozen"):
        cfg.risk.limits.gross.hard = 9.9  # type: ignore[misc]
