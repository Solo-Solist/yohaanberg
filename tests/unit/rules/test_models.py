"""A rule file that contradicts itself must not load."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from bt.common.config import load_yaml_model
from bt.common.errors import ConfigError
from bt.common.rules.models import (
    ChargesFile,
    LimitsFile,
    LotsFile,
    MarginsFile,
    MeasuresFile,
    PriceBandsFile,
    RulesFile,
    SettlementFile,
    Status,
    TicksFile,
    weakest,
)
from tests.conftest import CONFIG_DIR

RULES_DIR = CONFIG_DIR / "market_rules"


def _load(name: str) -> dict:  # type: ignore[type-arg]
    with (RULES_DIR / f"{name}.yaml").open() as fh:
        data = yaml.safe_load(fh)
    assert isinstance(data, dict)
    return data


def _check(tmp_path: Path, name: str, model: type[RulesFile], data: dict) -> None:  # type: ignore[type-arg]
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    load_yaml_model(path, model)


def _charge(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "component": "STT",
        "exchange": "ALL",
        "segments": ["FUT"],
        "side": "SELL",
        "base": "TURNOVER",
        "rate": "0.0002",
        "effective_from": "2024-10-01",
        "effective_to": None,
        "status": "SECONDARY",
        "source": "DOC",
    }
    row.update(overrides)
    return row


def _charges_file(*rows: dict[str, object]) -> dict[str, object]:
    return {
        "sources": {"DOC": "https://example.org/circular.pdf", "MEMORY": "none"},
        "charges": list(rows),
        "no_charge": [],
        "tax_on_charges": [],
    }


def test_the_real_files_load() -> None:
    assert load_yaml_model(RULES_DIR / "charges.yaml", ChargesFile).charges


def test_weakest_status() -> None:
    assert weakest([Status.VERIFIED, Status.SECONDARY]) is Status.SECONDARY
    assert weakest([Status.UNVERIFIED, Status.VERIFIED]) is Status.UNVERIFIED
    assert weakest([Status.ASSUMPTION, Status.UNVERIFIED]) is Status.ASSUMPTION
    assert weakest([Status.VERIFIED]) is Status.VERIFIED


def test_two_rules_for_one_question_must_not_overlap(tmp_path: Path) -> None:
    data = _charges_file(
        _charge(effective_from="2023-04-01", effective_to="2024-10-01", rate="0.000125"),
        _charge(),
    )
    with pytest.raises(ConfigError, match="overlap in time"):
        _check(tmp_path, "charges", ChargesFile, data)


def test_all_exchanges_and_both_sides_count_as_overlap(tmp_path: Path) -> None:
    data = _charges_file(_charge(side="BOTH"), _charge(exchange="NSE", side="BUY"))
    with pytest.raises(ConfigError, match="overlap in time"):
        _check(tmp_path, "charges", ChargesFile, data)
    # Different sides, or back-to-back periods, are fine.
    _check(tmp_path, "charges", ChargesFile, _charges_file(_charge(), _charge(side="BUY")))
    back_to_back = _charges_file(
        _charge(effective_from="2023-04-01", effective_to="2024-09-30"), _charge()
    )
    _check(tmp_path, "charges", ChargesFile, back_to_back)


def test_a_rate_written_as_a_number_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="write the number as text"):
        _check(tmp_path, "charges", ChargesFile, _charges_file(_charge(rate=0.0002)))
    with pytest.raises(ConfigError, match="not a decimal number"):
        _check(tmp_path, "charges", ChargesFile, _charges_file(_charge(rate="two")))
    with pytest.raises(ConfigError, match="not a finite number"):
        _check(tmp_path, "charges", ChargesFile, _charges_file(_charge(rate="NaN")))
    with pytest.raises(ConfigError, match="less than 1"):
        _check(tmp_path, "charges", ChargesFile, _charges_file(_charge(rate="2")))


def test_every_rule_names_a_listed_source(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="source 'NOWHERE' is not in sources"):
        _check(tmp_path, "charges", ChargesFile, _charges_file(_charge(source="NOWHERE")))


def test_a_verified_rule_needs_a_document(tmp_path: Path) -> None:
    data = _charges_file(_charge(status="VERIFIED", source="MEMORY"))
    with pytest.raises(ConfigError, match="VERIFIED rule needs a document URL"):
        _check(tmp_path, "charges", ChargesFile, data)
    _check(tmp_path, "charges", ChargesFile, _charges_file(_charge(status="VERIFIED")))


def test_dates_in_the_wrong_order_are_refused(tmp_path: Path) -> None:
    data = _charges_file(_charge(effective_to="2024-09-30"))
    with pytest.raises(ConfigError, match="effective_from must not be after effective_to"):
        _check(tmp_path, "charges", ChargesFile, data)


def test_no_charge_cannot_contradict_a_row(tmp_path: Path) -> None:
    data = _charges_file(_charge())
    data["no_charge"] = [{"component": "STT", "segments": ["FUT"], "status": "UNVERIFIED"}]
    with pytest.raises(ConfigError, match="no_charge lists STT"):
        _check(tmp_path, "charges", ChargesFile, data)


def test_unknown_keys_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="rebate"):
        _check(tmp_path, "charges", ChargesFile, _charges_file(_charge(rebate="0.1")))


def test_settlement_file_checks(tmp_path: Path) -> None:
    data = _load("settlement")
    _check(tmp_path, "settlement", SettlementFile, data)

    broken = _load("settlement")
    broken["cash"][0]["effective_to"] = "2022-02-25"
    with pytest.raises(ConfigError, match="cash: rules CASH-T2 and CASH-T1-PHASE-IN overlap"):
        _check(tmp_path, "settlement", SettlementFile, broken)

    broken = _load("settlement")
    del broken["cash"][1]["days_after_migration"]
    with pytest.raises(ConfigError, match="days_after_migration"):
        _check(tmp_path, "settlement", SettlementFile, broken)

    broken = _load("settlement")
    broken["derivatives_cash"][0]["id"] = "CASH-T2"
    with pytest.raises(ConfigError, match="unique across the file"):
        _check(tmp_path, "settlement", SettlementFile, broken)

    broken = _load("settlement")
    broken["index_derivative_settlement"][0]["mode"] = "PER_SECURITY"
    with pytest.raises(ConfigError, match="cannot be PER_SECURITY"):
        _check(tmp_path, "settlement", SettlementFile, broken)

    broken = _load("settlement")
    broken["cash"][0]["id"] = "cash t2"
    with pytest.raises(ConfigError, match=r"cash\.0\.id"):
        _check(tmp_path, "settlement", SettlementFile, broken)


def test_tick_slabs_must_rise_and_end_open(tmp_path: Path) -> None:
    def with_slabs(
        slabs: list[dict[str, object]], reference: str = "PREV_MONTH_LAST_CLOSE"
    ) -> dict:  # type: ignore[type-arg]
        data = _load("ticks")
        data["regimes"] = [dict(data["regimes"][-1], slabs=slabs, reference=reference)]
        return data

    good = [{"upto": "250", "tick": "0.01"}, {"upto": None, "tick": "0.05"}]
    _check(tmp_path, "ticks", TicksFile, with_slabs(good))
    with pytest.raises(ConfigError, match="last slab has upto: null"):
        _check(tmp_path, "ticks", TicksFile, with_slabs([{"upto": "250", "tick": "0.01"}]))
    falling = [
        {"upto": "1000", "tick": "0.05"},
        {"upto": "250", "tick": "0.01"},
        {"upto": None, "tick": "0.10"},
    ]
    with pytest.raises(ConfigError, match="rising price order"):
        _check(tmp_path, "ticks", TicksFile, with_slabs(falling))
    with pytest.raises(ConfigError, match="exactly one slab"):
        _check(tmp_path, "ticks", TicksFile, with_slabs(good, reference="NONE"))

    twice = _load("ticks")
    twice["regimes"].append(dict(twice["regimes"][0], id="TICK-AGAIN"))
    with pytest.raises(ConfigError, match="overlap in time for"):
        _check(tmp_path, "ticks", TicksFile, twice)
    same_id = _load("ticks")
    same_id["regimes"].append(
        dict(
            same_id["regimes"][0],
            kinds=["ETF"],
            effective_to="2009-12-31",
            effective_from="2009-01-01",
        )
    )
    with pytest.raises(ConfigError, match="appears twice"):
        _check(tmp_path, "ticks", TicksFile, same_id)


def test_circuit_breaker_tables_must_be_ordered(tmp_path: Path) -> None:
    data = _load("price_bands")
    _check(tmp_path, "price_bands", PriceBandsFile, data)

    broken = _load("price_bands")
    broken["circuit_breakers"][0]["levels"].reverse()
    with pytest.raises(ConfigError, match="rising trigger order"):
        _check(tmp_path, "price_bands", PriceBandsFile, broken)

    broken = _load("price_bands")
    broken["circuit_breakers"][0]["levels"][0]["windows"].reverse()
    with pytest.raises(ConfigError, match="last window has before: null"):
        _check(tmp_path, "price_bands", PriceBandsFile, broken)

    broken = _load("price_bands")
    windows = broken["circuit_breakers"][0]["levels"][0]["windows"]
    windows[0]["before"], windows[1]["before"] = windows[1]["before"], windows[0]["before"]
    with pytest.raises(ConfigError, match="rising time order"):
        _check(tmp_path, "price_bands", PriceBandsFile, broken)

    broken = _load("price_bands")
    broken["circuit_breakers"][0]["levels"][0]["windows"][0]["before"] = 1300
    with pytest.raises(ConfigError, match="write the time as text"):
        _check(tmp_path, "price_bands", PriceBandsFile, broken)


def test_margin_conditions_carry_their_threshold(tmp_path: Path) -> None:
    broken = _load("margins")
    del broken["extreme_loss"][1]["otm_fraction"]
    with pytest.raises(ConfigError, match="otm_fraction is set exactly"):
        _check(tmp_path, "margins", MarginsFile, broken)
    broken = _load("margins")
    broken["extreme_loss"][0]["min_months"] = 9
    with pytest.raises(ConfigError, match="min_months is set exactly"):
        _check(tmp_path, "margins", MarginsFile, broken)


def test_a_measure_cannot_start_before_the_registry(tmp_path: Path) -> None:
    broken = _load("measures")
    broken["measures"][0]["effective_from"] = "2009-06-01"
    with pytest.raises(ConfigError, match="starts before known_from"):
        _check(tmp_path, "measures", MeasuresFile, broken)


def test_limit_rows_are_checked(tmp_path: Path) -> None:
    _check(tmp_path, "limits", LimitsFile, _load("limits"))

    broken = _load("limits")
    del broken["position_limits"][0]["inr"]
    with pytest.raises(ConfigError, match="needs inr, fraction or both"):
        _check(tmp_path, "limits", LimitsFile, broken)

    broken = _load("limits")
    broken["position_limits"][0]["entities"] = ["ANY", "CLIENT"]
    with pytest.raises(ConfigError, match="ANY stands alone"):
        _check(tmp_path, "limits", LimitsFile, broken)

    # A second single-stock rule for clients in the same period.
    broken = _load("limits")
    extra = dict(broken["position_limits"][-1], id="LIM-STOCK-CLIENT", entities=["CLIENT"])
    broken["position_limits"].append(extra)
    with pytest.raises(ConfigError, match="LIM-STOCK-10 and LIM-STOCK-CLIENT overlap"):
        _check(tmp_path, "limits", LimitsFile, broken)

    broken = _load("limits")
    broken["ban"][0]["exit_fraction"] = "0.95"
    with pytest.raises(ConfigError, match="exit_fraction must be below enter_fraction"):
        _check(tmp_path, "limits", LimitsFile, broken)


def test_contract_value_range_is_ordered(tmp_path: Path) -> None:
    broken = _load("lots")
    broken["index_contract_value"][0]["min_inr"] = 2500000
    with pytest.raises(ConfigError, match="min_inr must not exceed max_inr"):
        _check(tmp_path, "lots", LotsFile, broken)


def test_decimal_values_are_exact() -> None:
    charges = load_yaml_model(RULES_DIR / "charges.yaml", ChargesFile)
    rates = {row.rule_id: row.rate for row in charges.charges}
    assert rates["EXCHANGE_TXN/NSE/FUT/BOTH/2026-03-01"] == Decimal("0.000018299")
    assert str(rates["STT/ALL/FUT/SELL/2023-04-01"]) == "0.000125"
