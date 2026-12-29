from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from bt.common.calendars import ExpiryCalendar, TradingCalendar
from bt.eval.registry import Hypothesis, InMemoryRegistry, use_registry

REPO = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO / "config"
CALENDARS_DIR = CONFIG_DIR / "calendars"
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def nse() -> TradingCalendar:
    return TradingCalendar.from_seed(CALENDARS_DIR, "NSE")


@pytest.fixture(scope="session")
def expiry_calendar() -> ExpiryCalendar:
    return ExpiryCalendar.from_seed(CALENDARS_DIR)


def test_hypothesis(hypothesis_id: str, **changes: Any) -> Hypothesis:
    """A filled-in hypothesis for tests; ``changes`` override single fields."""
    fields: dict[str, Any] = {
        "hypothesis_id": hypothesis_id,
        "title": "Test hypothesis",
        "family": "test_family",
        "author": "test",
        "economic_rationale": "Synthetic data; there is no rationale to defend.",
        "universe": "synthetic",
        "signal_definition": "Weights given by the test.",
        "horizon_days": 1,
        "expected_sign": "positive",
        "primary_metric": "net_sharpe",
        "benchmark": "none",
        "execution": "OPEN_NEXT",
        "max_trials": 100_000,
        "data_period": {"dev_start": dt.date(2010, 1, 1)},
        "kill_criteria": "None; a fixture.",
    }
    return Hypothesis.model_validate({**fields, **changes})


test_hypothesis.__test__ = False  # type: ignore[attr-defined]

# Registered far in the future, so that the 18-month vault (2028-07..2029-12) is clear
# of every synthetic date a test uses.
TEST_REGISTERED_ON = dt.date(2030, 1, 1)
TEST_HYPOTHESES = ("H-TEST-0001", "H-TEST-0002", "H-NULL-0001")


@pytest.fixture(autouse=True)
def trial_registry() -> Iterator[InMemoryRegistry]:
    """Every test runs with an in-memory trial registry that knows the test hypotheses:
    the engines refuse to run without one."""
    registry = InMemoryRegistry()
    for hypothesis_id in TEST_HYPOTHESES:
        registry.register(test_hypothesis(hypothesis_id), TEST_REGISTERED_ON)
    with use_registry(registry):
        yield registry
