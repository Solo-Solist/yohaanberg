from __future__ import annotations

import pytest

from bt.common.rules import MarketRules
from bt.costs.model import CostModel
from tests.conftest import CONFIG_DIR


@pytest.fixture(scope="session")
def rules() -> MarketRules:
    return MarketRules.from_config(CONFIG_DIR)


@pytest.fixture(scope="session")
def cost_model(rules: MarketRules) -> CostModel:
    return CostModel.from_config(CONFIG_DIR, rules)
