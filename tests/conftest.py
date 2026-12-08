from __future__ import annotations

from pathlib import Path

import pytest

from bt.common.calendars import ExpiryCalendar, TradingCalendar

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
