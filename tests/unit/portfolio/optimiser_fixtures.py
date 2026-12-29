"""A synthetic trading day for the optimiser tests."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from functools import cache

import numpy as np

from bt.common.config import load_config
from bt.costs.model import CostModel
from bt.portfolio.config import load_optimiser
from bt.portfolio.optimiser import LotSizes
from bt.portfolio.problem import Costs, Holdings, Inputs, LegCosts, trade_costs
from bt.risk.model import Snapshot
from tests.conftest import CONFIG_DIR

CONFIG = load_optimiser(CONFIG_DIR)
RISK = load_config(CONFIG_DIR).risk
LONG_ONLY = RISK.model_copy(update={"book_mode": "long_only"})
NAV_INR = 1e10  # 1,000 crore
DAY = dt.date(2026, 6, 1)
SECTORS = 8


@cache
def cost_model() -> CostModel:
    return CostModel.from_config(CONFIG_DIR)


def snapshot(n: int, rng: np.random.Generator, sector: np.ndarray, sectors: int) -> Snapshot:
    style = rng.standard_normal((n, 3))
    style = (style - style.mean(axis=0)) / style.std(axis=0)
    exposures = np.column_stack([np.ones(n), np.eye(sectors)[sector], style])
    vol = np.array([0.010, *[0.005] * sectors, 0.004, 0.003, 0.004])
    k = len(vol)
    root = rng.standard_normal((k, 3 * k))
    c = root @ root.T
    correlation = 0.8 * np.eye(k) + 0.2 * c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
    return Snapshot(
        0,
        np.arange(n),
        tuple(range(1, n + 1)),
        ("COUNTRY", *[f"SECTOR_{i}" for i in range(sectors)], "BETA", "SIZE", "MOMENTUM"),
        exposures,
        correlation * np.outer(vol, vol),
        rng.uniform(0.012, 0.028, n) ** 2,
        1.0,
        1.0,
    )


def day(
    n: int = 60, seed: int = 0, *, alpha_scale: float = 30e-4, sectors: int = SECTORS
) -> Inputs:
    """Alpha is strong by default (30 bp a day per unit of score), so that limits bind."""
    rng = np.random.default_rng(seed)
    sector = np.arange(n) % sectors
    risk = snapshot(n, rng, sector, sectors)
    cap = np.exp(rng.normal(0, 1, n))
    adv = np.exp(rng.normal(np.log(0.15), 0.8, n))
    fno = rng.random(n) < 0.6
    volatility = np.sqrt(np.diag(risk.covariance()))
    costs = trade_costs(
        cost_model(), DAY, adv=adv, volatility=volatility,
        half_spread=np.full(n, 3e-4), futures_half_spread=np.full(n, 2e-4),
        index_half_spread=np.full(1, 0.5e-4), buckets=["OTHER"] * n, holding=CONFIG.holding,
    )  # fmt: skip
    return Inputs(
        risk=risk,
        alpha=alpha_scale * rng.standard_normal(n),
        beta=1 + 0.2 * risk.exposures[:, -3],
        adv=adv,
        sector=sector,
        fno=fno,
        restricted=np.zeros(n, dtype=bool),
        frozen=np.zeros(n, dtype=bool),
        index_weights=(cap / cap.sum())[:, None],
        margin=np.full(n, 0.25),
        index_margin=np.array([0.15]),
        costs=costs,
        current=Holdings(np.zeros(n), np.zeros(n), np.zeros(1)),
    )


def with_book(inputs: Inputs, seed: int, size: float = 0.02) -> Inputs:
    """The same day with a random book: shares anywhere, futures in F&O names."""
    rng = np.random.default_rng(seed)
    n = len(inputs.alpha)
    cash = np.where(rng.random(n) < 0.4, rng.uniform(0, size, n), 0.0)
    futures = np.where(inputs.fno & (cash == 0), rng.uniform(-size, size / 4, n), 0.0)
    index = np.array([-(cash + futures).sum()])
    return replace(inputs, current=Holdings(cash, futures, index))


def free_of_cost(inputs: Inputs) -> Inputs:
    n, m = len(inputs.alpha), len(inputs.index_margin)
    leg, index = (LegCosts(np.zeros(k), np.zeros(k), np.zeros(k)) for k in (n, m))
    return replace(inputs, costs=Costs(leg, leg, index, 1.5, np.zeros(n), np.zeros(m)))


def lot_sizes(inputs: Inputs, seed: int = 0) -> LotSizes:
    """Shares of 100 to 5,000 rupees, lots of 5 to 10 lakh, an index lot of 17 lakh."""
    rng = np.random.default_rng(seed)
    n = len(inputs.alpha)
    share = rng.uniform(100, 5000, n) / NAV_INR
    lot = np.where(inputs.fno, np.round(rng.uniform(5e5, 1e6, n) / NAV_INR / share) * share, 0.0)
    return LotSizes(share, lot, np.array([17e5 / NAV_INR]), NAV_INR)
