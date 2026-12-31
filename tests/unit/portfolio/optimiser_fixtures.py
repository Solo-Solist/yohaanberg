"""A synthetic trading day for the optimiser tests."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from functools import cache

import numpy as np

from bt.common.config import RiskConfig, load_config
from bt.costs.model import CostModel
from bt.portfolio.config import load_optimiser
from bt.portfolio.limits import RiskDay
from bt.portfolio.optimiser import LotSizes
from bt.portfolio.problem import NO_GROUP, Costs, Holdings, Inputs, LegCosts, trade_costs
from bt.portfolio.sizing import Exposure
from bt.portfolio.stress import Market
from bt.risk.model import Snapshot
from bt.risk.replay import Episode
from bt.risk.scenario_config import load_scenarios
from bt.risk.var import Scenarios
from tests.conftest import CONFIG_DIR

CONFIG = load_optimiser(CONFIG_DIR)
RISK = load_config(CONFIG_DIR).risk
LONG_ONLY = RISK.model_copy(update={"book_mode": "long_only"})
SCENARIOS = load_scenarios(CONFIG_DIR)
FULL = Exposure(1.0, 1.0, 1.0)
NAV_INR = 1e10  # 1,000 crore
DAY = dt.date(2026, 6, 1)
SECTORS = 8
N = 60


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


def sample_of(inputs: Inputs, wider: float = 1.0) -> Scenarios:
    """400 days drawn from the risk model, ``wider`` times as volatile."""
    rng, risk = np.random.default_rng(3), inputs.risk
    root = np.linalg.cholesky(risk.factor_covariance)
    factor = wider * rng.standard_normal((400, len(root))) @ root.T
    own = wider * rng.standard_normal((400, len(risk.ids))) * np.sqrt(risk.specific_variance)
    return Scenarios(factor, own, factor, own, np.zeros(400, dtype=int))


def ready(seed: int = 0, risk: RiskConfig = RISK, **changes: object) -> RiskDay:
    """A day on which every measure can be taken, with a book in place."""
    rng = np.random.default_rng(seed)
    inputs = with_book(day(N, seed), seed, size=0.05)
    held = inputs.current
    inputs = replace(inputs, current=replace(held, index=0.6 * held.index))
    names = (*inputs.risk.factors[:-3], "MOMENTUM", "STREV", "RESVOL")
    inputs = replace(
        inputs, risk=replace(inputs.risk, factors=names),
        band=np.where(inputs.fno, np.nan, rng.choice([0.05, 0.1, 0.2], N)),
        business_group=np.where(np.arange(N) % 3 == 0, np.arange(N) // 3 % 4, NO_GROUP),
    )  # fmt: skip
    if risk.book_mode == "long_only":
        weights = inputs.index_weights[:, 0]
        inputs = replace(
            inputs, benchmark=weights, current=Holdings(weights * 0.97, np.zeros(N), np.zeros(1))
        )
    market = Market(
        np.full(N, 3e-4), np.ones(N), 1.5, np.full(1, 5e-5), locked=rng.uniform(0, 0.05, N),
        open_interest=np.where(inputs.fno, rng.uniform(0, 1, N), 0.0),
        macro_beta={k: rng.normal(0, 0.2, N) for k in SCENARIOS.hypothetical.macro.moves},
    )  # fmt: skip
    against = -0.003 * np.sign(held.net)
    growth = np.cumprod(1 + rng.normal(against, 0.02, (12, N)), axis=0) - 1
    episodes = {"S6": Episode(growth, np.zeros(N), np.zeros(N))}
    values = {
        "inputs": inputs, "market": market, "sample": sample_of(inputs), "episodes": episodes,
        "config": SCENARIOS, "risk": risk, **changes,
    }  # fmt: skip
    return RiskDay(**values)  # type: ignore[arg-type]
