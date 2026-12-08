# 08 - Backtesting Engine, Validation and Overfitting Controls, Research Workflow

Status: research draft for master spec. Date: 2026-12-08. Scope: daily/weekly cross-sectional NSE/BSE equity strategies and NSE F&O (index and stock futures/options) strategies. Intraday execution research is out of scope except where it feeds fill/cost models.

Conventions used below: `t` = trading day index; "decision time" = the IST timestamp at which a strategy is allowed to compute targets; "knowledge time" (`knowledge_ts`) = the earliest IST timestamp at which a datum was actually available to us (or to the market, for vendor PIT data). All returns are simple returns unless stated. `A` = periods per year (252 for daily, 52 weekly, 12 monthly). Items marked UNVERIFIED were not confirmed from a primary page during this research and must be checked by the implementer before hard-coding.

---

## 1. Decisions (summary)

| ID | Decision | Rationale |
|---|---|---|
| D1 | Build two engines over one shared core: (a) a **vectorised research engine** (weights matrix in, returns out, Moonshot-style) for fast signal iteration and CPCV/PBO grids; (b) an **event-driven daily-bar engine** that is the system of record for any strategy at stage S3 (validation) and beyond. | Vectorised is 100-1000x faster for grids of trials (needed to record every trial for DSR/PBO). Event-driven is needed for orders, partial fills, circuit locks, T+1 cash, margin, expiry, lot sizes, corporate actions on positions. LEAN, NautilusTrader and vectorbt all separate these concerns in some form. |
| D2 | Do **not** adopt LEAN or NautilusTrader as the core engine; borrow their patterns (single-threaded deterministic kernel, message/event ordering, pluggable fill/fee/slippage/margin models, backtest-live code parity). Revisit NautilusTrader if intraday strategies are added. | India-specific rules (dynamic F&O bands, SEBI rule changes by date, STT schedule, physical settlement, lot-size revisions) must be first-class and date-versioned; both frameworks would need deep adapters. Nautilus explicitly has no native next-bar-open fill mode for bars and warns of lookahead when using the current bar's open. |
| D3 | Default execution assumption for daily strategies: **decide after close of day t using data with knowledge_ts <= decision_ts; execute on day t+1** at a configurable price: `VWAP_t+1` (default, with impact), `OPEN_t+1` (auction), or `CLOSE_t+1` (MOC). Same-bar close execution (`CLOSE_t`) is disallowed except as a labelled diagnostic. | Same-close fills are the single largest source of backtest inflation for short-horizon signals (Luo et al.: one-day reversal Sharpe 1.4 at same close vs 0.3 at next open). backtrader labels cheat-on-close "not realistic". |
| D4 | All market-structure rules (lot size, price bands, tick, expiry weekday, settlement cycle, STT/charges, margin parameters, position limits) live in a **date-versioned `MarketRules` registry** queried as-of the simulated date. | Rules changed many times: T+1 phased from 2022-02-25 to 2023-01-27; F&O band flexing changed 2024-06-03 to 2024-10-21; index contract size, weekly expiry and ELM changed 2024-11-20/21; STT on F&O raised 2024-10-01 and again 2026-04-01. |
| D5 | **Every backtest run is a registered trial.** The engine refuses to run without a `hypothesis_id`; it logs config, code SHA, data snapshot ID, and the full daily return series to the trial registry (MLflow backend). | DSR, PBO, MinBTL and SPA all require the true number of trials and the trial return matrix. The False Strategy Theorem implies that unreported trials make any reported Sharpe uninterpretable. |
| D6 | Validation = nested purged CV + walk-forward + overfitting statistics (DSR, PBO via CSCV, MinBTL, Hansen SPA) + robustness battery + a **one-shot holdout vault** + paper trading. Gates are numeric (Section 5.3). | Institutional standard per López de Prado / Bailey et al., Harvey-Liu-Zhu, White/Hansen. |
| D7 | Primary portfolio statistic for gates: **net-of-all-costs** Sharpe (long-short / absolute) or Information Ratio vs the declared benchmark (long-only). Gross numbers are reported but never gated. | Strategies must make money after costs. |
| D8 | Governance: SR 11-7-lite model risk management (inventory, tiering, independent effective challenge, ongoing monitoring, outcomes analysis). Note: US agencies issued revised MRM guidance dated 2026-04-17; principles are unchanged (conceptual soundness, outcomes analysis, ongoing monitoring, effective challenge). | Small team; one person must never be sole author and sole approver of a live model. |

---

## 2. Review of existing backtester designs (what to borrow)

| System | Paradigm | What it does well | What to borrow / avoid |
|---|---|---|---|
| QuantConnect LEAN | Event-driven, C# core, Python algos | Streaming "time frontier" (algo cannot see data past current time); fixed per-timeslice event sequence (26 steps: scheduled events, time/slice update, symbol changes, universe additions, data, then settlement, dividends, splits, consolidators, then universe selection and Alpha/Portfolio Construction/Risk/Execution models); handlers `OnDividends`, `OnSplits`, `OnDelistings`, `OnSecuritiesChanged`. | Borrow: explicit, documented intra-step event order; corporate actions as events; Alpha -> Portfolio Construction -> Risk -> Execution pipeline. |
| NautilusTrader | Event-driven, Rust core, single-threaded kernel, MessageBus | Same kernel for backtest, sandbox and live ("The kernel owns the shared trading core"); DataEngine, ExecutionEngine, RiskEngine, Cache, Portfolio components; bars converted to O-H-L-C synthetic ticks (optional adaptive ordering); bar `ts_init` must be the close of the interval "prevents the complete bar from becoming visible before it formed". | Borrow: backtest/paper/live share one code path differing only in adapters; timestamp discipline (`ts_event` vs `ts_init`/knowledge_ts); RiskEngine pre-trade checks. Avoid: intraday-tick granularity complexity for daily strategies. |
| Zipline-reloaded | Event-driven (minute/daily), Pipeline API | Volume-capped fills: `VolumeShareSlippage` default `volume_limit=0.025`, `price_impact=0.1`, price moves by `price_impact * volume_share^2`; unfilled remainder carried to next bar; `FixedBasisPointsSlippage` default 5 bps with 10% volume cap. | Borrow: participation cap with partial-fill carry-over. Replace quadratic impact with square-root impact (Section 3.6). |
| backtrader | Event-driven | Explicit flags for cheat-on-open (order at bar close, executed at next open) and cheat-on-close ("not realistic"); percentage/fixed slippage with `slip_open`, `slip_limit`, `slip_match`. | Borrow: make any optimistic execution assumption an explicit, logged flag that blocks promotion. |
| vectorbt / vectorbt PRO | Vectorised (numba), plus `from_order_func` event-style callbacks | `from_orders`, `from_signals`, `from_order_func`; cash sharing within groups; docs shift signals with `fshift(1)` "Don't look into the future" and note `from_order_func` gives "less risk of exposure to the look-ahead bias". | Borrow: broadcasting of parameter grids for trial matrices; groups with cash sharing. |
| QuantRocket Moonshot | Vectorised DataFrame pipeline | Four hooks: `prices_to_signals` -> `signals_to_target_weights` -> `target_weights_to_positions` (canonical impl `weights.shift()` "Enter the position the day after the signal") -> `positions_to_gross_returns` (`positions.shift()` times `pct_change`). | Adopt this pipeline shape for the vectorised engine, with the lag enforced by the engine rather than left to user code. |
| Qlib backtest | Vectorised/nested executor for A-shares | Exchange object with `limit_threshold` (e.g. 0.095 for China 10% limit), `TopkDropoutStrategy(topk=50, n_drop=5)`; reports `excess_return_without_cost` and `excess_return_with_cost` (mean, std, annualized_return, information_ratio, max_drawdown). | Borrow: always report with-cost and without-cost side by side; limit-hit blocking. Qlib's parameter names deal_price/open_cost/close_cost/min_cost were not confirmed on the page opened (UNVERIFIED). |
| bt (pmorissette) | Vectorised-ish, tree of strategies with algo stacks | Composable algos (`RunMonthly`, `SelectAll`, `WeighEqually`, `Rebalance`); nested strategies in a tree. | Borrow: composable rebalancing "algo stack" for portfolio-of-strategies (sleeves). |

**Recommendation (D1/D2 restated):** a Python package `bt_core` (data portal, MarketRules, CostModel, calendar, corporate-action engine, metrics) used by `bt_vector` (research) and `bt_event` (system of record). Core numerics in numpy/polars with numba where needed. Single-threaded event loop per backtest; parallelism only across trials/folds (process pool).

---

## 3. Architecture and interfaces

### 3.1 Module layout

```
bt_core/
  calendar.py       # NSE/BSE trading calendar, sessions, special sessions (e.g. Muhurat), expiry calendar
  rules.py          # MarketRules: date-versioned lot size, bands, tick, STT/charges, margin params, settlement
  data_portal.py    # PIT access; every read filtered by knowledge_ts <= clock.now
  corp_actions.py   # splits, bonuses, rights, dividends, mergers, symbol changes, delistings
  costs.py          # CostModel (explicit statutory + brokerage) and ImpactModel
  fills.py          # FillModel implementations
  margin.py         # MarginModel (cash equity, futures, options)
  metrics.py        # Section 6 formulas
  validation/       # cv.py (purged k-fold, CPCV), overfit.py (PSR, DSR, MinTRL, MinBTL, PBO), spa.py
  registry.py       # trial registry client (MLflow)
bt_vector/engine.py
bt_event/{engine.py, broker_sim.py, portfolio.py, events.py}
```

### 3.2 Core types (Python signatures)

```python
from dataclasses import dataclass, field
from typing import Protocol, Literal, Mapping, Sequence
from datetime import date, datetime
import pandas as pd

InstrumentId = str            # stable internal ID, never the ticker (tickers change)
Side = Literal["BUY", "SELL"]
ExecStyle = Literal["VWAP_NEXT", "OPEN_NEXT", "CLOSE_NEXT", "LIMIT", "CLOSE_SAME_DIAGNOSTIC"]

@dataclass(frozen=True)
class Instrument:
    id: InstrumentId
    kind: Literal["EQ", "ETF", "IDX_FUT", "STK_FUT", "IDX_OPT", "STK_OPT", "INDEX"]
    underlying: InstrumentId | None
    expiry: date | None
    strike: float | None
    opt_type: Literal["CE", "PE"] | None
    listing_date: date
    delisting_date: date | None

@dataclass(frozen=True)
class OrderIntent:
    instrument: InstrumentId
    target_qty: int | None = None          # absolute target position (preferred)
    delta_qty: int | None = None
    style: ExecStyle = "VWAP_NEXT"
    limit_px: float | None = None
    max_participation: float = 0.05        # fraction of expected day volume
    reason: str = ""                       # "rebalance", "margin_call", "expiry_roll", ...

@dataclass(frozen=True)
class Order:
    id: str; intent: OrderIntent; side: Side; qty: int
    created_ts: datetime; eligible_from_ts: datetime   # must be > decision_ts

@dataclass(frozen=True)
class Fill:
    order_id: str; instrument: InstrumentId; side: Side; qty: int; price: float
    ts: datetime; liquidity_flag: Literal["AUCTION", "CONTINUOUS", "CLOSE", "SETTLEMENT"]
    impact_bps: float; explicit_costs: "CostBreakdown"

@dataclass(frozen=True)
class CostBreakdown:
    brokerage: float; stt: float; exchange_txn: float; sebi_fee: float
    stamp_duty: float; gst: float; dp_charges: float; other: float
    @property
    def total(self) -> float: ...

@dataclass(frozen=True)
class TargetPortfolio:
    asof: datetime
    weights: Mapping[InstrumentId, float] | None = None   # fraction of NAV, signed
    quantities: Mapping[InstrumentId, int] | None = None
    style: ExecStyle = "VWAP_NEXT"
    meta: Mapping[str, object] = field(default_factory=dict)
```

### 3.3 Protocols

```python
class Clock(Protocol):
    def now(self) -> datetime: ...                     # IST, tz-aware
    def session_date(self) -> date: ...
    def phase(self) -> Literal["PRE", "AUCTION", "CONTINUOUS", "CLOSE", "POST", "DECISION"]: ...

class DataPortal(Protocol):
    """Every method filters by knowledge_ts <= clock.now(). Raises LookaheadError on violation."""
    def bars(self, ids: Sequence[InstrumentId], fields: Sequence[str], lookback: int,
             adjusted: Literal["none", "split", "total_return"] = "total_return") -> pd.DataFrame: ...
    def fundamentals(self, ids: Sequence[InstrumentId], fields: Sequence[str],
                     vintage: Literal["as_reported", "latest"] = "as_reported") -> pd.DataFrame: ...
    def universe(self, name: str) -> list[InstrumentId]: ...   # membership as-of now (index, F&O-eligible, liquidity screen)
    def option_chain(self, underlying: InstrumentId, expiry: date | None = None) -> pd.DataFrame: ...
    def snapshot_id(self) -> str: ...                  # immutable data version

class MarketRules(Protocol):
    def lot_size(self, inst: InstrumentId, d: date) -> int: ...
    def tick_size(self, inst: InstrumentId, d: date) -> float: ...
    def price_band(self, inst: InstrumentId, d: date) -> tuple[float, float] | None: ...  # None = dynamic (F&O stocks)
    def settlement_cycle(self, kind: str, d: date) -> int: ...   # 2 before migration date, 1 after (per security)
    def expiry_dates(self, underlying: InstrumentId, d: date) -> list[date]: ...
    def is_physically_settled(self, inst: InstrumentId, d: date) -> bool: ...
    def charges_schedule(self, d: date) -> "ChargesSchedule": ...
    def position_limit(self, inst: InstrumentId, d: date) -> float: ...
    def short_allowed_overnight(self, inst: InstrumentId, d: date) -> bool: ...  # cash equity: False unless SLB

class Strategy(Protocol):
    id: str; hypothesis_id: str
    def on_start(self, ctx: "Context") -> None: ...
    def on_decision(self, ctx: "Context") -> TargetPortfolio | Sequence[OrderIntent] | None: ...
    def on_fill(self, ctx: "Context", fill: Fill) -> None: ...
    def on_corporate_action(self, ctx: "Context", event: "CorpActionEvent") -> None: ...
    def on_end(self, ctx: "Context") -> None: ...

class PortfolioConstructor(Protocol):
    """Turns a TargetPortfolio into OrderIntents: lot rounding, min trade size, turnover limits,
    position limits, cash/margin feasibility, no-trade band."""
    def to_orders(self, target: TargetPortfolio, book: "Portfolio", rules: MarketRules,
                  market: "MarketState") -> list[OrderIntent]: ...

class FillModel(Protocol):
    def fill(self, order: Order, market: "MarketState", rules: MarketRules) -> list[Fill]: ...

class ImpactModel(Protocol):
    def cost_bps(self, inst: InstrumentId, qty: int, side: Side, market: "MarketState") -> float: ...

class CostModel(Protocol):
    def explicit(self, fill_qty: int, fill_px: float, side: Side, inst: Instrument,
                 d: date, rules: MarketRules, is_intraday: bool, is_exercise: bool) -> CostBreakdown: ...

class MarginModel(Protocol):
    def required(self, book: "Portfolio", market: "MarketState", d: date) -> "MarginReq": ...  # initial, maintenance

class BrokerSim(Protocol):
    def submit(self, intent: OrderIntent, decision_ts: datetime) -> Order: ...
    def cancel(self, order_id: str) -> None: ...
    def on_phase(self, phase: str, market: "MarketState") -> list[Fill]: ...

class Portfolio(Protocol):
    def positions(self) -> Mapping[InstrumentId, int]: ...
    def cash(self, kind: Literal["settled", "unsettled", "blocked_margin"]) -> float: ...
    def nav(self, market: "MarketState") -> float: ...
    def apply_fill(self, fill: Fill) -> None: ...
    def apply_corporate_action(self, ev: "CorpActionEvent") -> None: ...
    def settle(self, d: date) -> None: ...

class BacktestEngine(Protocol):
    def run(self, strategy: Strategy, cfg: "BacktestConfig") -> "BacktestResult": ...

@dataclass(frozen=True)
class BacktestConfig:
    hypothesis_id: str; start: date; end: date; initial_nav: float
    universe: str; benchmark: InstrumentId
    fill_model: str = "vwap_next_sqrt_impact"; exec_style: ExecStyle = "VWAP_NEXT"
    cost_multiplier: float = 1.0; delay_days: int = 1          # >= 1 enforced unless diagnostic=True
    decision_time: str = "20:00"                                 # IST; data with knowledge_ts after this waits a day
    diagnostic: bool = False                                     # True => result cannot be used for promotion
    seed: int = 0; data_snapshot_id: str = ""

@dataclass
class BacktestResult:
    run_id: str; returns_net: pd.Series; returns_gross: pd.Series; nav: pd.Series
    weights: pd.DataFrame; trades: pd.DataFrame; costs: pd.DataFrame; margin: pd.Series
    diagnostics: dict; result_hash: str
```

Vectorised engine signature (enforces lag):

```python
def vector_backtest(weights_decided: pd.DataFrame,      # index=decision date t, cols=InstrumentId, signed NAV weights
                    px: "PriceSet",                      # open/vwap/close, total-return adjusted + tradability masks
                    exec_px: Literal["vwap", "open", "close"] = "vwap",
                    delay_days: int = 1,
                    cost: CostModel | None = None, impact: ImpactModel | None = None,
                    tradable_mask: pd.DataFrame | None = None,   # False on circuit lock / suspension / zero volume
                    hypothesis_id: str = "") -> BacktestResult: ...
```

Semantics: positions held over (t+delay, t+delay+1] equal weights decided at t, executed at `exec_px` on t+delay; untradable names keep their previous position (no fill) and the residual is logged.

### 3.4 Day event order (event-driven engine, one NSE trading day d, IST)

Times are configuration, not constants; verify against current NSE session timings (UNVERIFIED as hard-coded values: pre-open 09:00-09:08 with order entry, continuous 09:15-15:30, post-close session after 15:30).

| # | Phase | Event / action (strict order) |
|---|---|---|
| 1 | PRE (00:00) | Advance clock; load `MarketRules` as-of d (lot sizes, bands, charges, margin params, settlement cycle). |
| 2 | PRE | Apply corporate actions with ex-date d: splits/bonuses (multiply qty, divide cost basis, adjust open orders), cash dividends (receivable booked on ex-date, cash on pay date), rights (entitlement as separate instrument or cash-equivalent per config), mergers/demergers (instrument mapping), symbol changes (no economic effect; IDs stable). Futures positions: no dividend cash; strategy notified. |
| 3 | PRE | Suspensions/delistings effective d: freeze positions; on final delisting, convert to cash at delisting value (last traded price or offer/settlement price; delisting return per data spec, never silently 0 or dropped). |
| 4 | PRE | Settlement: settle trades due today (T+1 or T+2 per security per date); move unsettled to settled cash/securities. Pay-in obligations checked; shortfall -> forced liquidation flag. |
| 5 | PRE | F&O expiry processing for contracts expired on previous session: cash-settled index contracts -> cash; physically settled stock F&O -> delivery obligations become cash-equity positions/cash with STT on exercise per rules. |
| 6 | PRE | Universe refresh as-of d (index membership, F&O eligibility list, liquidity screens computed with data <= previous decision time). |
| 7 | PRE | Margin check on opening book with previous settlement prices; generate `margin_call` OrderIntents if deficit after grace rules. |
| 8 | AUCTION | Fill `OPEN_NEXT` orders at official open price (+ auction impact). Reject if open is at band limit with no opposite liquidity (lock rule, 3.5). |
| 9 | CONTINUOUS | Fill `VWAP_NEXT` orders against day VWAP (or intraday bars if available) with participation cap and impact; fill `LIMIT` orders if limit within [low, high] with conservative rule (buy limit fills only if low < limit, at limit). Partial fills: remainder carried to next day (logged) or cancelled per intent. Circuit lock / halt checks per bar. Market-wide circuit breaker halts reduce fillable volume. |
| 10 | CLOSE | Fill `CLOSE_NEXT` at official closing price (+ close impact). |
| 11 | POST | Mark to market at closing price (cash) and daily settlement price (futures); futures daily MTM cash flow; options premium MTM (no cash flow). Charge explicit costs per fill (CostModel as-of d). Interest on cash / borrow fees (SLB) accrual. |
| 12 | POST | Recompute margin (MarginModel); record NAV, exposures, margin utilisation; risk limit breaches logged. |
| 13 | DECISION (config, default 20:00) | Build `Context` whose DataPortal exposes only data with `knowledge_ts <= decision_ts` (EOD bhavcopy, corporate-action announcements, results filed before decision_ts). Call `strategy.on_decision`. PortfolioConstructor -> OrderIntents -> BrokerSim.submit with `eligible_from_ts` = next session open (+ `delay_days - 1`). |
| 14 | END | Write daily state snapshot (positions, cash buckets, orders) to result store; state hash for determinism test. |

Weekly strategies run step 13 only on schedule days; steps 1-12 run every trading day.

### 3.5 FillModel rules (India-specific)

1. **Next-bar only:** `fill.ts > order.created_ts` and `fill.ts >= order.eligible_from_ts`; violation raises.
2. **Zero-volume / suspended day:** no fill.
3. **Price-band lock (non-F&O stocks with fixed bands 2/5/10/20%):** if `high == low == close` and close equals the upper band (buy side) -> buy fills = 0; symmetric for lower band and sells. If close at band but `high != low`, allow fill up to `lock_fill_fraction` (default 0.0 for buys at upper band, configurable) of normal capacity. Band values from exchange daily band files in MarketRules; if missing, infer from previous close and declared band (flag).
4. **F&O stocks:** no fixed daily band; initial operating range 10% flexed in steps with cooling-off periods (rules since 2024-06-03 / 2024-08-19 / 2024-10-21). For daily-bar simulation: treat as tradable, but if |return| from previous close >= current operating range at the bar's extreme for the whole day (high==low), treat as locked.
5. **Participation cap:** filled_qty <= `max_participation * day_volume` (default 5% for stocks, configurable per instrument class); remainder carried or cancelled.
6. **Options:** fill only if contract traded volume >= `min_contracts` and OI >= `min_oi` on fill day; price = reference (VWAP/close/settlement) +/- half-spread from (a) recorded bid/ask snapshot if available, else (b) spread table keyed by (underlying liquidity bucket, moneyness bucket, days-to-expiry bucket) estimated from snapshot data. No fills on contracts with no trades that day.
7. **Lot rounding:** F&O quantities are integer multiples of lot size as-of fill date; lot-size revisions (e.g. index lots revised effective 2024-11-20) apply to new contracts per exchange rules (UNVERIFIED for treatment of existing contracts; must follow circular).
8. **Shorting:** cash-equity overnight short positions rejected unless `short_allowed_overnight` (SLB with borrow-fee model); intraday cash shorts are irrelevant for daily strategies. Short exposure is expressed via stock futures (UNVERIFIED: confirm current SLB/short-sale framework).

### 3.6 Cost and impact model

Explicit costs: statutory and brokerage charges from `MarketRules.charges_schedule(d)`; each schedule row has `effective_from`, `effective_to`, instrument kind, side, base (turnover, premium, settlement value), rate. Example rows verified: STT on futures 0.02% -> 0.05% and options premium 0.10% -> 0.15%, options exercise 0.125% -> 0.15%, effective 2026-04-01; the earlier F&O STT revision and exchange transaction charge revision took effect 2024-10-01. Full schedule (delivery STT, stamp duty, exchange, SEBI, GST, DP) is owned by the costs/data section and must be loaded, not hard-coded.

Impact (per order, bps of notional), default square-root model:

```
impact_bps = 1e4 * ( half_spread_frac + Y * sigma_d * sqrt(Q / ADV) )
```

where `half_spread_frac` = median quoted half-spread / mid (or bucket estimate), `sigma_d` = 20-day daily volatility, `Q` = order shares, `ADV` = 20-day median daily volume (shares), `Y` = calibrated constant (start at 1.0, recalibrate from live fills quarterly; UNVERIFIED default). For `OPEN_NEXT` multiply by `k_auction` (default 1.25) and for `CLOSE_NEXT` by `k_close` (default 1.0) until calibrated. Zipline's quadratic model is available as a comparison model only.

### 3.7 Margin model

Cash equity delivery: full payment of trade value (no leverage) unless MTF explicitly configured (default off). Futures/short options: initial margin = SPAN + exposure/ELM from exchange risk-parameter files as-of d when available; fallback = instrument-class % of notional from MarketRules (flagged as approximation). Additional expiry-day ELM for short index options (2% extra from 2024-11-20) and removal of calendar-spread benefit on expiry day (from 2025-02-10). Margin utilisation > 100% at step 7 -> forced reduction orders, logged as `margin_call`.

### 3.8 Determinism and parity

- `result_hash = sha256(code_sha, data_snapshot_id, cfg, seed, daily state hashes)`; rerun must reproduce identical hash.
- Parity test (Section 9): for a reference strategy set with identical cost/impact and no locks, vectorised and event engines must agree on daily net returns with correlation >= 0.999 and annualised return difference <= 10 bps; with locks/lots enabled the difference is reported, not gated.

---

## 4. Data contracts required by the engine (owned by data section; listed here as dependencies)

PIT prices (unadjusted + adjustment factors), corporate actions with announcement and ex dates, delisting dates and delisting values, index constituents with effective dates, F&O eligibility list history, lot-size history, daily price band files, F&O bhavcopy with OI and settlement prices, option bid/ask snapshots (if obtainable), fundamentals with filing timestamps (as-reported vintages), risk-free rate (91-day T-bill), IIMA Fama-French-Momentum factors (daily/monthly, survivorship-bias-adjusted files, Oct 1993-Dec 2025 in release 2025-12).

---

## 5. Validation methodology

### 5.1 Concepts and formulas used

**Purged k-fold CV.** Each sample i has a label interval `[t0_i, t1_i]` (feature time to end of forward-return horizon). For test fold F with time span `[T0_F, T1_F]`, drop from training any i with `[t0_i, t1_i]` overlapping `[T0_F, T1_F]` (purge), and additionally drop training samples with `t0_i` in `(T1_F, T1_F + h]` (embargo after the test fold only). Default embargo `h = max(label_horizon, ceil(0.01 * T))` trading days.

**Combinatorial purged CV (CPCV).** Split T observations into N contiguous groups; every combination of k groups is a test set: `C(N, k)` splits, producing `phi = (k / N) * C(N, k)` complete out-of-sample backtest paths. Default N = 10, k = 2: 45 splits, 9 paths. For 6 groups/2 test: 15 splits, 5 paths (reference check).

**Probabilistic Sharpe Ratio (PSR).** With per-period (non-annualised) estimated `SR^`, T observations, sample skewness `g3`, sample **raw** kurtosis `g4` (normal = 3):

```
PSR(SR*) = Phi( (SR^ - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR^ + ((g4 - 1)/4) * SR^2) )
```

**Expected maximum Sharpe under the null (False Strategy Theorem).** For K independent trials with true SR = 0 and cross-trial variance `V = Var[{SR_k}]` (per-period units):

```
SR0 = sqrt(V) * ( (1 - gamma) * Phi^-1(1 - 1/K) + gamma * Phi^-1(1 - 1/(K*e)) ),   gamma = 0.5772156649
```

**Deflated Sharpe Ratio.** `DSR = PSR(SR0)` evaluated for the selected trial.

**Minimum track record length** (Bailey and López de Prado 2012; formula from memory of the paper, not confirmed on an opened page - UNVERIFIED, verify against paper before coding):

```
MinTRL = 1 + (1 - g3*SR^ + ((g4 - 1)/4) * SR^2) * ( Phi^-1(1 - alpha) / (SR^ - SR*) )^2      # in periods
```

**Minimum backtest length** (years; annualised Sharpe units):

```
MinBTL ~= ( ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N*e))) / E[max_N] )^2  <  2*ln(N) / E[max_N]^2
```

Reference values for tests: N = 10 gives E[max] ~= 1.57 with zero true skill (1 year, unit variance); 5 years of data permits at most ~45 independent configurations for E[max_N] = 1; 7 trials need ~2 years.

**PBO via CSCV.** Build `M` (T x N) of trial returns (all registered trials of the hypothesis, same dates). Split rows into S even disjoint blocks (default S = 16 -> C(16,8) = 12,870 combinations; S = 24 when > 6 years daily data and compute permits, else sample 10,000 combinations). For each combination c: IS = chosen S/2 blocks, OOS = complement; n* = argmax IS performance (net Sharpe); `omega = rank_OOS(n*) / (N + 1)`; `lambda_c = ln(omega / (1 - omega))`. `PBO = share of c with lambda_c <= 0`. Also report: performance degradation slope (OOS on IS regression across c), probability of OOS loss, stochastic dominance of selected vs all trials. Requirements: N >= 10 trials (else PBO is not computed and the strategy cannot pass G4 without more variants being honestly evaluated), never use PBO as a selection objective.

**Effective number of trials.** From the registry, take the T x N_raw matrix of trial returns for the hypothesis family. Cluster with distance `d_ij = sqrt(0.5 * (1 - rho_ij))`, hierarchical (Ward) clustering, number of clusters chosen by maximising mean silhouette (López de Prado ONC-style; the specific ONC procedure is UNVERIFIED from opened sources). `K_eff = number of clusters`; `V` = variance of per-period SR across cluster representatives (cluster-average return series). Gate DSR is computed with `K = K_eff` **and** reported with `K = N_raw`; promotion requires the K_eff version >= threshold and the N_raw version must be disclosed.

**Multiple testing on signals (Harvey-Liu-Zhu).** A new factor needs t > 3.0 (vs 2.0 conventional). Spec: rank-IC mean t-stat (Newey-West) >= 3.0 for a new signal; >= 2.0 allowed only for a pre-registered replication of a published anomaly on Indian data with the same construction. Additionally control FDR across all signals tested in a quarter with Benjamini-Hochberg-Yekutieli at q = 0.05 (BHY usage UNVERIFIED as stated in the opened abstract; standard method).

**White's Reality Check / Hansen SPA / StepM.** For m candidate variants and benchmark (default: the declared benchmark portfolio, or zero for long-short), loss differential `d_{k,t} = r_{k,t} - r_{bench,t}` (net returns; "positive = beats benchmark"). Statistic: `T_SPA = max_k sqrt(P) * dbar_k / omega_k` with `omega_k^2` the Newey-West long-run variance. Stationary bootstrap (Politis-Romano), geometric block mean length `b = max(5, label_horizon)` days, B = 10,000. SPA consistent recentering: keep `dbar_k` in recentering only if `dbar_k / sqrt(omega_k^2/P) > -sqrt(2 ln ln P)`. p-value = share of bootstrap maxima exceeding observed statistic. Implementation: `arch.bootstrap.SPA(benchmark, models, block_size, reps)`; `StepM` (Romano-Wolf) to identify which variants are superior; `MCS` for model confidence sets.

**Walk-forward.** Anchored (expanding) training window is default for slow signals (fundamental/value/quality); rolling window (fixed length L) for signals with suspected non-stationarity (short-term reversal, F&O flow). Both are run; divergence > 30% in net SR is flagged as instability. Refit frequency: monthly (21 days) default; training minimum 5 years for equity cross-section (data from 2005+), 3 years for F&O-only features (post-2015 liquidity, UNVERIFIED cut-off). Purge/embargo applied at each refit boundary.

**Nested CV for hyperparameters.** Outer loop: CPCV (performance estimation). Inner loop: purged k-fold (k = 5) within each outer training set for hyperparameter selection. Inner selection never sees outer test groups. Every inner configuration evaluated is a registered trial for K counting (counted at the outer level as one trial per distinct configuration family; see 5.4).

### 5.2 Step-by-step protocol

| Step | Stage | Action | Output |
|---|---|---|---|
| 0 | S1 | Register hypothesis (Section 8 template): economic rationale, universe, horizon, signal definition, expected sign, primary metric, benchmark, data period, planned variants and max trial budget. Holdout vault boundaries assigned by the system. | `hypothesis_id`, frozen YAML |
| 1 | S2 | Data integrity: run pitfall test suite (Section 7) on the strategy's data dependencies. | all pass |
| 2 | S2 | Signal diagnostics on development data only: IC, rank IC, ICIR, IC decay, quantile spreads, turnover, coverage. | signal report |
| 3 | S2 | Model/parameter search with nested CPCV on development data; vectorised engine allowed. All trials auto-logged. | trial matrix |
| 4 | S2 | Event-driven walk-forward backtest of the top configuration (and of the median configuration as a reference) with realistic fills, costs, margin. | backtest result |
| 5 | S3 | Overfitting statistics: DSR (K_eff and N_raw), PBO (CSCV on all trials), MinBTL and MinTRL, SPA/StepM vs benchmark. | overfit report |
| 6 | S3 | Robustness battery (5.3 G7) and attribution (G8), capacity (G9). | robustness report |
| 7 | S3 | Independent review against checklist (Section 8.3). Reviewer re-runs from registry (hash must match). | signed review |
| 8 | S3 | Open holdout vault once (G10). Logged as an irreversible event. | vault result |
| 9 | S4 | Paper trading (Section 8.4). | paper report |
| 10 | S5 | Pilot live at reduced capital; reconciliation daily (Section 8.5). | pilot report |
| 11 | S6 | Full allocation; ongoing monitoring and kill rules. | monitoring dashboards |

Holdout vault: the most recent 18 months of data at registration time (minimum 12 months; for weekly strategies 24 months) are hidden from DataPortal for that hypothesis (portal raises `VaultAccessError`) until step 8. A failed vault kills the hypothesis ID; a modified idea needs a new hypothesis ID and the burned vault period is no longer a vault for that family (next registration gets a vault defined after the burn, or must rely on paper trading as its only clean OOS).

### 5.3 Promotion gates (all net of costs)

| Gate | Metric | Threshold (S3 -> S4) |
|---|---|---|
| G1 Signal significance | Rank-IC mean, Newey-West t (lag = horizon - 1, min auto rule) | t >= 3.0 new signal; >= 2.0 pre-registered replication |
| G2 OOS performance | CPCV path distribution of net SR (long-short/absolute) or net IR (long-only vs benchmark), annualised | median >= 0.5; >= 80% of paths > 0; worst path MDD <= 1.5x risk budget |
| G3 Deflated Sharpe | DSR with K_eff, per-period SR of walk-forward net returns | >= 0.95 (report N_raw version) |
| G4 Overfitting | PBO (CSCV, S = 16, N >= 10) | <= 0.10 (<= 0.05 preferred); OOS-loss probability <= 0.20 |
| G5 Length | Development sample length vs MinBTL(K_eff, target E[max] = 1.0) and MinTRL(SR* = 0, alpha = 0.05) | sample >= both |
| G6 Data-snooping | Hansen SPA p-value vs benchmark over the variant family | <= 0.05; selected variant in StepM superior set |
| G7 Robustness | (a) costs x2: net SR > 0; (b) delay +1 extra day: SR retains >= 50% (unless declared short-horizon with explicit execution research); (c) each tuned parameter +/-20%: SR retains >= 70% (plateau, not peak); (d) rebalance-day offsets (all weekdays for weekly; 5 offsets for monthly): all net SR > 0, dispersion reported; (e) subperiods (at least: 2005-2009, 2010-2014, 2015-2019, 2020-2022, 2023-dev end; boundaries adjustable): net SR > 0 in >= 4 of 5; (f) universe variants (Nifty 500 vs top-N liquidity): same sign; (g) exclude top 1% best days: net SR > 0. | all pass, exceptions written and approved |
| G8 Attribution | Regress net returns on IIMA India MKT, SMB, HML, WML (+ sector if long-only) | alpha NW t >= 2.0 if strategy is claimed as alpha; else labelled "factor exposure" product |
| G9 Capacity | AUM at which net SR falls to 70% of the low-AUM net SR under impact model, with max participation 5% ADV | >= 3x planned AUM |
| G10 Vault | Net SR on vault | > 0 and above the 10th percentile of the bootstrap distribution of walk-forward SR over a same-length window |
| G11 Calibration (probabilistic models only) | Brier skill score vs climatology; ECE (10 equal-width bins) | BSS > 0; ECE <= 0.03 |

Sharpe benchmark notes: thresholds are starting values; the risk committee may tighten. Annualise per-period SR with Lo's autocorrelation-adjusted factor when monthly or weekly returns show |rho_1| > 0.1 (Section 6).

### 5.4 Trial registry rules

1. A **trial** = one evaluation of one fully specified configuration (signal definition + parameters + universe + costs + execution style) over any date range, in either engine, including notebook calls. The engine logs it automatically; there is no "off the record" mode (diagnostic runs are logged with `diagnostic=True` and count).
2. Logged fields: `trial_id, hypothesis_id, parent_trial_id, researcher, ts, code_sha, dirty_flag, data_snapshot_id, engine, cfg_json, param_hash, date_range, universe_id, metrics_json, returns_parquet_uri (daily net + gross), weights_uri (optional), result_hash, diagnostic, vault_touched`.
3. Counting for DSR: `N_raw` = distinct `param_hash` values evaluated under the hypothesis family (family = hypothesis plus all hypotheses declared as derived from it). Repeated runs of the same param_hash on the same data count once. Runs on different date ranges count as distinct trials if any metric was viewed.
4. A data-snooping log is the registry itself plus a free-text "what I looked at" entry required when a researcher views any chart/metric outside the engine (e.g. ad hoc pandas on returns).
5. Backend: MLflow tracking server with PostgreSQL backend store and S3-compatible (MinIO) artifact store; experiments = hypothesis families; runs = trials; tags = stage, diagnostic, vault_touched. Model registry used only for promoted models (S4+).

---

## 6. Metrics: exact formulas

Notation: universe at t is `U_t` (n_t names); signal `s_{i,t}`; forward return `r_{i,t,h}` = return from execution at t+1 (per D3) to t+1+h; portfolio net return `R_t`; risk-free `rf_t` (per period); `A` periods/year.

| Metric | Formula / definition | Notes |
|---|---|---|
| IC_t | `corr_Pearson(s_{.,t}, r_{.,t,h})` over i in U_t | Winsorise s and r at 1/99 pct cross-sectionally (fit within date only). |
| Rank IC_t | `corr_Pearson(rank(s_{.,t}), rank(r_{.,t,h}))` (Spearman) | Primary signal statistic. |
| Mean IC, ICIR | `IC_bar = mean_t IC_t`; `ICIR = IC_bar / std_t(IC_t)`; annualised `ICIR * sqrt(A/h)` using non-overlapping dates | For overlapping h, use NW t-stat instead of sqrt-scaling. |
| IC t-stat | `t = IC_bar / sqrt(S_NW / T)`; `S_NW = g0 + 2 * sum_{j=1..m} (1 - j/(m+1)) * g_j` (Bartlett), `g_j` autocovariance of IC_t | `m = max(h - 1, floor(4*(T/100)^(2/9)))` (rule-of-thumb lag; UNVERIFIED attribution; R `sandwich::NeweyWest` defaults to automatic bandwidth with prewhitening). |
| IC decay | `IC(L) = mean_t corr_rank(s_{.,t}, r_{.,t+L,1})` for L in {0,1,2,5,10,21,42,63}; cumulative `IC_h` for h in {1,5,21,63} | Half-life: smallest L with IC(L) <= IC(0)/2. |
| Quantile spread | Sort U_t into Q = 5 (or 10) buckets by s; `QS_t = mean r_{Q,t,h} - mean r_{1,t,h}`; monotonicity = Spearman(q, mean_t r_q) | Report equal- and cap-weighted buckets; net of cost spread uses turnover of each bucket. |
| Coverage | `n_t(valid s) / n_t(U_t)` | Gate: >= 80% unless sparse signal by design. |
| Signal autocorrelation | `corr_rank(s_{.,t}, s_{.,t-1})` mean over t | Proxy for turnover. |
| Turnover | `TO_t = 0.5 * sum_i |w_{i,t} - w~_{i,t}|`, `w~` = pre-trade drifted weights; annual `= (A) * mean TO_t` | One-sided convention. |
| Hit rate | `mean_t 1[R_t > 0]`; trade-level: share of round trips with positive net PnL | |
| Excess return | `x_t = R_t - rf_t` (absolute) or `R_t - R_bench,t` (active) | |
| Sharpe (annualised) | `SR = mean(x) / std(x, ddof=1) * sqrt(A)` | IID scaling. |
| Sharpe with autocorrelation (Lo 2002) | `SR(q) = eta(q) * SR_1`, `eta(q) = q / sqrt(q + 2 * sum_{k=1..q-1} (q - k) * rho_k)` | Use when converting monthly/weekly SR to annual. |
| Sharpe SE (Lo 2002) | IID: `SE = sqrt((1 + SR^2/2) / T)` (per-period SR); non-IID: GMM/delta method with NW covariance of (mu, sigma^2) | Report 95% CI. |
| Sharpe SE (non-normal) | `SE = sqrt((1 - g3*SR + ((g4 - 1)/4)*SR^2) / (T - 1))` | Consistent with PSR denominator. |
| Sortino | `mean(R - MAR) / sqrt(mean(min(0, R - MAR)^2)) * sqrt(A)`, MAR = rf | Downside deviation over all periods. |
| CAGR | `(NAV_T / NAV_0)^(A / T) - 1` | |
| Max drawdown | `DD_t = 1 - NAV_t / max_{s<=t} NAV_s`; `MDD = max_t DD_t` | |
| DD duration | longest `t_recover - t_peak` (trading days); unrecovered counts to sample end | Also report time-to-trough. |
| Calmar | `CAGR / MDD` | Over full sample and trailing 36 months. |
| VaR / CVaR (alpha = 5%) | `VaR = -q_alpha(R)`; `CVaR = -mean(R | R <= q_alpha(R))` | Historical; also 1% level. |
| Skewness | `g3 = mean((R - mu)^3) / sigma^3` | Population moments. |
| Kurtosis (raw) | `g4 = mean((R - mu)^4) / sigma^4` (normal = 3); excess = g4 - 3 | PSR/DSR use raw. |
| PSR, DSR, MinTRL, MinBTL | Section 5.1 | Per-period SR inputs. |
| Information ratio | `mean(R - R_b) / std(R - R_b) * sqrt(A)`; tracking error = `std(R - R_b) * sqrt(A)` | |
| Beta / correlation | OLS beta of R on Nifty 500 TR (UNVERIFIED index choice; confirm benchmark in data section) | |
| Factor attribution | `R_t - rf_t = a + b_M MKT_t + b_S SMB_t + b_H HML_t + b_W WML_t + e_t`; alpha annualised `a * A`; NW t | IIMA India factors; monthly regressions primary, daily secondary. |
| Capacity curve | For AUM grid {1, 2, 5, 10, 25, 50, 100, 250, 500} crore INR: rerun with impact at scaled Q; `capacity_70 = max AUM with netSR(AUM) >= 0.7 * netSR(min AUM)`; also max participation and share of trades > 5% ADV | Participation-capped fills reduce realised exposure; report realised vs target weight gap. |
| Cost drag | `(SR_gross - SR_net)`; annual cost bps = `sum costs / mean NAV * A/T` | Split explicit vs impact. |
| Brier score | `BS = (1/n) * sum (p_i - y_i)^2`; skill `BSS = 1 - BS / BS_clim`, `BS_clim = ybar * (1 - ybar)` | For directional/probability models. |
| ECE | `ECE = sum_{m=1..M} (|B_m|/n) * |acc(B_m) - conf(B_m)|`, M = 10 equal-width bins; `MCE = max_m |acc - conf|` | Binary: acc = mean y in bin, conf = mean p in bin. Also report equal-mass binning. |
| Reliability diagram | plot conf(B_m) vs acc(B_m) with identity line plus bin counts histogram | Counts must be shown (diagram hides them otherwise). |

---

## 7. Backtest pitfalls with automated tests

All tests run in CI on every engine/data change and as step 1 of the protocol. "Fail" blocks promotion.

| # | Pitfall | Automated test |
|---|---|---|
| P1 | Lookahead in features | **Future-poisoning test**: for 50 random decision dates t, replace all data with knowledge_ts > decision_ts(t) by random noise / NaN; recompute signal at t; must be bit-identical to unpoisoned value. |
| P2 | Lookahead via timestamps (results filed after close used same evening wrongly, or vendor "date" = period end) | DataPortal assertion: every row has knowledge_ts; reads with knowledge_ts > clock raise `LookaheadError`; test injects a row with future knowledge_ts and expects the error. |
| P3 | Same-bar execution (close-to-close fills) | Assert for every fill `fill.ts > decision_ts`; engine rejects `delay_days = 0` unless `diagnostic=True`; report "execution lag sensitivity" (close_t diagnostic vs open/vwap/close t+1). |
| P4 | Survivorship bias | Universe audit: for each year, count instruments in U_t that later delisted; test fails if zero delisted names appear across sample years where exchange data shows delistings. Fixture: a known delisted stock must appear in U_t before its delisting date. |
| P5 | Delisting returns dropped | For every position held at delisting, assert a terminal cash event exists with value from delisting-value table; aggregate delisting PnL reported. |
| P6 | Universe/index lookahead | Index membership as-of: fixture of a known index addition/deletion; assert the name is in/out of U_t exactly from effective date. Test also that F&O eligibility list is as-of. |
| P7 | Restatements / non-PIT fundamentals | For sampled (company, field, t): value served equals the first reported vintage with filing_ts <= decision_ts(t). Luo et al. found non-PIT earnings inflated earnings-yield rank IC by almost 60%. |
| P8 | Reporting lag | If a field lacks filing timestamps, enforce a configured lag (default 60 trading days for quarterly, 120 for annual; UNVERIFIED for Indian filing deadlines - confirm with data section) and a test that no such field is used earlier. |
| P9 | Corporate-action errors | Golden test: buy-and-hold through a split, bonus and dividend reproduces the vendor total-return series within 1 bp/day; detector flags daily |return| > 40% without a corporate-action event (UNVERIFIED threshold) for manual review. |
| P10 | Stale prices | Flag instrument-days with zero volume or price unchanged >= 3 days; FillModel must not fill on zero-volume days; test counts fills on flagged days = 0. Stale marks also flagged in NAV (illiquid options marked at settlement price, flagged). |
| P11 | Circuit-limit fills | Fixture: stock locked at upper band (high = low = close = band) - buy order fill qty = 0; lower-band lock - sell fill = 0. |
| P12 | Settlement (T+1/T+2) | Sale proceeds unavailable for withdrawal before settlement; fixture across 2023-01-27 migration: securities bought on 2023-01-25 settle T+2 per the exchange notice. Cash buckets reconcile: settled + unsettled + blocked = total. |
| P13 | Margin ignored | Fixture: short futures position exceeding available margin is rejected / reduced; expiry-day extra ELM applied from 2024-11-20. |
| P14 | Lot size / contract spec | All F&O fills are multiples of lot as-of date; fixture around 2024-11-20 index lot revision. |
| P15 | Expiry handling | No order on expired contract; physically settled stock option ITM at expiry produces equity delivery or cash per rules with STT on exercise; index contracts cash-settle. |
| P16 | Zero or missing costs | Assert every fill has `explicit_costs.total > 0` (except configured zero-brokerage legs still have statutory charges) and impact >= half-spread. |
| P17 | Charges regime | Fixture trades on 2024-09-30, 2024-10-01, 2026-03-31, 2026-04-01 produce STT at the respective rates. |
| P18 | Short-sale feasibility | Overnight cash-equity short rejected unless SLB enabled; test. |
| P19 | Rebalancing timing luck | Run all rebalance offsets (G7d); fail if any offset has net SR <= 0 without written exception. |
| P20 | Normalisation leakage | Cross-sectional transforms must use only date-t data; time-series scalers/winsorisers/PCA fit inside training folds only; test: fit object records its fit date range, asserted <= training end. |
| P21 | CV leakage | For each split: assert no training sample label interval overlaps test span (purge) and no training t0 in embargo window. |
| P22 | Benchmark lookahead | Benchmark constituents/returns as-of; benchmark series cannot be a today-constituent backfilled index. |
| P23 | Calendar errors | No fills on exchange holidays; special sessions (e.g. Muhurat) handled per calendar flag; timestamps tz-aware IST; test with a known holiday. |
| P24 | Outliers | Winsorisation thresholds computed per date (cross-section) or in-fold; report results with and without top/bottom 1% of returns; Luo et al. show ranking vs raw changes momentum predictive power materially. |
| P25 | Data snooping / unreported trials | Registry completeness test: number of engine invocations in logs = number of registry runs; any notebook kernel calling engine without hypothesis_id raises. |
| P26 | Price adjustment mismatch | Event engine (unadjusted + events) vs vectorised (total-return adjusted) parity test on buy-and-hold portfolios: daily return difference <= 1 bp. |
| P27 | Volume/capacity unrealistic | Assert per-fill participation <= cap; report distribution. |

---

## 8. Research workflow and governance

### 8.1 Stages

```
S0 Idea (notebook, no engine runs on post-2018 data allowed without registration - UNVERIFIED policy choice)
 -> S1 Registered hypothesis (YAML frozen, vault assigned)
 -> S2 Research backtest (trials logged)
 -> S3 Validation review (gates G1-G11, independent reviewer, vault opened once)
 -> S4 Paper trading (same code path as live, PaperBroker)
 -> S5 Pilot live (10-25% of target capital)
 -> S6 Full live (monitored)
 -> S7 Retired (kept in inventory with reason)
```

Promotion requires a recorded decision with: author, reviewer (not author), risk owner sign-off, gate report link, registry run IDs, result hash.

### 8.2 Hypothesis registration template (YAML, frozen at S1)

```yaml
hypothesis_id: H-2026-0123
title: "Post-results drift in Nifty 500 mid caps"
family: earnings_drift            # parent family for trial counting
author: <user id>
economic_rationale: "<why should this be paid / who is on the other side>"
universe: nifty500_pit_liquid
signal_definition: "<precise formula, data fields, lags>"
horizon_days: 21
expected_sign: positive
primary_metric: net_IR_vs_nifty500
benchmark: NIFTY500_TR
execution: VWAP_NEXT
planned_variants: {lookback: [5, 10, 21], neutralisation: [none, sector]}
max_trials: 60
data_period: {dev_start: 2006-01-01, dev_end: auto, vault_months: 18}
kill_criteria: "<what result would falsify>"
related_literature: [...]
```

### 8.3 Review checklist (S3, reviewer completes)

1. Rationale is economic, documented before results (registration timestamp precedes first trial).
2. Reproduction: reviewer reruns top trial from registry; `result_hash` matches.
3. Pitfall suite P1-P27 green for this strategy's data.
4. Trial count: N_raw, K_eff, and trial budget respected; snooping log reviewed.
5. Gates G1-G11 with numbers; any exception has written rationale.
6. Cost model reviewed: charges schedule dates, impact calibration date, participation cap.
7. Execution realism: lag, circuit locks, lot sizes, margin, expiry, shorting.
8. Concentration: max name weight, sector exposure, liquidity buckets.
9. Attribution: factor alpha vs factor beta; correlation to existing live strategies (< 0.5 daily net return correlation, else must justify as replacement/combination).
10. Failure modes and kill criteria documented; monitoring metrics defined.
11. Model documentation sufficient for a person unfamiliar with the model to understand it, its limitations and assumptions (SR 11-7 documentation standard).

### 8.4 Paper / forward testing protocol (S4)

- Code path identical to live: same Strategy, PortfolioConstructor, RiskEngine; only BrokerAdapter differs (`PaperBroker` simulates fills on live market data with the production FillModel and also records actual market prices at intended execution times).
- Duration: max(60 trading days, 6 rebalance cycles, 2 monthly F&O expiries for F&O strategies). Weekly strategies: >= 26 weeks recommended; can run S5 pilot in parallel after 60 days if all other checks pass.
- Daily outputs: target portfolio, intended orders, simulated fills, NAV, and a **shadow backtest** (event engine run over the paper period using the same data snapshots as live) for reconciliation.
- Pass criteria: (a) signal parity: live-computed targets vs shadow-backtest targets, L1 weight difference <= 0.5% of NAV on >= 95% of days and never > 2% (deterministic code should give ~0; differences indicate data timing issues); (b) zero Sev-1 operational incidents (missed rebalance, wrong instrument, wrong lot); (c) paper net return over the period within the 5th-95th percentile band of a stationary-bootstrap distribution of backtest returns over windows of equal length; (d) simulated costs within [0.7x, 1.5x] of model forecast.

### 8.5 Live-vs-backtest reconciliation (S5/S6): implementation shortfall decomposition

Paper portfolio = targets from the shadow backtest at decision price `p_d` (closing/settlement price at decision time t, the price the backtest assumes the signal "sees"). For each instrument i in the period: target change `n_i`, executed trades `t_ij` at prices `p_ij`, arrival price `p_a` (first eligible execution time, e.g. t+1 open), backtest-assumed fill price `p_bt` (e.g. t+1 VWAP + modelled impact), end-of-horizon price `p_e`, explicit costs `F`.

```
Total shortfall IS = PnL_paper(at p_d, no cost) - PnL_live
  = Delay cost        sum_i (p_a,i - p_d,i) * q_exec,i            (sign: buys positive cost)
  + Execution cost    sum_i sum_j (p_ij - p_a,i) * t_ij
  + Explicit fees     sum F
  + Opportunity cost  sum_i (p_e,i - p_d,i) * (n_i - q_exec,i)
```

This follows Perold's paper-portfolio definition (execution cost = sum (p_ij - p_b) t_ij, opportunity cost = sum (p_e - p_b)(n - executed)), with the benchmark price split into decision and arrival. Additional reconciliation buckets (live PnL vs backtest PnL, not vs paper):

```
PnL_backtest - PnL_live = model_vs_actual_execution (p_bt vs p_ij, incl. impact model error)
                        + fee_model_error
                        + fill_shortfall (untraded qty x subsequent return)
                        + signal_diff (live targets - backtest targets) x returns     # data/timing issues
                        + corporate_action / cash_drag / residual
```

Monitoring thresholds (rolling 20 trading days): execution-cost ratio `actual/model` in [0.7, 1.5] else recalibrate Y; signal_diff contribution < 10% of gross PnL magnitude; residual < 5 bps/day. Live kill rules: drawdown > max(1.5x backtest 95th-percentile MDD over equal horizon, risk budget); or rolling 126-day net SR below the 5th percentile of the backtest bootstrap distribution for that window; or CUSUM alarm on daily active returns (one-sided, k = 0.5 sd, h = 5 sd; UNVERIFIED defaults). Kill = halt new risk and escalate to review, not automatic liquidation unless risk owner pre-approved.

### 8.6 Model risk management (SR 11-7 lite)

- **Model definition:** per SR 11-7, any quantitative method producing estimates from data, including expert-judgment parts; here: every strategy, signal model, cost/impact model, margin model and risk model.
- **Inventory:** table of models with ID, owner, stage, tier, last validation date, dependencies (data feeds, other models), live capital. Includes models in development and recently retired.
- **Tiering:** Tier 1 = live capital > 10% of firm risk budget or uses leverage/short options; Tier 2 = other live; Tier 3 = research/paper. Revalidation: Tier 1 every 6 months, Tier 2 annually, and on any material change (code change touching signal/execution, data vendor change, rule regime change).
- **Effective challenge:** reviewer must be someone other than the author with competence and authority to block; small-team rule: author never approves own promotion; rotating reviewer.
- **Validation elements:** conceptual soundness (rationale, design, literature), ongoing monitoring (8.5 dashboards, drift of IC and costs), outcomes analysis (live vs backtest, vault, paper).
- **Change management:** any change to a live model = new trial(s) under the same hypothesis family; material changes re-enter S3.
- **Aggregate risk:** monitor correlation across live strategies and shared dependencies (same data vendor, same factor exposure), consistent with the 2026 revised guidance's emphasis on aggregate model risk.

---

## 9. Acceptance tests for the engine and validation library

| ID | Test | Pass criterion |
|---|---|---|
| A1 | Determinism | Same cfg + snapshot + seed run twice -> identical `result_hash`. |
| A2 | Zero-signal strategy | Holds cash; NAV changes only by interest; zero trades, zero costs. |
| A3 | Buy-and-hold total return | Single stock with split, bonus, dividend over 5 years matches vendor TR within 1 bp/day and 10 bps cumulative. |
| A4 | Equal-weight index replication | Monthly equal-weight of PIT Nifty 50 constituents vs published Nifty 50 Equal Weight TR index: annual tracking error <= 1.0% with costs off (UNVERIFIED feasibility; depends on index methodology/rebalance dates). |
| A5 | Vector/event parity | Reference strategies (momentum 12-1 monthly, short-term reversal weekly): daily net return corr >= 0.999, annual return diff <= 10 bps, with locks/lots disabled. |
| A6 | Planted signal recovery | Synthetic panel (500 names, 15 years) with true rank IC 0.03 at h = 21: estimated IC within 95% CI; G1 passes at IC 0.05, fails at IC 0. |
| A7 | Random-strategy null | 200 random-signal strategies: mean net SR ~= -(cost drag) +/- SE; DSR of the best < 0.95; PBO >= 0.4. |
| A8 | PSR/DSR numerics | Unit tests vs hand-computed values; E[max] for N = 10, V = 1 equals 1.57 +/- 0.01; MinBTL(N = 45, E[max] = 1) ~= 5 years +/- 0.3. |
| A9 | CPCV splitter | N = 6, k = 2 -> 15 splits, 5 paths; every path covers each group exactly once; purge/embargo assertions (P21). |
| A10 | CSCV | S = 16 -> 12,870 combinations; for a matrix where one column dominates in every block, PBO = 0; for iid noise columns, PBO ~= 0.5 +/- 0.05. |
| A11 | SPA | Matches `arch.bootstrap.SPA` p-values on a fixture within 0.01 (same seed/block size). |
| A12 | Circuit lock | P11 fixture. |
| A13 | Delisting | P5 fixture; delisting value booked; position removed. |
| A14 | T+1 migration | P12 fixture. |
| A15 | F&O expiry and lots | P14/P15 fixtures including physical settlement and STT on exercise. |
| A16 | Charges regime | P17 fixture. |
| A17 | Lookahead poisoning | P1 on every built-in signal. |
| A18 | Registry completeness | P25; engine call without hypothesis_id raises. |
| A19 | Vault enforcement | DataPortal raises `VaultAccessError` for vault dates until vault-open event; vault-open is logged and irreversible. |
| A20 | Performance | Vectorised engine: 1,000 trials x 2,000 names x 20 years daily in < 30 min on one 32-core box (UNVERIFIED target); event engine: one strategy, 500 names, 20 years daily in < 5 min. |

---

## 10. Open questions

1. Source and quality of **delisting values** and historical suspensions for NSE/BSE (needed for P4/P5); CMIE Prowess vs exchange archives.
2. Availability of historical **option bid/ask** snapshots; without them, option spreads are modelled from buckets and F&O option strategies carry higher model risk (tier 1 by default).
3. Historical **SPAN/risk-parameter files** for margin replay; otherwise percentage approximations.
4. Intraday bars for VWAP fills: needed for `VWAP_NEXT` realism; daily VWAP from bhavcopy (turnover/volume) as fallback - confirm field availability.
5. Exact current NSE session timings, closing-price methodology, and expiry weekdays as of 2026-12 (date-versioned in MarketRules; all UNVERIFIED here).
6. Current SLB/short-sale framework and whether any overnight cash short is feasible for the fund's structure.
7. Tax treatment (STCG/LTCG, business income for F&O) - report pre-tax only, or after-tax variant?
8. ONC vs simpler clustering for K_eff; whether to gate on N_raw for small families (< 20 trials).
9. Vault length trade-off vs data scarcity post-regime changes (2024-2026 F&O rules make pre-2024 F&O data partially non-representative).
10. Team capacity for truly independent review; whether an external periodic validator is required for Tier 1.
11. Whether to adopt NautilusTrader later for intraday execution research and paper/live parity of intraday algos.
12. Benchmark choice per strategy family (Nifty 500 TR, Nifty 50 TR, sector indices) and source of PIT benchmark constituents.

---

## Sources (pages actually opened during this research)

1. Bailey, Borwein, López de Prado, Zhu - "The Probability of Backtest Overfitting", J. Computational Finance 20(4), 2017 (eScholarship PDF): https://escholarship.org/content/qt4w1110bb/qt4w1110bb.pdf
2. Bailey, Borwein, Salehipour, López de Prado, Zhu - LBNL working paper on BODT/TMST with PSR/DSR formulas (eScholarship PDF): https://escholarship.org/content/qt2329p290/qt2329p290.pdf
3. Bailey, Borwein, López de Prado, Zhu - "Pseudo-Mathematics and Financial Charlatanism" (MinBTL, E[max_N]): https://carmamaths.org/jon/backtest.pdf
4. López de Prado, Bailey - "The False Strategy Theorem", American Mathematical Monthly 128(9) (eScholarship PDF): https://escholarship.org/content/qt95t7k79q/qt95t7k79q.pdf
5. Bailey, López de Prado - "How 'Backtest Overfitting' in Finance Leads to False Discoveries", Significance 18(6), 2021: https://academic.oup.com/jrssig/article/18/6/22/7038278
6. Wikipedia - Deflated Sharpe ratio: https://en.wikipedia.org/wiki/Deflated_Sharpe_ratio
7. Wikipedia - Purged cross-validation (flagged for COI; used only for CPCV split/path count example): https://en.wikipedia.org/wiki/Purged_cross-validation
8. Harvey, Liu, Zhu - "...and the Cross-Section of Expected Returns", NBER w20592 (abstract): https://nber.org/papers/w20592
9. Lo - "The Statistics of Sharpe Ratios", FAJ 2002 (PDF): https://traders.studentorg.berkeley.edu/papers/The-Statistics-of-Sharpe-Ratios.pdf
10. Sheppard - Advanced Financial Econometrics handout on Reality Check, SPA, StepM: https://bashtage.github.io/kevinsheppard.com/files/teaching/mfe/advanced-econometrics/AFE_Week_4_handout.pdf
11. arch documentation - Multiple comparison module reference (SPA, StepM, MCS): https://arch.readthedocs.io/en/latest/multiple-comparison/multiple-comparison-reference.html
12. R sandwich - NeweyWest reference: https://search.r-project.org/CRAN/refmans/sandwich/html/NeweyWest.html
13. Guo, Pleiss, Sun, Weinberger - "On Calibration of Modern Neural Networks" (ECE, MCE, reliability diagrams): https://arxiv.org/html/1706.04599
14. NautilusTrader - Architecture: https://nautilustrader.io/docs/latest/concepts/architecture/
15. NautilusTrader - Bar-based execution: https://nautilustrader.io/docs/latest/concepts/backtesting/bar-execution/
16. QuantConnect - Algorithm engine key concepts (event order, handlers, time frontier): https://www.quantconnect.com/docs/v2/writing-algorithms/key-concepts/algorithm-engine
17. Zipline-reloaded - slippage module source: https://zipline.ml4trading.io/_modules/zipline/finance/slippage.html
18. backtrader - Brokers and Orders: https://backtrader.readthedocs.io/en/latest/user-guide/brokers/brokers.html
19. vectorbt - Portfolio base module: https://vectorbt.dev/api/portfolio/base
20. QuantRocket - Moonshot strategy code example (vmot_combined.py): https://www.quantrocket.com/codeload/vmot/vmot/vmot_combined.py.html
21. PyPI - quantrocket-moonshot 2.0.3: https://pypi.org/project/quantrocket-moonshot/2.0.3/
22. Qlib - Backtest component (v0.6.0 docs): https://qlib.readthedocs.io/en/v0.6.0/component/backtest.html
23. bt - Flexible Backtesting for Python: https://pmorissette.github.io/bt
24. Luo et al. (Deutsche Bank) - "Seven Sins of Quantitative Investing": https://columbia.edu/~nyc2107/papers/seven_sins_of_quantitative_investing.pdf
25. IIM Ahmedabad - Indian Fama-French and Momentum factor data library: https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/
26. Hendershott, Jones, Menkveld - "Implementation Shortfall with Transitory Price Effects" (Perold framework): https://faculty.haas.berkeley.edu/hender/chapter_ELOv5.pdf
27. MLflow - Tracking docs: https://mlflow.org/docs/latest/ml/tracking/?azure-portal=true
28. Federal Reserve - SR 11-7 Guidance on Model Risk Management: https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm
29. OCC Bulletin 2026-13a - revised interagency model risk management guidance (2026-04-17): https://www.occ.treas.gov/news-issuances/bulletins/2026/bulletin-2026-13a.pdf
30. Zerodha Z-Connect - F&O price band rule changes (2024): https://zerodha.com/z-connect/business-updates/explainer-on-new-price-band-rules-for-stocks-trading-in-the-fo-segment
31. Zerodha Support - Circuit limits / price bands: https://support.zerodha.com/category/trading-and-markets/trading-faqs/general/articles/what-does-circuit-limits-i-e-price-bands-mean
32. BSE - Market-wide circuit breakers: https://bseindia.com/static/about/mwcb.htm
33. Zerodha bulletin - Settlement cycle change for all stocks from 27 Jan 2023: https://zerodha.com/marketintel/bulletin/342378/change-in-settlement-cycle-for-all-stocks-from-27th-january-2023
34. Zerodha Z-Connect - SEBI new rules for index derivatives (2024-25 effective dates): https://zerodha.com/z-connect/business-updates/sebis-new-rules-for-index-derivatives-heres-whats-changing
35. Business Today - STT hike from 2026-04-01, old vs new rates: https://businesstoday.in/markets/story/bt-explainer-how-stt-charges-hike-from-april-1-will-impact-investors-fo-traders-old-vs-new-tax-522755-2026-03-27

Market-wide circuit breaker reference values (from source 32, for MarketRules fixtures): 10% trigger - 45 min halt before 13:00, 15 min 13:00-14:30, no halt at/after 14:30; 15% - 1h45m before 13:00, 45 min 13:00-14:00, rest of day at/after 14:00; 20% - rest of day; each halt followed by a 15-minute pre-open session.
