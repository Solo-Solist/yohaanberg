# ADR 0041: P2 research core implementation choices (baseline portfolios)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-15: `bt/eval/baselines.py`, `config/baselines.yaml`, `config/hypotheses/baselines/`, and `audit_benchmark_universes` in `bt/eval/pitfalls.py`.

## Decisions

1. **A baseline is a strategy like any other**: target weights by decision date, run through the vectorised engine with next-session execution and the cost model. Nothing about a baseline is computed outside the engines, so its returns are after costs and comparable with a strategy's.
2. **Baselines are registered.** The engines refuse an unregistered run, so the two baselines have hypothesis files (`H-BASE-0001` equal weight, `H-BASE-0002` momentum; family `baselines`). The text says they are reference portfolios and claims nothing. Their trials are counted in their own family and do not touch a strategy's trial count.
3. **Constituents come from the point-in-time membership** (`universe_schedule`: members announced by the decision time and effective on the date). The builders return the universes they used, and `audit_benchmark_universes` compares any set of universes with the portal's answer date by date (pitfall P22).
4. **Equal weight**: `invested / N` in the members that have a bar known at the decision for the decision session. A member that did not trade, or whose bar was not published yet, is left out and the rest share the book.
5. **Simple momentum**: total return from 252 to 21 sessions before the decision, on prices adjusted with the corporate actions *known at the decision* (the portal view), equal weight in the top 20% of the ranked members, rounded up. A member without a price on the first day, the last day and the decision day is not ranked. Ties go to the lower security id.
6. **ASSUMPTION: the definitions.** The build plan names "equal-weight, simple momentum, simple quality" and defines none. `config/baselines.yaml` holds the numbers (monthly rebalance, fully invested, 12-1 month, top 20%) with `status: ASSUMPTION`.
7. **Benchmark series** (`BenchmarkSeries`): daily total returns with a knowledge time per day. `at(decision_ts)` serves the rows known by then; `aligned(sessions)` raises when a session is missing instead of filling a zero; a return stamped as known before its own session is refused. `benchmark_from_levels` needs a level on every session of the exchange between the first and the last, so no return silently spans a gap.
8. **The report table** (`compare_with_baselines`): for each baseline its CAGR, volatility, Sharpe ratio and maximum drawdown, and the strategy's active return, information ratio, beta and correlation against it. All from `bt/eval/metrics.py`.

## Not built, and why

- **Nifty 50 and Nifty 500 total-return indices.** No connector fetches index levels and the index provider's site cannot be reached from the build environment. The series type, the as-of access and the loader from levels are in place; the data is not. `BASELINES` lists both as waiting.
- **Simple quality.** Needs fundamentals (P1-13).
- **"Shown on every strategy report"** (the ticket's acceptance): there is no strategy report yet (P2-14). The table function is ready for it.

## Effect on the pitfall catalogue

P22 moves from waiting to partial (the constituent audit and the as-of series exist; the official series does not): 17 enforced, 8 partial, 2 waiting.

## Evidence

- `tests/unit/eval/test_baselines.py`: 12 tests. Equal weight across two index changes; momentum on a market with known growth rates, through a split, and with the split published four months late (the baseline ranks the stock as the prices looked then); both baselines through the engine with costs, passing `audit_vector_run`; the table by hand.
- P22: a universe carried back from the last date is found on every earlier date on which the index looked different; a benchmark return published the next morning is not served the evening before.
