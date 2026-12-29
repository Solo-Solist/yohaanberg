# ADR 0039: P2 research core implementation choices (pitfall suite)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-09: the catalogue and the run audits (`bt/eval/pitfalls.py`), the suite (`tests/pitfalls/` plus the tests marked `pitfall` across `tests/unit/`), and three small changes to the event engine that the audits need.

## Decisions

1. **The suite is every test marked `@pytest.mark.pitfall("Pn")`**, wherever it lives. Most guards were built and tested with their ticket (portal, engines, costs, rules, registry); those tests are marked in place instead of being copied. `make pitfalls` (and a named CI step) runs the marked set; the ordinary unit run contains it.
2. **Two kinds of evidence.** A plain mark is a test of the guard. `catches=True` is a test in which the pitfall is put back on purpose (a sabotaged component, a tampered result, or an offending input) and the guard finds or refuses it. `tripwire=True` is a test that only shows the pitfall cannot occur yet.
3. **The catalogue cannot overstate.** `PITFALLS` gives each of the 27 a status: `enforced`, `partial` or `waiting`. `tests/pitfalls/test_catalogue.py` reads the marks from the test sources and fails if an enforced pitfall has no `catches` test, a partial one has no test or does not say what is missing, or a waiting one claims a test. The three lists are written out in that test, so a change of status is visible in review.
4. **Audits restate the rule and look at the output.** `audit_event_run` and `audit_vector_run` take a finished run and the market data and report `Violation`s; they do not call the code they check. They are meant to run as step 1 of the validation protocol on every run offered as evidence (`RunAudit.raise_if_failed`). The engines do not call them on their own: an audit that the audited code runs on itself proves less.
5. **Event engine changes**: `Fill` carries `decided_on` and `style`; `DayRecord.stale` lists the held securities without a bar that day; delisting payouts are recorded (`EventResult.payouts`, `diagnostics["delisting_pnl"]`); the engine refuses market data with a session on a day the exchange was closed. Result hashes are unchanged.
6. **P3**: the audit checks `fill.session > fill.decided_on`. `execution_lag_sensitivity` runs one set of decisions at the decision close (diagnostic) and at the next open, VWAP and close; each of those runs is a logged trial and counts as one.
7. **P4**: `survivorship_audit` counts, per year, the universe members that were delisted later, and fails when the exchange delisted securities after the first universe date and no universe ever held one of them.
8. **P5**: a payout must equal the value in the terminal-value table when the table is given. A security still held with no bar at the end of the run is a dropped delisting once its last trade is older than the presumption window (180 days, ADR 0027); inside the window it is reported as stale, not failed.
9. **P10**: a fill on a session where the security did not trade is a violation. A session whose close has stood unchanged for three sessions is flagged and fills on such sessions are counted and reported, not failed: an unchanged close with real volume is a tradable price. This is a reading of the spec's sentence "test counts fills on flagged days = 0".
10. **P11**: the audit fails a purchase on a one-price session that closed up and a sale on one that closed down. A close on the band after trading, where the spec allows a configured fraction, is left to the fill model's tests.
11. **P12**: with the rules registry given, the audit recomputes from the fills what must be blocked (purchases not yet settled, exactly) and what must at least be unsettled (sales not yet settled) at the end of every day, using the settlement cycle in force on the trade date.
12. **P16**: every fill needs explicit costs above zero, a liquidity estimate, and a price at least the half-spread away from its reference (limit fills excepted); a day with fills needs costs charged. A vectorised run needs a cost model and costs on every day with turnover.
13. **P19**: `audit_rebalance_offsets` takes the net returns of each offset and fails any offset whose annualised Sharpe ratio is not positive, unless a written reason is given for it; an empty reason does not count. Each offset run is its own trial in the registry.
14. **P24**: `outlier_sensitivity` reports mean and Sharpe ratio of a run with and without the top and bottom 1% of its days, and whether the run earns money only with them in. It reports and does not gate: the spec asks for a report.
15. **P27**: fills of one security in one session, added up, may not exceed the cap (5% of the session volume by default); the distribution is in the audit notes. For the vectorised engine, which does not cap, any trade above its participation flag is a violation.

## Status of the 27 pitfalls

As of this ticket. P2-10 moved P20 and P24 to enforced (ADR 0040) and P2-15 moved P22 to partial (ADR 0041); the current lists are in `tests/pitfalls/test_catalogue.py`.

| Status | Pitfalls |
|---|---|
| Enforced, with a broken fixture caught (15) | P1, P2, P3, P4, P5, P11, P12, P16, P17, P18, P19, P21, P23, P25, P27 |
| Partial (8) | P6 (no F&O eligibility list), P9 (no vendor total-return series to compare with), P10 (settlement marks of illiquid options), P13, P14, P15 (dated rules are tested; the F&O half of the event engine is not built), P24 (winsorisation comes with P2-10), P26 (see below) |
| Waiting (4) | P7, P8 (fundamentals, P1-13; a tripwire test fails on the day they are served), P20 (factor preprocessing, P2-10), P22 (benchmarks, P2-15 and P1-15) |

## Limits, stated

- Every fixture is synthetic. No audit has run on a backtest over real exchange data, because no real file has been parsed yet.
- **P26 does not meet the spec's limit after a dividend.** Buy-and-hold parity is exact through a split and a bonus. After a dividend the event engine holds the cash and adjusted prices reinvest it, so daily returns differ by up to 2 bp (ADR 0035). The catalogue calls P26 partial for that reason.
- P9's detector is data-quality check Q06, whose threshold is 30% (`config/dq.yaml`), stricter than the spec's UNVERIFIED 40%.
- P8's default lags (60 and 120 trading days) are UNVERIFIED for Indian filing deadlines and are not coded.
- Several `catches` fixtures tamper with a result instead of sabotaging the engine (P3, P10, the sale side of P12, P23), because the engine refuses the same thing at an earlier point and cannot be made to produce it without rewriting it.
- The audits cover cash equities. Margin, lots and expiry (P13 to P15) have no audit until there are F&O fills to audit.

## Evidence

- `tests/pitfalls/`: 59 tests. Marked `pitfall` in total: 113 tests.
- A run of 18 months of monthly rebalancing over eight securities with a split, a bonus, a dividend and two index changes passes every audit with costs on.
