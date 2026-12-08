# ADR 0032: P2 research core implementation choices (cost model)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-02 (`bt/costs/`). Continues ADR 0031. Spec: 07 D8, s2; 08 s3.6, pitfalls P16 and P17.

## Decisions

1. **One model, three parts.** `CostModel.explicit` (rupees, exact decimals), `CostModel.implicit` (half-spread and impact as fractions of traded value), and `trade_cost`, which joins them. The optimiser's linear term comes from `explicit_rate`; the array form of the impact is `impact_fraction`. Backtests, pre-trade estimates and TCA call the same functions.
2. **Statutory and exchange charges come only from `MarketRules.charges_schedule(day)`** (ADR 0031). The cost model holds no rate of its own for them, so a trade on a date or venue nobody researched raises instead of being cheap.
3. **Brokerage and the depository charge are in `config/costs/costs.yaml` and are not dated.** They are today's terms of the account the tickets are traded in (README R21: manual trading through the broker's app), applied to every date: a backtest asks what the trade would cost this account under the taxes of the day. Three forms: a rate, a rate with a cap per executed order, a flat amount per executed order.
4. **Orders are assumed equal in size when a cap applies**: brokerage is `min(rate x value, cap x orders)`.
5. **Depository charge: one debit per sale that delivers shares** (delivery sale, or delivery under a stock derivative), unless the caller passes the number of debits. The engine passes 0 for later fills in the same scrip on the same day.
6. **The tax on charges** (GST, service tax before 2017-07-01) applies to brokerage, exchange charge, investor-protection levy, SEBI fee and the depository charge, as the dated tax rows say.
7. **No contract-note rounding.** Amounts are exact products. A contract note rounds each line; the difference is below one rupee per trade, inside the ticket's tolerance.
8. **`CostBreakdown` has an `ipft` field and no `other`**, unlike the sketch in spec 08 s3.2, and carries the ids of the rules used and the weakest status among them.
9. **Spread without quotes: Abdi and Ranaldo (2017)** from daily high, low and close. The term for a pair of days is placed on the second day, so an estimate never uses a later session. A day with no trade or no range takes the previous day's prices, as in the paper. Two forms are offered; the default is the authors' two-day form, which overstates small spreads (shown in a test), so costs err high until quotes exist.
10. **The half-spread is never below half a tick.** A missing estimate is an error; no bucket table of assumed spreads was written, because there is nothing to take one from before quote snapshots exist.
11. **Impact: `y x sigma x (quantity / ADV)^(cost_exponent - 1)`**, `cost_exponent` 1.5 or 1.6, `y` 0.8 for Nifty 100 names and 1.0 otherwise (spec 07 s2.2; spec 08 s3.6 starts at 1.0 for all). The fill-style multiplier (1.25 for the opening auction) scales half-spread and impact together, as spec 08 s3.6 writes it.
12. **Implicit costs are floats, explicit costs are decimals.** The first are statistical estimates; the second must match a contract note.
13. **New dependency: `numpy`** (2.5.5 locked), for the spread estimator and the array form of the impact. The research core needs it anyway (spec 08 s2).

## Verified

| Item | Finding | Source |
|---|---|---|
| Broker terms | Delivery brokerage zero; intraday and futures 0.03% or Rs 20 per executed order, whichever is lower; options flat Rs 20 per executed order; depository charge Rs 15.34 per scrip per sale day (Rs 3.50 depository + Rs 9.50 broker + GST); GST 18% on brokerage, SEBI and transaction charges | https://zerodha.com/charges/ read 2026-12-08 |
| Spread estimator | Mid-range is the mean of the daily high and low log prices; the squared-spread estimator is averaged over two-day terms (Eq. 9); monthly-corrected and two-day-corrected forms (Eq. 10, 11); carry-forward of days without trade or range; robust to overnight moves; the authors use the two-day form | Abdi and Ranaldo (2017), RFS 30(12), text of the paper |
| Estimator on simulated trades | A 1% spread on a 1% daily-volatility path with overnight gaps is recovered within 1% on four seeds (20,000 days) | `tests/unit/costs/test_spread.py` |
| Round trips in spec 07 s2.1 | Delivery 22.2 bps and futures 5.6 bps (excluding brokerage) are reproduced from the dated rules | `tests/unit/costs/test_cost_model.py` |

## Still UNVERIFIED or assumed

- The symbols of the estimator's equations did not survive in the copy of the paper that was read; the formula coded (`4 x (c_t - eta_t) x (c_t - eta_{t+1})`) is the published one from memory, and it matches the paper's description and the simulation.
- Brokerage on option exercise (zero) and on physical delivery (0.25%): not on the broker's charges page.
- Every impact parameter: priors from US and European studies; no Indian study. To be replaced by calibration on own fills (spec 07 s7.3).
- The estimator has not been compared with quoted spreads on NSE; on liquid names the true spread is a few basis points and the estimate is mostly noise.
- "Hand-computed contract notes" are computed from the published charge lists, not compared with a real broker contract note. A real note from the user's account would close this.

## Not built here

- Spread from quote snapshots, and the option spread table by moneyness and expiry (spec 08 s3.5 rule 6): needs recorded quotes.
- Calibration of `y` and the exponent from fills, and the residual-impact carry into the next day's mark: TCA and capacity runs (P3 and later).
- Borrow, margin funding and roll costs: the engine (P2-05) and the optimiser's holding-cost term.
