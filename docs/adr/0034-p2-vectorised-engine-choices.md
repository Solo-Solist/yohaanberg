# ADR 0034: P2 research core implementation choices (vectorised engine)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-04 (`bt/eval/vector.py`, `bt/eval/prices.py`, `CostModel.explicit_terms`). Continues ADR 0033. Spec: 08 D1, D3, s3.3, s3.5, s3.6, pitfalls P3, P5, P9, P11, P16, P26, tests A1 to A3.

## Decisions

1. **Arrays, not data frames.** `PriceSet` (sessions by securities), `Weights` (decisions by securities) and `VectorResult` hold numpy arrays; `VectorResult.to_table()` gives the daily series as an Arrow table. pandas is still not a dependency.
2. **Order inside a session**: positions earn previous close to execution price; a decision that executes today trades at the execution price and pays its costs from cash; positions earn execution price to close; a security on its last traded session becomes cash at its delisting return; cash earns the cash return if one is passed (default none).
3. **The engine owns the lag.** Weights decided on session `t` trade on session `t + delay_days`, `delay_days >= 1`. `delay_days = 0` needs `diagnostic=True`, works only at the close, and the result is not promotable. A decision whose execution session is past the end of the data is dropped and counted.
4. **Weights are fractions of NAV at the execution price.** Between decisions positions drift; nothing is rebalanced silently. A security not named in a decision has a target of zero.
5. **Blocked trades.** A buy needs `can_buy`, a sale `can_sell`, both need an execution price and a close that session. The position stays and the gap is in `unfilled`. Built from bars: no bar or zero volume blocks both sides; a one-price session (high equal to low) above the previous close blocks buys, below it blocks sells. Band files are not used, so this is an inference (noted on the price set).
6. **A blocked sale never becomes leverage.** Purchases of that session are cut pro rata by the cash the missing sales would have raised (`cash_limited` counts the sessions).
7. **Costs** come from the one `CostModel`. Explicit: `CostModel.explicit_terms`, the per-order formula of `explicit` in floats (new; equal to the exact amounts on 40 date, segment and side cases), one order per security per session, depository charge on every delivering sale. The part of a trade that changes a long holding is costed in `long_segment` (delivery), the part that changes a short holding in `short_segment`; negative weights are refused when costs are on and no short segment is given. Implicit: style multiplier times (half-spread + impact), with participation = traded rupees over the estimated daily traded value. `capital_inr` is required because fixed charges and impact depend on the size of the book.
8. **No fill without a cost.** A trade in a security with no liquidity estimate that session is not done (`uncosted`). A run without costs is allowed and never promotable.
9. **No participation cap here.** Partial fills belong to the event engine. Trades above 5% of the daily traded value are counted (`trades_over_participation_flag`) and the highest participation is reported.
10. **Costs are paid from cash**, so a fully invested book carries a cash balance below zero by the costs paid until its next rebalance.
11. **Gross return = net return + the session's costs over the opening NAV.** Turnover = value bought plus value sold over NAV at execution.
12. **Liquidity inputs use earlier sessions only**: traded value = median of raw close times raw volume over the 20 sessions before (at least 10 needed; raw values recovered from the adjustment factors, so a split does not distort them); volatility = standard deviation of daily log returns over the same sessions; half-spread = the Abdi-Ranaldo estimate up to the previous session, floored at half a tick, the tick taken from the dated tick regimes with the previous month's last close as the reference price.
13. **Delisting**: with a terminal return the holding becomes cash that session. Without one, the holding stays at its last price and every such session is counted in `stale_position_days`; a non-zero count means the run is wrong.
14. **`max_gross`** (default 1.0) bounds the sum of absolute weights of a decision. A NAV at or below zero stops the run.
15. **`hypothesis_id` is required.** The registry itself is P2-08. `result_hash` covers the settings, the data snapshot id passed in, and every daily output; the code SHA joins it with the registry.

## Evidence

| Item | Finding | Where |
|---|---|---|
| Lag (P3) | For each decision, returns and positions before its execution session are byte-identical when the decision changes (open, VWAP, close; delay 1 and 2); later prices change nothing earlier | `tests/unit/eval/test_vector.py` |
| Arithmetic | Purchase at the next open, drift, daily rebalance, short, leverage: NAV and weights match hand calculations in the test docstrings | same file |
| Costs (P16) | A Rs 50 lakh purchase and sale cost what the cost model's contract note says, plus the half-spread and square-root impact computed by hand | same file |
| Blocks (P11) | Locked buy, locked sale, session without a bar; pro-rata cut of purchases | same file |
| Delisting (P5) | Holding converted at -55%; without the record the stale sessions are counted | same file |
| Corporate actions (P9, P26) | Buy and hold for two years through a 1:5 split, a 1:1 bonus and a dividend: daily returns within 1 bp of the P1 returns engine (raw prices plus events, dividend as cash), exact on the split and bonus dates, total within 10 bps | same file |
| Determinism (A1) | Same run, same hash; six changed settings, six other hashes | same file |
| Liquidity inputs | Hand-computed across a bonus; changing a session's bar leaves that session's inputs unchanged | `tests/unit/eval/test_prices.py` |
| Speed | 2,000 securities over 4,960 sessions with costs on one core: 0.6 s rebalancing monthly, 1.4 s rebalancing daily (synthetic panel) | measured 2026-12-08 |

## Not done

- **Parity with the event engine (P26, A5)** needs P2-05. The acceptance here is parity with the P1 returns engine, which is independent code with the other dividend convention.
- **A3 against a vendor total-return series** needs real data.
- **VWAP before the full bhavcopy.** The old bhavcopy has no VWAP, so `exec_px="vwap"` trades nothing on those sessions. No proxy was invented; history needs either open or close execution or an agreed proxy.
- No lots, settlement, margin, borrow fees or interest on negative cash. The price set is built for cash equities only.
- Nothing is logged to a registry yet (P2-08).
