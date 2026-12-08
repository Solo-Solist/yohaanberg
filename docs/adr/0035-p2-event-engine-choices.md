# ADR 0035: P2 research core implementation choices (event-driven engine, cash equities)

- Status: Accepted (2026-12-08)
- Scope: choices made while building the cash-equity part of P2-05 (`bt/eval/event/`: `ledger.py`, `fills.py`, `engine.py`). Continues ADR 0034. Spec: 08 D1, D3, s3.2 to s3.5, s3.8, pitfalls P3, P5, P9 to P12, P16, P26, tests A1, A2, A5, A12 to A14.

## Scope of this part

Cash equities, long only. Futures, options, expiry, physical settlement and margin (steps 5 and 7 of the day order, fill rules 6 and 7, pitfalls P13 to P15, test A15) are not built; they are the second half of P2-05.

## Decisions

1. **Whole shares, exact rupees.** Quantities are integers, cash is decimal to the paisa, NAV and returns are floats.
2. **Three cash buckets that add up** (P12): free (settled), blocked (purchases not yet settled, matched one for one by a payable), unsettled (sales and dividends due). A purchase blocks its value on the trade date and pays on the settlement date; a sale's net proceeds are unsettled until the settlement date. The settlement date comes from `MarketRules.settlement_cycle` as of the trade date, per security during the T+1 phase-in where its migration date is passed in.
3. **Buying power = free cash + `usable_sale_proceeds` x unsettled sale proceeds**, default 1.0 (a rotation is paid by the sales of the same session). The share a broker really allows is not verified; it is a setting.
4. **No short shares.** A target with a negative weight or quantity is refused, and the ledger refuses a sale above the holding.
5. **Corporate actions on a holding use the arithmetic of the P1 returns engine**: dividend = cash per share (receivable, paid `dividend_payment_lag` sessions after the ex-date, default 0 because pay dates are not in the data); split, bonus, consolidation = shares times the share factor; rights = shares times 1/r (part of the entitlement taken as sold to pay for the rest, which is what the adjusted price assumes); demerger = the carved-out value in cash (the new company's shares taken as sold; the action record's child security is not used yet). A fraction of a share is paid in cash at the theoretical ex-price. An open order in the security is rescaled by the share factor.
6. **Delisting**: on the first session after a security's last trade, a holding becomes cash at `last_close x (1 + delist_return)` from the P1 delisting table, due on the later of that session and the effective date. Open orders in it are dropped.
7. **Fill rules** (spec 08 s3.5 rules 1 to 5): never on or before the decision session (an order that says otherwise cannot be created); nothing on a session without a bar or with zero volume; nothing on the pushed side of a one-price session; where the bar carries the day's band and the close sits on it, `lock_fill_fraction` of normal capacity (default 0); at most `max_participation` (default 5%) of the session's volume, the rest carried to the next session or cancelled; limit orders fill at the limit only if the price went through it.
8. **Fill price = reference price moved against the order by the style multiplier times (half-spread + impact)**, rounded to the paisa against the order. The reference is the open, the VWAP or the close of the fill session. Statutory charges, brokerage and the depository charge (once per security per sale session) are the cost model's exact amounts on the filled value.
9. **No fill without a liquidity estimate** (P16), and none at a VWAP the bar does not have.
10. **Within a phase, sales fill before purchases**, each side in order of order id. A purchase the book cannot pay for is cut to what it can (`orders_cash_limited`).
11. **Weights are sized in whole shares at the decision session's closes and NAV.** That is what a trade ticket written after the close does. The vectorised engine sizes at the execution price; the two differ by the overnight move.
12. **A new decision replaces all open orders.** No decision is taken when no later session is left for it to fill on.
13. **`delay_days >= 1` always.** Same-session execution exists only in the vectorised engine as a labelled diagnostic.
14. **`cost_multiplier` scales the slip in the fill price and the explicit costs booked**; the fill keeps the unscaled breakdown.
15. **Determinism** (A1): each session's state hash covers the ledger, the open orders and the NAV; `result_hash` chains the settings and every state hash.
16. **The strategy sees a `Context`**: the session, its decision time, NAV, positions, the session's closes, buying power and, when the run has a portal, the point-in-time view of that decision time. It never gets the market data object.

## Evidence

| Item | Finding | Where |
|---|---|---|
| Ledger (P12) | Buckets reconcile after every operation; purchase and sale by hand; buying power at 100%, 80% and 0% of sale proceeds | `tests/unit/eval/event/test_ledger.py` |
| Corporate actions (P9) | Eight cases (split, 3:2 bonus, consolidation, two dividends, two rights, demerger) give the holder the return of the P1 returns engine, exactly for whole shares | same file |
| Fill rules (P3, P10, P11, P16) | Fill price by hand (502.83 for 1,000 shares at a VWAP of 502); lock, zero volume, missing VWAP, participation cap, limit orders, band with partial capacity | `tests/unit/eval/event/test_fills.py` |
| Day loop | A purchase followed through fill, blocked cash, settlement and marks by hand; rotation paid by same-session sales; locked stock bought only when it trades; large order over three sessions | `tests/unit/eval/event/test_engine.py` |
| Settlement (A14) | Bought 2023-01-25 under T+2: blocked on the 27th, paid on the 30th; bought 2023-01-27: paid on the 30th; a security already on T+1: paid the next session | same file |
| Delisting (A13, P5) | Holding paid out at -55% of the last close, position gone, no stale mark | same file |
| Parity (A5) | Monthly equal-weight book over index members from the portal, 369 sessions, a split, a bonus, a dividend, two membership changes: correlation of daily returns 0.9999, 1.0 bp a year apart, largest daily gap 3.9 bp | same file |
| Parity (P26) | Buy and hold, same book in both engines: equal to nine decimals through the split; with a dividend the gap is up to 1.5 bp a day | same file |
| Determinism (A1) | Same run, same state hashes and result hash; changed style or cost multiplier, another hash | same file |

## Where the spec's limit is not met

- **P26 asks for 1 bp a day between the engines on buy and hold.** That holds through splits and bonuses. After a dividend it does not: the event engine holds the dividend as cash, adjusted prices reinvest it on the ex-date, so the books differ by that cash. The gap is the dividend yield times the stock's daily move. It disappears at the next rebalance. Keeping the limit would need the event engine to reinvest dividends by itself, which no real book does.

## Not done

- Futures, options, expiry, physical settlement, margin (second half of P2-05).
- Band files: locks are inferred from one-price sessions unless the bar carries a band; no source of bands is ingested yet.
- Child securities of demergers and merger share swaps (the carry fields of the delisting table) are booked as cash, not as positions.
- Dividend pay dates and tax deducted at source.
- Interest on cash, borrowing, the log of orders (only fills and counts are kept).
- No real data has been run through the engine.
