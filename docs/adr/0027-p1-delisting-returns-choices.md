# ADR 0027: P1 data spine implementation choices (delisting returns)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P1-11 (delisting returns). Continues ADR 0026. Spec: 02 s6.5, README R4, 08 pitfall P5.

## Decisions

1. **A delisting return is stored next to the last daily return, never inside it** (CRSP practice, spec 02 s6.5): columns `delist_return`, `delist_floor_return`, `delist_method` on the row of the security's last trade. `combined_return` gives `(1 + R) * (1 + delist) - 1` for panels.
2. **The return is relative to the last close on any exchange.** It is put on the row of every exchange that traded the security on that day; a series that ended earlier on another exchange does not carry it.
3. **Method by what is known** (`bt/data/adjust/delisting.py`):

   | Known | Method | Return |
   |---|---|---|
   | Swap ratio and the acquirer's close on the effective date, or the first session after it within 30 days | `MERGER_CONSIDERATION` | `(ratio x acquirer close + cash) / last close - 1`; the holding carries into the acquirer |
   | Swap ratio, no acquirer price | `MERGER_UNVALUED` | 0% (R4) |
   | Cash per share (exit price, cash merger, redemption) | `EXIT_PRICE` | `cash / last close - 1` |
   | Equity extinguished under insolvency | `EXTINGUISHED` | -100% |
   | Nothing | `REPLACEMENT` | -55% (R4), configurable |
   | No record at all | `NO_RECORD` | -55%, and the security is reported |

4. **The -100% sensitivity of R4 travels with the data** as `delist_floor_return`: equal to `delist_return` except where the replacement return was used.
5. **A security that stopped trading and has no record is presumed delisted** after 180 calendar days without a trade (`presumed_after_days`). This is an assumption of this build, not a spec rule: it guarantees that no holding leaves a backtest without a terminal value (pitfall P5), and each presumed case is listed for review.
6. **A record dated before the security's last trade is a conflict.** It is not applied and is reported; if the security did stop trading it is treated as decision 5.
7. **Records are versioned** (`ref.delisting`, migration 0006): one live version per security, corrections as new versions, a wrong record or a revoked suspension withdrawn, nothing deleted. The live record sets `ref.security.terminal_event`.
8. **A matured security must carry its redemption value.** A default would be wrong in both directions.
9. **The returns are realised quantities** and use the current records, like the daily returns (ADR 0026 decision 19). `published_at` is stored for signals that must not see a delisting before it was announced.
10. **`missing_terminal_events(holdings, events, ...)`** is the data-level half of pitfall P5: holdings on or after the last trade of a stopped security with no terminal value. The backtester (P5) calls it on its own positions.

## Still UNVERIFIED or open

- **No source of delisting records is wired.** Records are entered through `DelistingStore.record`. Exchange lists of delisted companies, exit prices of reverse book buildings and merger swap ratios need a source (spec 08 open question 1: exchange archives or a vendor such as CMIE Prowess). Until then every stopped security in a backfill gets `NO_RECORD` at -55%.
- Calibration of the replacement return for India (spec 02 open question 9).
- A merger's acquirer close is taken unadjusted; a corporate action of the acquirer between the effective date and that close is not handled.
- Suspension days as untradeable in `LISTING_STATUS` (spec 02 s6.5, last bullet) belong to the universe and backtest work.
