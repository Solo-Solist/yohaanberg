# ADR 0026: P1 data spine implementation choices (adjustment engine)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P1-10 (adjustment engine). Continues ADR 0025. Spec: 02 s6.2 step 3, s6.3, s6.4, s6.5.
- Changed by ADR 0094: NSE does not adjust its previous close, so points 6, 7, 9 and 10 hold only for an exchange that does. NSE's factors are checked with the first price of the ex-date, those of rights too.

## Decisions

### Factors that need a price

1. **Dividend and rights factors are filled from the close of the last cum day** (`fill_price_factors`), as a new version of the action. The note records the close, its date and the exchange it came from.
2. **A close older than 10 calendar days is not used** (`cum_close.max_age_days`). The action stays unfilled and is reported; a suspended stock's last price is not a cum price.
3. **A factor that cannot be right goes to `pending_review`** (a dividend not below the price).
4. **Prices come from one exchange per action:** the first in `exchange_priority` (NSE, then BSE) that has both the cum day and the ex-date. Closes of two exchanges are never mixed.
5. **A security's price history is the series listed in `price_series`** (NSE: EQ, BE, BZ, SM, ST, SZ). Block-deal and other series rows are left out. Two rows for one session after that filter raise an error.

### The check against the exchange

6. **Split, consolidation and bonus factors are compared with what the exchange applied:** its previous close on the ex-date over the close of the day before. Agreement makes the action `verified`; disagreement makes it `pending_review`, which removes it from every adjusted series until an analyst decides.
7. **Tolerance is 0.1% (build plan), or one tick.** The exchange rounds an adjusted previous close to Rs 0.05, which alone moves a share under Rs 50 by more than 0.1%. Both numbers are config.
8. **Actions on one ex-date are checked as a product.** An analyst's factor counts in the product and is never changed. Another price-moving action on that date without a usable factor (a pending demerger, unfilled rights) makes the ratio unreadable: the action is reported as unchecked with the reason.
9. **A dividend on the same ex-date is accepted either way** (previous close with or without the dividend taken out); the note says which reading matched. That records evidence on an unverified point instead of assuming it.
10. **Rights and dividend factors are not judged by this check.** Which types are judged is config (`exchange_check.types`).
11. **Both passes can be re-run:** an unchanged result writes no new version.

### Adjusted prices

12. **The engine is spec 02 s6.4 as written:** events with ex-date up to `A`, published by `K`, usable status and a factor; cumulative price and share factors over the events after each day. Dividends only in `SPLIT_DIV`. Adjusted prices are not rounded to the tick.
13. **Adjust on read takes both times explicitly** (`adjusted_eq_eod(eq_eod, store, as_of=, knowledge_ts=, mode=)`). The store picks the version of each action known at `K`; reading the current versions would lose an action whose ex-date was revised later. There is no default for `K`.
14. **Adjusted prices and factors are float64**; raw prices stay exact decimals. The output keeps `cpf` and `csf` per row, and the parameters are in the file's metadata.
15. **Adjusted volume is a float**, because odd ratios do not give whole shares.

### Total returns

16. **`R[t] = (P[t] * M + D + C) / (P[p] * Q) - 1`** over the interval since the previous traded session `p`: share factors `M`, cash dividends `D`, carved-out value `C`, rights factors `Q` (spec 02 s6.5).
17. **A demerger's carved-out value is `P[p] * (1 - r)`.** For RIL/JFS that is 2841.85 - 2580.00 = 261.85, the value implied by the special pre-open session.
18. **A dividend needs only its amount, not a factor.** `ret_ex_dividend` is stored next to `ret`.
19. **Returns use every usable action, whenever it was learned.** A return is realised; a knowledge-time filter belongs to adjusted prices and signals, not to returns.
20. **Missed sessions:** the return spans the gap, includes every action in it, and `stale_days` counts the sessions missed.
21. **Usable actions that cannot enter a return** (a dividend with no amount and no factor, rights with no factor) are returned in `skipped`.

### Release files

22. **Derived files are written once per release** under `derived/eq_adjusted/as_of={YYYYMMDD}/release={id}/{mode}.parquet` and `derived/total_return/release={id}/total_return.parquet`. `materialise` returns path, sha256 and row count for the release manifest (P1-19). Same inputs give the same bytes.

## Verified against primary or secondary sources

| Item | Finding | Source |
|---|---|---|
| RIL / JFS | Previous close 2841.85, discovered 2580.00, JFS 261.85 (as ADR 0025) | https://www.businesstoday.in/markets/company-stock/story/ril-share-price-settles-at-rs-2580-in-special-pre-open-session-jio-financial-at-rs-26185-390530-2023-07-20 |
| Exchange sites show unadjusted prices; data vendors adjust for bonus, split, rights, spin-offs and extraordinary dividends of 2% and above | Supports adjusting on read from raw prices; says nothing on the bhavcopy's previous close | https://support.zerodha.com/category/trading-and-markets/charts-and-orders/charts/articles/kite-charts-not-matching-as-per-the-records-in-nse-or-bse |

## Still UNVERIFIED (handled as config or reported, not assumed)

- **No real price file or corporate-action response has been through these passes.** The acceptance "every auto factor matches the exchange's adjusted previous close within 0.1%" is met on fixtures only; `check_against_exchange` reports confirmed, failed and unchecked counts when run on the backfill.
- Whether the bhavcopy's previous close on an ex-date is adjusted for rights and for dividends. Searched on 2026-12-08, no primary source found. See decisions 9 and 10.
- Whether the exchange rounds an adjusted previous close to the nearest tick or otherwise (decision 7 allows one tick either way).
- The RIL closes other than 2841.85 in the fixtures are placeholders.

## Deviations from the spec's wording

- Spec 02 s6.2 step 3 accepts a factor within 0.5% of the observed ratio; the build plan says 0.1%. The stricter number is used, with the tick allowance of decision 7.
- The derived path gains a file per mode; the spec gives only the directory.

## Open points carried forward

- **No job runs these passes yet.** They take an `eq_eod` table; reading the lake by release arrives with P1-19, and the backfill (P1-20) runs fill, check and materialise in that order.
- **Delisting returns** (terminal value, replacement return): P1-11.
- **Speed.** The engine is plain Python with exact decimals. If a full-history materialisation is too slow at the backfill, vectorise `adjust_table`; the tests fix the numbers.
