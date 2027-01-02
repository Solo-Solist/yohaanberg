# ADR 0024: P1 data spine implementation choices (second batch)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P1-06 (delivery data), P1-07 (F&O bhavcopy and contract master) and P1-08 (BSE bhavcopy). Continues ADR 0023.
- Changed by ADR 0094: files of NSE have been read. The codes of the instruments are as assumed; the volume of the UDiFF file is a number of contracts, so `volume_unit` (decision 9) is gone.

## Decisions

### P1-06 delivery data

1. **`sec_bhavdata_full` is a second opinion on the routed bhavcopy, not a replacement.** It supplies `vwap`, `deliv_qty` and `deliv_pct`; OHLC, volume and turnover are cross-checked against the routed file for the same session.
2. **`TURNOVER_LACS` has two decimals, so the cross-check carries an absolute tolerance of Rs 500** next to the 0.1% relative one. Without it small rows fail on rounding alone.
3. **A delivered quantity above the traded volume is reported, not quarantined** (`deliv_exceeds_volume`). The published percent is checked against the quantities within 0.01, without assuming the exchange's rounding rule.

### P1-07 F&O bhavcopy and contract master

4. **A contract's identity is its terms:** `(exchange, underlying symbol, instrument type, expiry, strike, option type)`. The exchange token is reused after expiry and is never part of the identity (AT-13); it stays a column of the daily `fo_eod` rows.
5. **Lot size is a dated attribute of a contract, not part of its identity.** The spec sketch suggested a contract version per lot change. The November 2024 revision shows why that is wrong for exchange lot revisions: the Nifty quarterly expiring 2025-03-27 went from 25 to 75 at the end of 2024-12-26 while listed, with prices continuous. It stays one `contract_id`; `ref.fo_contract_lot` holds the change points. A corporate-action adjustment that changes a strike gives new terms and therefore a new contract by rule 4.
6. **The contract master lives in Postgres** (`ref.fo_contract`, migration 0004), because ids must be assigned once and survive re-ingestion. The lake file `canonical/fo_contract` of spec 02 s5.2 is an export of it, written with the release step (P1-19).
7. **Lot history is exact when sessions are ingested in date order**, which the backfill does. A session ingested late that contradicts the stored history raises `LotHistoryConflictError` instead of guessing; the per-day lot sizes in `fo_eod` allow an exact rebuild.
8. **Legacy F&O files carry no lot size.** Contracts seen only in legacy files have an empty lot history. Lots before July 2024 come from exchange circulars through the regulatory calendar (P2-01, P6-01).
9. **Unverified UDiFF facts are configuration with a tripwire** (`sources.yaml`, `formats.fo_udiff`). An instrument code that is not mapped quarantines the row and is counted; a wrong `volume_unit` shows as volumes that are not whole lots. `check_fo_bhavcopy` fails the day on either.
10. **The expiry used is `FininstrmActlXpryDt` when present**, else `XpryDt`, so a holiday-shifted contract is filed under the day it really expires.
11. **Monthly or weekly is read from the listing, not from the weekday:** an expiry that carries a future is monthly; in a month without futures the last options expiry is monthly; the rest are weekly. This feeds `ExpiryCalendar` as observed expiries.
12. **Underlyings are keyed by symbol for now.** `underlying_security_id` is filled once the security master is populated from history (P1-09). Until then a renamed underlying starts new contracts under the new symbol.

### P1-08 BSE bhavcopy

13. **BSE rows are the same canonical row as NSE rows** with `exchange=BSE`, the BSE group in `series` and a new optional `scrip_code`. Within a BSE file the scrip code is the row identity; tickers are not relied on.
14. **Attach rule for BSE:** ISIN first; rows without an ISIN attach by scrip code valid on the trade date. An unknown ISIN is never rescued by the scrip code. There is no series check: a BSE group changes with surveillance and is not identity.
15. **The legacy BSE file has no ticker**, so `symbol` holds the scrip code there. `BSE_SYMBOL` in the master comes from UDiFF files and listing data.
16. **BSE gets its own rate group at 1 request per second.** BSE publishes no limit; this is the cautious end of spec 02 s3.4.
17. **BSE-only names enter the universe through `listing_venues`**, which reports the exchanges each security traded on in a session. The point-in-time universe (spec 02 AT-06, built with the backfill in P1-20) consumes it.

## Verified against primary or secondary sources

| Item | Finding | Source |
|---|---|---|
| Index contract-size revision | Applies to contracts introduced from trade date 2024-11-21, because 2024-11-20 was a trading holiday (NSE circular 143/2024, NSE/FAOP/64990, 2024-11-08) | https://nsearchives.nseindia.com/content/circulars/FAOP64990.pdf |
| Nifty lots and expiries around the revision | 25 to 75; last weekly at 25 expires 2024-12-19, first at 75 expires 2025-01-02; last monthly at 25 expires 2025-01-30, first at 75 expires 2025-02-27; quarterly 2025-03-27 revised at the end of 2024-12-26 | https://zerodha.com/marketintel/bulletin/393605/revision-in-lot-size-of-index-derivative-contracts-from-november-20-2024 |
| BSE UDiFF file name and path | `https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{YYYYMMDD}_F_0000.CSV`, plain CSV, common UDiFF columns; `FinInstrmId` and `TckrSymb` read as scrip code and ticker; `SctySrs` values A, B, M, MS, MT, P, R, T, W, X, XT, Z, ZP | https://github.com/pparesh25/Getbhavcopy-alternative/blob/main/Getbhavcopy_BSE_Eq_New.py and https://dalalos.in/guides/bse-api |
| BSE legacy file name | `EQ_ISINCODE_ddmmyy.zip`; `TRADING_DATE` reported present only from 2017-06-23; missing days answered with a web page under HTTP 200 | https://github.com/darshil929/bitemporal/pull/31 |
| UDiFF naming convention | `<Format>_<Entity>_<Segment>_..._<YYYYMMDD>_<P/F>_<hhmm>` | https://www.bseindia.com/downloads1/UDiFF_guidance_document_Ver1_0.pdf |

## Still UNVERIFIED (handled as config or reported, not assumed)

- **No real exchange file has been parsed** for any of the three tickets. The commands in `docs/build-status.md` complete the acceptance from the Indian IP.
- Legacy F&O column list (spec 02 s3.2, from memory): read by name; a different name is a file-level error.
- UDiFF F&O `FinInstrmTp` codes (IDF, STF, IDO, STO) and whether `TtlTradgVol` is a quantity or a contract count: see decision 9.
- Whether a lot revision on a listed contract shows in `NewBrdLotQty` on the session after the revision day, as the fixture assumes, or on the day itself.
- First date with a `sec_bhavdata_full` file.
- BSE legacy column list, the format of `TRADING_DATE`, the unit of `NET_TURNOV` (read as rupees; `turnover_multiplier` is a parameter) and the legacy download path.
- BSE UDiFF switch date (`routing.bse_udiff_switch_date`, assumed 2024-07-08). `check_cm_bhavcopy --exchange BSE --overlap` over the weeks around it shows on which sessions each format exists.
- Whether `www.bseindia.com` needs the browser impersonation that is off by default.

## Open points carried forward

- **Contracts across a corporate action.** An adjusted option appears as a new contract with a new strike; a future keeps its terms while its price is adjusted. Linking the two sides and adjusting continuous series needs the corporate-action records (P1-09) and belongs to the derivatives work (P6).
- **Underlying renames** (decision 12): re-key contracts to `underlying_security_id` at P1-09.
- **NSE versus BSE close check** for dual-listed names (spec 02 Q09) is a data-quality rule and arrives with P1-18; the rows it needs now exist.
