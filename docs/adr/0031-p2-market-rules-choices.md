# ADR 0031: P2 research core implementation choices (market rules registry)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-01 (the dated `MarketRules` registry). Spec: 08 D4, s2.3, s3.5 to s3.7; 07 s2.1, s7.1; 10 s1.

## Decisions

1. **Rules are rows in `config/market_rules/*.yaml`, not code.** Eight files: `charges`, `settlement`, `ticks`, `price_bands`, `lots`, `margins`, `measures`, `limits`. A rule change is a new row with a start date; the old row gets an end date and stays. Expiry weekdays stay in `config/calendars/expiry_rules.yaml` (P0-04) and are listed by the registry.
2. **Every row carries a status and a source.** VERIFIED (read in an exchange, SEBI or government document), SECONDARY (broker or professional summary, or only partly primary), UNVERIFIED (memory or inference), ASSUMPTION (a stand-in where the real rule cannot be expressed, such as state stamp duty before 2020-07-01). A VERIFIED row must point at a document URL or the file does not load.
3. **A question no row covers is an error (`RuleNotCovered`), never a default.** No rule is used outside its dates. A charge component with no row in force raises; the only pairs allowed to have no row are listed under `no_charge`. A side that is not charged (STT on a futures purchase) is a true zero.
4. **Two rows for the same question may not overlap in time.** Checked at load, with "all exchanges" and "both sides" expanded.
5. **Rates and prices are text in the files and `Decimal` in code.** A rate written as a YAML number is refused, so 0.000018299 is never a float.
6. **An answer is a `Ruling`: the value, the row that gave it, that row's status, and an `approximate` flag.** The spec's `MarketRules` protocol returns bare values keyed by instrument; that adapter comes with the engine (P2-05), which knows instruments. A backtest lists the rules it leaned on with `not_verified(start, end)`.
7. **The registry holds market-wide rules only and reads no market data.** A fact about one security is passed in: the date it moved to T+1 (`t1_from`), its first physically settled expiry (`physical_from`), its band from the band file, the reference price for its tick. Where such a fact decides the answer and is not passed, the answer is the rule before the change with `approximate=True` (T+1 phase-in, physical-settlement phase-in), or an error where no earlier rule makes sense (tick by price, fixed band).
8. **Lot sizes: contract master first.** `lot_size` asks the contract master (`ref.fo_contract_lot`, through a small protocol) and only then the projection rows in `lots.yaml`, which cover index contracts by expiry date and cycle. Stock lots are never listed. Only regimes read in a document are listed: Bank Nifty, FinNifty and Midcap Select between February 2025 and January 2026 are not.
9. **Measures are rules that begin to exist on a date** (one weekly benchmark, expiry-day margin on short options, no calendar spread on expiry day, upfront premium, intraday limit checks). Before its date a measure is simply not in force; before `known_from` (2010-01-01) asking is an error.
10. **Margins: only the extreme loss margin is here.** SPAN comes from the daily risk-parameter file (P6-07). No percentage-of-notional stand-in for initial margin was written, although spec 08 s3.7 allows one as a flagged fallback: there is no document to take it from. ELM rows start on 2020-06-01; earlier dates raise.
11. **Position limits start with the 2025 framework** (SEBI circular of 2025-05-29). Earlier dates raise. The ban rule carries a long-standing 95% / 80% row for earlier dates, UNVERIFIED.
12. **Fixed price bands are rounded inward** (upper down, lower up to the tick). UNVERIFIED; it is one word in `price_bands.yaml`.
13. **`snapshot_hash(day)` identifies the rules in force on a day**, and `change_dates` lists the days on which they change. Lot rows and expiry rules are dated by contract expiry, not trade date, and are listed on that basis.
14. **Segments of the charge table**: delivery, intraday, futures, options (on premium), option exercise, and delivery under a stock derivative. Brokerage and DP charges are not statutory and belong to the cost model (P2-02); the tax-on-charges rows name which components GST or service tax applies to, brokerage included.

## Verified

| Item | Finding | Source |
|---|---|---|
| STT from 2023-04-01, 2024-10-01, 2026-04-01 | Futures sale 0.0125%, 0.02%, 0.05%; option sale 0.0625%, 0.1%, 0.15% of premium; exercise 0.125% then 0.15% of intrinsic value | NSE/FATAX/56235; MSE circular 16075; NSE/FATAX/73524 |
| NSE transaction charges | Per lakh: cash 3.25, 2.97, 3.0699; futures 1.90, 1.73, 1.8299; options 50, 35.03, 35.5299 (from 2023-04-01, 2024-10-01, 2026-03-01) | NSE/FA/56129, 64232, 73061 |
| SEBI turnover fee | Rs 10 per crore from 2019-04-01; halved 2020-06-01 to 2021-03-31 | NSE/FA/40632, 44514 |
| T+1 | Last batch, with every F&O stock, from trade date 2023-01-27; first batch 2022-02-25 | NSE/CMTR/54992, 51414 |
| Tick size | Rs 0.01 below Rs 250: shares 2024-06-10, stock futures 2024-07-08; six price slabs from 2025-04-15, set monthly from the last close of the previous month | NSE/CMTR/62174, 67133 |
| Extreme loss margin | Index 2%, stock 3.5%, deep out-of-the-money index 3% (stock 5.25%), index options over 9 months 5%; spread on one third of the far month; from 2020-06-01 | NSE Clearing circular 072/2020 (CMPT44391); NSE margins page, read 2026-12-08 |
| 2025 position limits | Index options Rs 1,500 crore net and Rs 10,000 crore gross (glide path from 2025-07-01, full on 2025-12-06); index futures higher of Rs 500 crore and 15% / 10% / 5% of open interest (2025-07-01); single-stock 10% / 20% / 30% of the market-wide limit and the new limit formula (2025-10-01) | SEBI/HO/MRD/TPD-1/P/CIR/2025/79, read on a mirror |
| 2024-11-20 was a trading holiday | The SEBI date for the index-derivatives package is 2024-11-20; NSE applied it to contracts introduced from trade date 2024-11-21 | NSE/FAOP/64990 |
| Physical settlement of stock derivatives (rows kept SECONDARY: read in a copy of the circular and a broker FAQ) | First physically settled expiry 2018-07-26; remaining stocks in three steps, all from the October 2019 expiry; delivery two sessions after expiry in 2018 and 2019 | SEBI/HO/MRD/DOPI/CIR/P/2018/161 (copy); NSE Clearing CMPT39055, CMPT42302; broker FAQ |

## Still UNVERIFIED or assumed (each is a flagged row)

- STT before 2023-04-01: rates match the "old rate" column of the 2023 circular, start dates (2012-07-01, 2013-06-01, 2016-06-01) are from secondary sources; rates before those dates and the 2019-09-01 switch of the exercise base are from memory.
- NSE transaction charges before 2023-04-01, and the first-slab simplification before 2024-10-01.
- BSE: charges from 2024-10-01 only, from a broker bulletin; a zero investor-protection levy; nothing earlier, so BSE costs before 2024-10-01 raise.
- Stamp duty: before 2020-07-01 a single stand-in for the state rates; from then the rates are from two secondary sources; the rate on delivery under a derivative is assumed.
- Service tax rates 2010 to 2017.
- Settlement: T+1 for derivative cash flows (all dates); delivery one session after expiry from 2023-01-27.
- Tick sizes before 2024-06-10, the ETF tick, and the index-futures slabs (in companion circulars that were not opened).
- Price bands: the inward rounding; the dynamic-band rules before 2024-06-03; the circuit-breaker table's start date (2013-09-03).
- Lots: all rows are from broker bulletins that summarise the NSE circulars.
- Measures of the October 2024 package: dates from a broker summary of the SEBI circular.
- Intraday index-option limits (SEBI circular of 2025-09-01, as read for the spec); the 80% ban exit.
- `short_allowed_overnight` is False by assumption: securities lending is not modelled.

## Not covered

- Per-security dates of the T+1 phase-in and of the physical-settlement phase-in (the lists are exchange files; they belong to the security master).
- Daily band files, freeze quantities, the daily list of securities in ban.
- Session timings and the closing auction (spec 07 s7.1): not part of D4's list; they come with the engine.
- Entity limits before 2025, margins before 2020-06-01, circuit breakers before 2013-09-03.
