# ADR 0023: P1 data spine implementation choices (first batch)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P1-01 to P1-05 that the spec left open or that deviate from its wording.

## Decisions

1. **RAW identity is `(source, sha256)`, not the date.** Storing known bytes again is a no-op that returns the first record, even when the caller asked for another date. This is what detects the archive serving the previous session's file on a non-session day (reported by a third party for `sec_bhavdata_full`; see sources below). The fetch reports `STALE_COPY`.
2. **`raw.source_document` gains `ext`; `raw.fetch_log` is new.** The spec table has no file type, and the ticket asks for a fetch log. The log records every attempt: stored, duplicate, 404, rejected body, error.
3. **Session headers are never persisted.** `Set-Cookie`, `Cookie` and `Authorization` are dropped before headers are written to RAW metadata.
4. **S3 backend is written against an injected client and is not exercised against a real bucket.** It uses `If-None-Match: *` for write-once semantics. Using it needs a bucket and AWS credentials, which need the user. `boto3` is the optional extra `s3`.
5. **Run manifests list RAW inputs.** `RunManifest.inputs` maps storage key to sha256; manifest `schema_version` is now 2.
6. **`sources.yaml` is outside `config_hash`.** A run is identified by the data release it reads, not by rate limits or host names.
7. **Rate limiting has no burst.** Requests in a rate group are spaced at least `1/rate` apart, including retries, redirects and warm-up calls. Groups: 1 req/s for the NSE API, 3 req/s shared by both static archive hosts.
8. **Circuit breaker fails fast.** After 5 consecutive 403s a host's circuit opens for 30 minutes; calls raise `CircuitOpenError` instead of sleeping. The first call after the pause is a probe. A successful warm-up page does not reset the 403 streak. State is in memory per process: a job that restarts inside the pause starts a new streak. Persisting it (Redis) is a follow-up for the scheduled flows (P1-20).
9. **Browser impersonation is optional and off.** `curl_cffi` is the extra `impersonate`; a host uses it only when `sources.yaml` sets `impersonate`. The default transport is `httpx2` with a browser User-Agent from config.
10. **Redirects are followed only to configured hosts.** `www.nseindia.com/api` may redirect to `www.nseindia.in`; anything else raises.
11. **Bitemporal writes are planned in pure code.** `bt/data/master/timeline.py` decides which rows to close and insert; the DAL executes the plan in a savepoint. When a new fact repeats a value already known for part of its period, only the uncovered dates get a new row, so the earlier `published_at` survives.
12. **Attach rule is strict.** A row with an ISIN attaches by ISIN only; an unknown ISIN is not rescued by its symbol. Rows without an ISIN attach by (symbol, series) valid on the trade date. Everything else is reported unattached with a reason.
13. **`change_isin` checks the issuer code.** A new ISIN whose issuer code differs from the current one is refused unless the caller confirms it from the corporate action record.
14. **Parsers find columns by name and reject unknown columns.** A new column means the exchange changed the format; the file is rejected so that someone looks at it.
15. **Prices must fit four decimals exactly; turnover is rounded half-even to paise and the count is reported.**
16. **`pyarrow` is the canonical-table library.** `EQ_EOD_SCHEMA` fixes the column types of spec 02 s5.2. Partitioned release files (DuckDB `COPY`, `release_id`) arrive with P1-19.

## Verified against primary or secondary sources

| Item | Finding | Source |
|---|---|---|
| Kotak ISIN change | New ISIN INE237A01036 from ex-date 2026-01-14, sub-division Rs 5 to Re 1, NSE circular 0036/2026 dated 2026-01-08 | https://nsearchives.nseindia.com/content/circulars/CML72216.pdf |
| Zomato rename | Symbol ZOMATO to ETERNAL from 2025-04-09 | https://www.angelone.in/news/zomato-to-trade-as-eternal-stock-exchange-from-april-9-2025 |
| UDiFF layout | 34 fields; dates `YYYY-MM-DD`; amounts in rupees; `SsnId` `F1` for the final file; reserved fields spelled `Rsvd01`..`Rsvd04` in the common annexure | https://www.ncdex.com/public/uploads/pages/Format%20of%20Report%20downloads%20-%20Exchange%20UDiFF_1702308553.pdf |
| Stale copies, 404 semantics, UDiFF from 2024-01-02 | Third-party measurements | https://hikmahtechnologies.com/blog/nse-bhavcopy-python/ |

## Still UNVERIFIED (handled as config or reported, not assumed)

- **No real exchange file has been parsed.** `nsearchives.nseindia.com` is not reachable from the build environment. Parser tests use synthetic files with the documented headers. Run `python -m bt.jobs.check_cm_bhavcopy` from the Indian IP to complete the acceptance of P1-04 (20 random days) and P1-05 (overlap week).
- Legacy column order and the dates on which `TOTALTRADES` and `ISIN` first appear: the parser reads by name and treats both as optional. How a history goes without ISINs: ADR 0094, decision 11.
- UDiFF `TtlTrfVal` unit for NSE CM: read as INR per the common UDiFF format; `turnover_multiplier` is a parameter until AT-02 confirms it against `TURNOVER_LACS`.
- UDiFF `FinInstrmTp` and `SsnId` code lists: counted in parser stats, not enforced. `Src` must be `NSE` and `Sgmt` must be `CM`.
- First date with a UDiFF CM file (`available_from: 2024-01-02`) and last legacy date (`2024-07-05`; one report says legacy files kept appearing until late July 2024).
- Kotak's pre-split ISIN INE237A01028 is taken from memory of exchange data and passes the check digit; the circular page read here names only the new ISIN.
- Whether the static archive answers 403 for missing files. If it does, five missing days in a row would open the circuit; watch the first backfill.

## Open points carried forward

- **Tickers shared across series.** Tax-free bonds and NCDs trade under an equity's symbol with series such as `N1`. The spec's `symbol_unique_in_time` constraint lets a symbol point to one security at a time, so those lines cannot also hold the bare symbol. Proposed handling when the master is populated from history: the equity line holds `NSE_SYMBOL`; other lines are identified by ISIN and carry a qualified symbol. Decide in P1-09/P1-20.
- **Populating the master from history** needs corporate-action records to tell an ISIN change from a new security (spec 02 s4), so it arrives with P1-09.
- **Rows in a second series of the same security** (for example block-deal series) attach by ISIN; in files without ISIN they are reported `SERIES_MISMATCH`.
