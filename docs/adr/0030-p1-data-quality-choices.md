# ADR 0030: P1 data spine implementation choices (data-quality framework)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P1-18 (the 21 rules Q01 to Q21, freshness, stale flags, re-verification, storage). Continues ADR 0029. Spec: 02 s6.1, s8.

## Decisions

1. **Row rules are SQL in DuckDB over the Arrow tables; pandera is not used.** The spec names pandera for per-dataset rules and DuckDB for the rest. The canonical tables are Arrow with exact decimals, and their schema (types, nullability, no extra columns) is already enforced when rows are published (ADR 0029). pandera would need a pandas or polars copy of every table and would hold prices as objects or floats. One engine for all rules is simpler to read and to test. New dependency: `duckdb` (2.0.1 locked).
2. **A result carries `n_fail` and `n_checked`.** A rule that had nothing to judge (no history, no previous session, an empty sample) says so in a note and is listed under `not_judged`; it is never reported as a pass.
3. **Severity is the spec's**, and for Q01 and Q08 it depends on the share of failing rows (thresholds in `config/dq.yaml`). `DqReport.gate()` raises `DqBlocked` when any BLOCK rule failed; the caller must call it before publishing.
4. **Thresholds are compared as exact decimals** where the inputs are decimals (Q06, Q09), so a move of exactly the threshold passes.
5. **Q05 and Q06 use the last close before the session, however old**, taken from the rows the caller passes as `previous`. A security with no earlier close (a listing) has no return and is not judged. Securities with a corporate action going ex that day are left out of both; a Q05 failure is a candidate action and its sample carries the observed ratio.
6. **Q06 judges the series in config** (`NSE: [EQ]`, as the spec says "EQ"); an exchange without an entry uses every series.
7. **Q08 takes the attach step's counts.** Canonical rows always have a `security_id`; the unmapped ones are the quarantined rows of the attach step.
8. **Q11 compares contracts present on both sessions.** Whether a new contract's `oi_change` equals its open interest is UNVERIFIED, so new contracts are not judged.
9. **Q12 takes the underlying close from the file's own `underlying_price`**, else from a table the caller passes. Futures with neither are counted in the note. F&O rows are not yet keyed by `underlying_security_id` (ADR 0024), so `eq_eod` is not joined.
10. **Q13**: per underlying, the nearest future, the strike nearest to it with a traded European call and put, discounting at a configured annual rate.
11. **Q14, Q16 and Q17 wrap the steps that already do the work** (`check_against_exchange`, `count_breaks`, `replication_residuals`). Q14's tolerance stays 0.1% or one tick (ADR 0026), stricter than the 0.5% in spec 02 s8.
12. **Q15 and Q18 are also database constraints.** The functions judge data before it reaches the database (Q15) and prove the constraint still holds (Q18).
13. **Q19 takes a table of balance-sheet totals** (`filing`, `total_assets`, `total_equity`, `total_liabilities`). The fundamentals store that fills it is P1-13.
14. **Q20 has two kinds of feed.** A session feed is ON_TIME, DUE, LATE, STALE or ESCALATE for the latest session whose file is expected; a missing file stays escalated across holidays and weekends until it arrives. A poll feed is STALE when its last successful poll is older than a maximum age counted inside its active hours. Feed names are the RAW source names.
15. **Q21 draws its sample from the document hash and the ISO week**, so a run is repeatable and every file is drawn in time. `reissue_check` (the monthly re-download) compares hashes and reports under the id `REISSUE`.
16. **`ops.dq_result` is append-only** (migration 0009): each run of a rule leaves a row; the verdict for a date is the latest run. Additions to the spec's columns: `n_checked`, `note`, `run_at`. Samples are capped at 20 rows.
17. **`ops.revision_log`** (migration 0009; the spec names the table without columns): dataset, row key, changed columns, and the release that carries the new values. It is filled from the revisions `publish` returns (ADR 0029).

## Verified

| Item | Finding | Source |
|---|---|---|
| DuckDB reads Arrow tables in place and returns decimals and dates exactly | Checked locally on 2.0.1 with `decimal128` and `date32` columns | local run; https://duckdb.org/docs/stable/guides/python/sql_on_arrow |

## Still UNVERIFIED, assumed or not done

| Item | State |
|---|---|
| ASSUMPTION: 6.5% annual rate in Q13 | Config (`fo_eod.parity.annual_rate`). It only discounts `F - K`, which is small at the money. To be replaced by the T-bill yield when macro data exists (P1-16) |
| Publication times for F&O, participant OI | UNVERIFIED in the spec; the SLA times are config |
| Corporate-action polls at 08:00, 13:00 and 21:00 | Modelled as a maximum age of 11.5 hours; the schedule itself comes with the flows |
| Macro release SLAs, the ban-list re-check at 08:00 | Not modelled: no release calendar and no ban-list connector yet (P1-16, P1-17) |
| No job runs the rules | The rules are functions and `check_eq_session` / `check_fo_session`. The daily run, the alert through the notifier and the page on ESCALATE come with the end-to-end job (P1-20) |
| Reconciliation jobs of spec 02 s8 | Daily NSE against BSE is Q09. The monthly re-download needs a job that fetches; only the comparison exists. Weekly scraped against licensed feed waits for the licence (P1-21). Quarterly index replication report: Q17 exists, the report does not |
| Manual review queue (Q06) | The queue is the stored sample in `ops.dq_result`; there is no screen for it |
| Real data | Every rule is tested on synthetic rows. Thresholds (Q03's 20%, Q09's 2%, Q12's 5% and 10%) have not been tried on real sessions |
