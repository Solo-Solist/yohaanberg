# Build status

Plan: `docs/spec/14-build-plan.md`. Decisions: `docs/spec/00-README.md` and `docs/adr/`.

## P0 Foundations

| Ticket | Status | Acceptance evidence |
|---|---|---|
| P0-01 Repo skeleton | Done | `uv run pytest` and `uv run mypy` pass |
| P0-02 CI pipeline | Done | `.github/workflows/ci.yml`; every grep-gate rule has a failing fixture in `tests/unit/test_grep_gate.py` |
| P0-03 Settings and config | Done | `tests/unit/test_config.py`: 10 invalid-config cases each fail with file and field path |
| P0-04 Time and calendars | Done | `tests/unit/test_calendars.py`: 53 known days 2010-2026, Thursday to Tuesday switch on 2025-09-01, holiday shifts |
| P0-05 Run manifest | Done | `test_two_identical_runs_give_identical_manifests_and_outputs` |
| P0-06 Compose skeleton | Done | `docker compose --profile core up --wait` healthy; `tests/integration/test_core_stack.py` |
| P0-07 Secrets | Done except the real key | Round trip tested with a throwaway age key; `scripts/scan-image.sh` passes. The real age key and `secrets.enc.yaml` need the user (see `docs/secrets.md`) |
| P0-08 Observability base | Done in dry run | Stopping Redis produced a P1 alert through Prometheus, Alertmanager and the notifier. "Test alert reaches Telegram" needs a bot token from the user |
| P0-09 ADRs | Done | `docs/adr/0001` to `0021`, one per register row, plus `0022` |

## P1 Data spine

| Ticket | Status | Acceptance evidence |
|---|---|---|
| P1-01 Raw landing zone | Done; S3 backend not run against a real bucket | `tests/unit/data/test_raw_store.py`: re-fetch dedupes, manifest lists hashes; `tests/integration/test_raw_catalog.py` |
| P1-02 HTTP client | Done | `tests/unit/data/test_http_client.py`: AT-15 burst and breaker, 403/429/5xx, redirect to `.in`; `test_fetch.py` |
| P1-03 Security master | Done | `tests/integration/test_security_master.py`: Kotak ISIN change 2026-01-14 and Zomato to Eternal rename each keep one `security_id`; exclusion constraints enforced |
| P1-04 CM bhavcopy parser, legacy | Code done; real-file check pending | Synthetic: 20 random days reconcile to source row counts. Real files: run `python -m bt.jobs.check_cm_bhavcopy --from 2010-01-04 --to 2024-07-05 --days 20` from the Indian IP |
| P1-05 CM bhavcopy parser, UDiFF | Code done; real-file check pending | Synthetic: overlap week identical in both formats, AT-01 continuity across the switch. Real files: `python -m bt.jobs.check_cm_bhavcopy --from 2024-07-01 --to 2024-07-05 --overlap` |
| P1-06 Delivery data | Code done; real-file check pending | Synthetic: delivery quantity and percent parsed, cross-check against the routed bhavcopy, stale copy caught. Real files: `python -m bt.jobs.check_cm_bhavcopy --from 2024-07-01 --to 2024-07-12 --delivery` (also settles AT-02) |
| P1-07 F&O bhavcopy, legacy and UDiFF | Code done; real-file check pending | Fixtures follow the Nifty revision of November 2024 (NSE circular 143/2024): lots 25/75 and expiries per contract in `tests/unit/data/test_fo_bhavcopy.py`, lot history and AT-13 in `tests/integration/test_fo_contract_master.py`. Real files: `python -m bt.jobs.check_fo_bhavcopy --from 2024-11-19 --to 2024-12-27 --all` and `--from 2010-01-04 --to 2024-07-05 --days 20` |
| P1-08 BSE bhavcopy | Code done; real-file check pending | Synthetic: BSE-only names appear in the session's universe (`test_bse_only_names_are_in_the_days_universe`), attach by ISIN or scrip code, `tests/integration/test_security_master.py`. Real files: `python -m bt.jobs.check_cm_bhavcopy --exchange BSE --from 2024-06-24 --to 2024-07-19 --overlap` |
| P1-09 Corporate actions ingest | Code done; real-feed check pending | Fixtures: Gensol 2:1 bonus (2023-10-17), Kotak split (2026-01-14, across the ISIN change) and RIL/JFS demerger (2023-07-20) present with correct dates in `tests/integration/test_corporate_actions.py`; versions, two-time reads (AT-03) and overrides in the same file. BSE fetch not wired (endpoint unverified). Real feed: `python -m bt.jobs.ingest_corporate_actions --from 2023-07-01 --to 2023-10-31` after the security master is populated |
| P1-10 Adjustment engine | Code done; real-data check pending; no job yet | RIL/JFS: close of 2023-07-19 adjusts to 2580.00 with the factor 2580/2841.85, and stays 2841.85 for a knowledge time before the special session ended (`test_at03_*` in `tests/unit/adjust/test_engine.py` and `tests/integration/test_corporate_actions.py`). Factor check against the exchange's adjusted previous close within 0.1% or one tick: `tests/unit/adjust/test_factor_fill.py`. Total returns: `test_returns.py`. On real prices the check runs with the backfill (P1-20) |
| P1-11 Delisting returns | Code done; no source of delisting records yet | AT-12: compulsory delisting with no exit price gets -0.55, with the -1.0 sensitivity next to it. P5 at the data level: every security that stopped trading gets a terminal value, also with no record (`test_every_stopped_security_gets_a_terminal_value_and_holdings_can_be_audited`, property test). Exit price, merger consideration with carry into the acquirer, extinguished equity: `tests/unit/adjust/test_delisting.py`; versioned records: `tests/integration/test_delisting.py`. The backtest half of P5 comes with the backtester |
| P1-12 Index membership history | Code done; acceptance on real history NOT met | Rebuild from change events, dummy constituents, count check, replication check, change-file parser, versioned storage (migration 0007). AT-07 on a Nifty 50 shaped fixture built around two verified press releases: 50 members every session 2023 to 2025, 51 with the Jio Financial dummy from 2023-07-20 to 2023-09-06, the 2025-09-30 changes start on the effective date (`tests/unit/indices/`, `tests/integration/test_index_membership.py`). Missing: the full list of changes since 2010, a press-release PDF parser, official index closes and free-float weights for the tracking check |
| P1-13 to P1-17 | Not started | Fundamentals, shareholding, deals, macro, flows: need real source files |
| P1-18 Data-quality framework | Done on synthetic data | All 21 rules of spec 02 s8 as functions (`bt/data/quality/`): Q01 to Q13 as SQL over the canonical tables, Q14 to Q19 on reference data, Q20 freshness with stale and escalate states, Q21 re-hash of a weekly sample; `check_eq_session` / `check_fo_session` and a gate that stops a publish on a BLOCK; results in `ops.dq_result`, source revisions in `ops.revision_log` (migration 0009); thresholds in `config/dq.yaml`. Acceptance: for each rule a clean input passes and one injected bad row trips that rule and no other (`tests/unit/quality/`, `tests/integration/test_dq_store.py`; an inventory test fails if a rule lacks a check or a test). No job runs the rules yet; thresholds untried on real sessions |
| P1-19 Release manifests and snapshots | Done on synthetic data | Manifest per release in the lake and in `ops.release` / `ops.release_file` (migration 0008); files written once and referenced by later releases; reader loads a dataset by release and date range and checks every file's hash; rows published by key (new rows appended, re-ingest adds nothing, revised rows reported); derived files per release. AT-10: the same release gives identical output hashes twice, and a later release that only adds dates gives identical results on the overlap (`tests/unit/adjust/test_release_reproducibility.py`). AT-11: re-ingest adds no row and no file (`tests/unit/store/test_publish.py`). Postgres: `tests/integration/test_releases.py`. The reference computation is the adjustment engine, because no backtest exists before P2. No end-to-end daily job yet |
| P1-20, P1-21 | Not started | |

Choices, verified facts and what is still UNVERIFIED: `docs/adr/0023-p1-data-spine-choices.md` (P1-01 to P1-05) `docs/adr/0024-p1-delivery-fo-bse-choices.md` (P1-06 to P1-08) `docs/adr/0025-p1-corporate-actions-choices.md` (P1-09) `docs/adr/0026-p1-adjustment-engine-choices.md` (P1-10) `docs/adr/0027-p1-delisting-returns-choices.md` (P1-11) `docs/adr/0028-p1-index-membership-choices.md` (P1-12) `docs/adr/0029-p1-releases-choices.md` (P1-19) and `docs/adr/0030-p1-data-quality-choices.md` (P1-18).

## P2 Research core

| Ticket | Status | Evidence |
|---|---|---|
| P2-01 MarketRules registry | Done; 53 of 141 rule rows read in a primary document | Dated rules in `config/market_rules/` (charges, settlement cycle, tick size, price bands and circuit breakers, index lots, extreme loss margin, dated SEBI measures, position limits) plus the expiry-weekday rules of P0-04, answered as of a date by `bt/common/rules/`. A date or venue no row covers raises `RuleNotCovered`; every answer names its row and that row's status. Acceptance: hand-typed expected values on 2022-02-25, 2023-01-27, 2024-10-01, 2024-11-20 and 2026-04-01, each with the day before (`tests/unit/rules/test_fixture_dates.py`), including one futures sale costed by hand. Of the 76 rows in force today, 34 are VERIFIED, 33 SECONDARY, 8 UNVERIFIED, 1 ASSUMPTION. Not covered: per-security phase-in dates (T+1, physical settlement), initial margin (SPAN, P6-07), BSE charges before 2024-10-01, entity limits before 2025 |
| P2-02 CostModel | Done; not yet compared with a real contract note | `bt/costs/`: explicit costs in exact rupees from the dated rules plus brokerage and depository charge (`config/costs/costs.yaml`, read on the broker's charges page); half-spread from daily high, low and close (Abdi and Ranaldo) with a floor of half a tick; power-law impact with the priors of spec 07 s2.2; `trade_cost` joins them and `explicit_rate` feeds the optimiser. Acceptance: P17 (STT on 2024-09-30, 2024-10-01, 2026-03-31, 2026-04-01) and seven contract notes costed by hand in the test docstrings, matched exactly (`tests/unit/costs/test_cost_model.py`); the estimator recovers a known spread on simulated trades and uses no later session (`tests/unit/costs/test_spread.py`). Impact parameters are priors, not calibrated; no real contract note was available |
| P2-03 DataPortal | Done on synthetic data; no real release read yet | `bt/data/portal.py`: `DataPortal.at(decision_ts)` gives a view that returns only rows known at that time (`published_at`, else the trade date at the time in `config/portal.yaml`, 19:00 IST, an ASSUMPTION): `bars` (raw, split-adjusted or total-return, adjusted with the corporate actions published by then), `universe` (index members as announced by then), `option_chain`, `snapshot_id`. A request beyond the decision date or a row without a knowledge time raises `LookaheadError`; a decision or a read inside an unopened holdout vault raises `VaultAccessError`. Acceptance: future-poisoning test (P1) on 50 decision times is byte-identical, and three planted lookahead bugs each fail it; P2 and vault tests (`tests/unit/portal/test_portal.py`). Not built: fundamentals (P1-13), intraday bars, F&O-eligible and liquidity universes, the log of vault openings (P2-08) |

Choices, verified facts and what is still UNVERIFIED: `docs/adr/0031-p2-market-rules-choices.md` (P2-01), `docs/adr/0032-p2-cost-model-choices.md` (P2-02) and `docs/adr/0033-p2-data-portal-choices.md` (P2-03).

## Needs the user

- Telegram bot token and chat id (finishes P0-08).
- Running `scripts/secrets-init.sh` on the machine that will hold the age key (finishes P0-07).
- The build environment's network policy blocks every data host (NSE, BSE, niftyindices, RBI, MOSPI, FRED). Real-data runs need either the jobs run on a machine in India, or these hosts allowed in the environment plus an Indian egress.
- An Indian egress IP to run the `check_cm_bhavcopy`, `check_fo_bhavcopy` and `ingest_corporate_actions` commands above and, later, the backfill (P1-20). Until then no real exchange file or feed has been parsed.
- A bucket and AWS credentials if RAW should live on S3 (optional; local disk is the default).
- A source for delisting records (exchange lists, exit prices, merger swap ratios): exchange archives or a vendor. Without one, stopped securities get the -55% replacement return.
- One real contract note per segment from the trading account (delivery, intraday, futures, options), to check the cost model against (P2-02).
- Open decisions from the spec: long-short or long-only, target capital, legal entity, licensed NSE feed timing, PIT fundamentals vendor, options in year one.

## Next

Every remaining P1 ticket needs real source files: P1-13 to P1-17 (fundamentals, shareholding, deals, macro, FII/DII flows), P1-20 (backfill, with the end-to-end daily job) and P1-21 (licensed feed), as do populating the security master from history and keying F&O contracts by `underlying_security_id`. Phase P2 (research core) is being built on synthetic data in the meantime: P2-04 (vectorised engine) is next, then P2-05 (event-driven engine).
