# 14 - Phased Build Plan, Tickets and Acceptance Criteria

Status: master build plan, 2026-12-08. Audience: the implementing LLM. One ticket = one pull request. A ticket is done only when its acceptance criteria pass in CI and the PR body lists the evidence. Section references (e.g. "02 s6.3") point to the spec files in this folder.

Execution mode: MANUAL (README R21). The system never sends orders; it produces trade tickets that a human places in the broker app.

Precedence: `00-README.md` decision register > this file > section files (02, 04, 07, 08, 10, 11) > the Claude Doc summary.

Calendar weeks assume one senior engineer working with an implementing LLM full time (ASSUMPTION). Phases overlap where dependencies allow. Live capital never moves faster than the gates, whatever the calendar says.

---

## Phase map

| Phase | Weeks | Goal | Exit gate |
|---|---|---|---|
| P0 Foundations | 1-2 | Repo, CI, config, calendars, infra skeleton | CI green; `docker compose up core` healthy |
| P1 Data spine | 2-7 | Survivorship-free PIT store, corp actions, index history, fundamentals, DQ | Data acceptance tests 02 s11 all pass; 2005-today backfilled |
| P2 Research core | 6-12 | Costs, MarketRules, both backtest engines, metrics, trial registry, factor library | Engine acceptance tests 08 s9 pass; IIMA and NSE momentum replications pass |
| P3 Signal + portfolio | 10-16 | Combination models, calibration, risk model BT-IND1, optimiser, sizing | E1/E2 pass G1-G9 on development data; risk model validation passes |
| P4 Live platform (paper) | 14-20 | Signal log, paper ledger, trade tickets, manual execution log, read-only reconciliation, runbook, UI v1, monitoring | Platform AT-01..AT-20 pass; paper trading of E1/E2 starts |
| P5 Text layer + events | 16-22 | Doc ingest, LLM extraction, gold set, event studies, event sleeve E3 | Gold-set thresholds met; at least one event type passes G1 out of sample |
| P6 F&O analytics + O1/O4 | 18-26 | Options analytics, surface, regulatory calendar, arb O1, hedge O4 | F&O acceptance tests 10 s6 pass; O1 paper running |
| P7 Pilot live | after P4 + 63 sessions paper | E1/E2 (and O1) with 10-25% of target capital, placed manually | P1 + P2 gates in 00-README; manual-trading checklist complete |
| P8 Scale and options | after P7 | Scale per P3 gate; O2/O3 paper -> pilot; React terminal full; v1.1 closing-auction execution | Per-sleeve gates |

Gate rule: any phase exit gate failure blocks every live step that depends on it. Research work may continue.

---

## P0 Foundations

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P0-01 | Repo skeleton | - | Layout per doc section 1.2; uv, ruff, mypy strict on `bt/core`, pytest, pre-commit | `uv run pytest` and `mypy` pass on empty modules |
| P0-02 | CI pipeline | P0-01 | GitHub Actions: lint, type, unit, coverage gate 85% on core/eval/costs, grep gate (no market orders, no secrets) | Failing lint or coverage blocks merge |
| P0-03 | Settings and config | P0-01 | Pydantic settings; YAML under `config/` with schema validation and config hash | Invalid YAML fails fast with field path |
| P0-04 | Time and calendars | P0-03 | IST/UTC helpers, `trading_calendar`, `expiry_calendar`, special sessions; tz-aware everywhere | Known holidays 2010-2026 and Tuesday/Thursday expiry switch on 2025-09-01 pass fixtures |
| P0-05 | Run manifest | P0-03 | `run_manifest.json`: git sha, config hash, release id, seeds, package versions | Two identical runs produce identical manifests and output hashes |
| P0-06 | Compose skeleton | P0-01 | Profiles `core`, `batch`, `live`; Postgres 17 + btree_gist + pgvector, Redis 7, Caddy, Prefect | `compose up core` healthy; health endpoint green |
| P0-07 | Secrets | P0-06 | sops + age, tmpfs Docker secrets, `.env.example` complete | No secret in image layers (scan) |
| P0-08 | Observability base | P0-06 | structlog JSON, Prometheus, Grafana, Alertmanager -> Telegram notifier stub | Test alert reaches Telegram |
| P0-09 | ADRs | P0-01 | `docs/adr/` with the decisions in 00-README | One ADR per decision row |

## P1 Data spine (owner spec: 02)

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P1-01 | Raw landing zone | P0-06 | Content-addressed raw store (local + S3), sha256, fetch log | Re-fetch of same file dedupes; manifest lists hash |
| P1-02 | HTTP client | P1-01 | Per-host rate limits, backoff on 403/429/5xx, cookie warm-up, browser impersonation option, host names from config | Mocked tests for 403/429/redirect to `.in` |
| P1-03 | Security master | P0-06 | `security`, identifier history (ISIN, symbol, series, BSE code), int64 `security_id`, tri-temporal columns, exclusion constraints | Kotak ISIN change 2026-01-14 maps to one `security_id`; rename fixture passes |
| P1-04 | CM bhavcopy parser legacy | P1-01 | Parser for pre-2024-07-05 files, unit normalisation | 20 random days reconcile to source row counts |
| P1-05 | CM bhavcopy parser UDiFF | P1-01 | Parser for 2024-07-08+ (34 columns) | Overlap-week reconciliation with legacy semantics |
| P1-06 | Delivery data | P1-04 | `sec_bhavdata_full` parser | Delivery % matches source on fixtures |
| P1-07 | F&O bhavcopy legacy + UDiFF | P1-01 | Contract master + EOD (settle, OI) | Lot sizes and expiries match exchange on fixtures (2024-11-20 revision) |
| P1-08 | BSE bhavcopy | P1-01 | Parser, BSE-only names | BSE-only fixture present in universe history |
| P1-09 | Corporate actions ingest | P1-03 | NSE + BSE CA feeds, manual override table, bitemporal | Gensol 2:1 bonus, Kotak split, RIL/JFS demerger present with correct dates |
| P1-10 | Adjustment engine | P1-09 | Price/share factors (CRSP style), total-return series, adjust-on-read, materialised per release | RIL/JFS factor 2580/2841.85; every auto factor matches exchange adjusted prev close on ex-date within 0.1% |
| P1-11 | Delisting returns | P1-10 | Exit price or replacement return (-55% default, config) | P5 pitfall test: every delisted holding gets terminal cash event |
| P1-12 | Index membership history | P1-03 | Backward rebuild from niftyindices press releases; dummy constituents; tracking check | Rebuilt Nifty 50 index tracks official within tolerance for 2010-2026; JFS window shows 51 members |
| P1-13 | Fundamentals XBRL | P1-03 | XBRL fetch + parse (Ind AS), long format, `published_at` from announcement, restatements as new rows, imputed knowledge time flag | Balance-sheet identity within 1%; restatement fixture keeps first vintage |
| P1-14 | Shareholding, pledge, insider, deals | P1-03 | Parsers for shareholding pattern, SAST pledge, PIT insider trades, bulk/block | Fixture counts match exchange pages |
| P1-15 | Flows and surveillance | P1-03 | FII/DII, participant OI, ASM/GSM/ESM, F&O ban, price bands | Daily files load; missing day raises DQ event |
| P1-16 | Macro series | P1-03 | RBI DBIE, MOSPI, FRED with release time and vintages | CPI vintage fixture returns the first print as of release date |
| P1-17 | AMFI MF portfolios | P1-03 | Monthly scheme holdings with fallback lag | One month reconciles to AMFI totals |
| P1-18 | DQ framework | P1-04 | 21 pandera/SQL checks, freshness SLAs, cross-source reconciliation, STALE flags | Injected bad rows trigger the right checks |
| P1-19 | Release manifests + snapshots | P1-10 | `release_id`, file hashes, DataPortal reads by release | Re-run of a backtest on the same release reproduces hashes |
| P1-20 | Backfill 2005-today | all above | Full history load from an Indian IP | Row counts within estimate (~12M CM, ~140M F&O); all 02 s11 tests pass |
| P1-21 | Licensed feed switch | P1-20 | Adapter for NSE licensed EOD feed (same canonical schema) | ASK USER before purchase; contract test passes on sample |

## P2 Research core (owner specs: 08, 07 s2, 04 s2-3)

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P2-01 | MarketRules registry | P0-04 | Dated rules: lots, bands, tick, expiry weekday, settlement cycle, STT/charges, margins, limits | Fixtures on 2022-02-25, 2023-01-27, 2024-10-01, 2024-11-20, 2026-04-01 |
| P2-02 | CostModel | P2-01 | Statutory table + half-spread (Abdi-Ranaldo historical) + power-law impact; one function for all users | P17 charges-regime test; hand-computed contract notes match to Rs 1 |
| P2-03 | DataPortal | P1-19 | PIT access by `knowledge_ts <= decision_ts`, vault enforcement | Future-poisoning test (P1) passes; VaultAccessError raised |
| P2-04 | Vectorised engine | P2-02, P2-03 | Weights in, net returns out, t+1 execution | Parity with event engine on buy-and-hold (P26) |
| P2-05 | Event-driven engine | P2-02, P2-03 | 14-step day order (08 s3.4), FillModel rules, margin, expiry, CA on positions | 08 s9 engine tests pass; deterministic state hash |
| P2-06 | Metrics library | P2-04 | All formulas in 08 s6 incl. PSR, DSR, Lo SE, NW, ECE, Brier | Known-answer tests vs hand calculations |
| P2-07 | Validation library | P2-06 | Purged k-fold, embargo, CPCV, CSCV PBO, MinBTL/MinTRL, SPA/StepM (arch) | Synthetic noise strategies fail gates; planted-signal strategies pass |
| P2-08 | Trial registry | P2-04 | MLflow backend; engine refuses runs without `hypothesis_id`; hypothesis YAML template | P25 registry completeness test |
| P2-09 | Pitfall suite | P2-05 | All 27 tests of 08 s7 in CI | Each test has a failing fixture proving it catches the bug |
| P2-10 | Factor preprocessing | P2-03 | 04 s2.4 pipeline: coverage gate, MAD winsorise, rank-gauss, neutralise, FIN split | Unit tests per step; no time-series leakage (P20) |
| P2-11 | Price/volume factors F01-F18 | P2-10 | Factors per 04 s3.1 | NSE momentum index constituents overlap >= 80% |
| P2-12 | Fundamental factors F19-F39 | P2-10, P1-13 | Factors per 04 s3.2-3.3 | IIMA HML/WML replication corr >= 0.85; FIN factors never computed for non-FIN accounting |
| P2-13 | Event/ownership factors F40-F48 | P2-10, P1-14 | SUE, EAR, insider, pledge, FPI, MF, index probability | PEAD replication shows positive drift 2008-2022 |
| P2-14 | Single-factor validation report | P2-11..13 | Stage A report (IC, decay, deciles, sub-periods) nightly | Report renders for all 48 factors; live/candidate status computed |
| P2-15 | Baseline portfolios | P2-04 | Nifty 50/500 TRI, equal-weight, simple momentum, simple quality | Shown on every strategy report |
| P2-16 | Streamlit research UI | P2-14 | Factor explorer, data validation pages | Opens on research host |

## P3 Signal engine, risk model, portfolio (owner specs: 04 s4-7, 07 s3-6)

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P3-01 | Targets | P2-03 | Residual returns y_5/21/63 with t+1 skip, overlap weights | Label leakage test (P21) passes |
| P3-02 | Linear baseline | P2-14 | Shrunk-IC max-ICIR weights + ridge, caps, smoothing | Reproducible weights; IR decomposition printed |
| P3-03 | LightGBM regression + LambdaRank | P3-01 | Members per 04 s4.5, purged CV | Must beat baseline net of costs OOS to be enabled (T14) |
| P3-04 | MLP ensemble | P3-01 | 10-seed MLP | Same as P3-03 |
| P3-05 | Ensemble and neutralisation | P3-02..04 | Member filter, family equal weight, partial neutralisation, horizon blend, smoothing, crowding guard | Style exposures bounded; crowding guard fixture |
| P3-06 | Calibration and labels | P3-05 | Isotonic/Platt maps, Grinold expected returns, BUY/HOLD/AVOID frozen thresholds | ECE <= 0.03 OOS; BUY ~15%, AVOID ~15% on 2010-2018 |
| P3-07 | Regime model | P3-01 | 3-state HMM filtered probs + rules overlay | No smoothed-probability use (leak test) |
| P3-08 | Risk model BT-IND1 | P1-20 | Factors, WLS, covariance (84/504/42), eigenfactor, VRA, specific risk | Bias stats within [0.91, 1.09] on test portfolios (07 s5.8) |
| P3-09 | PCA challenger | P3-08 | 20-factor PCA, alarms | Alarm fixture triggers |
| P3-10 | Optimiser | P3-08, P2-02 | cvxpy SPO per 07 s3, infeasibility ladder, lot rounding | 07 s11 optimiser tests pass; never relaxes ban/position/margin |
| P3-11 | Sizing and drawdown control | P3-10 | Vol target, Kelly ceiling, Grossman-Zhou multipliers, sleeve ERC | Fixture NAV paths produce 0.75/0.5/0.25 multipliers |
| P3-12 | VaR, stress, limits | P3-08 | FHS VaR/CVaR, LVaR, 13 historical + 9 hypothetical scenarios, limits table | Kupiec/Christoffersen backtest runs; limits block in sim |
| P3-13 | E1/E2 full validation | P3-01..12 | Registered hypotheses, CPCV, DSR, PBO, robustness, capacity | G1-G9 pass on development data (do not open vault yet) |
| P3-14 | Vault opening | P3-13 | One-shot holdout evaluation | G10 pass, logged irreversibly; else hypothesis killed |

## P4 Live platform in paper mode (owner spec: 11 s2, s4, s6-8)

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P4-01 | Ops host + standby | P0-06 | Lightsail Mumbai 16 GB + 4 GB, static IPs A/B, WireGuard | Egress IP metric = whitelist |
| P4-02 | Signal log | P0-06 | Hash-chained append-only table, single writer, triggers, verify_chain, S3 Object Lock anchor | Tamper test: any update/delete fails; chain break detected |
| P4-03 | Signal run flow | P3-13, P4-02 | Prefect EOD flow: ingest -> DQ -> quant-core -> targets -> intents | DQ fail blocks run; stale targets flagged |
| P4-04 | Paper ledger | P2-05 | Paper fills with backtester fill/cost code for every intent | Shadow backtest parity <= 0.5% NAV L1 on 95% of days |
| P4-05 | Broker read-only data link | P4-01 | Kite Connect (or Kite MCP read-only) for quotes, holdings, positions, tradebook; NO order endpoints called anywhere; CSV import fallback for holdings/tradebook | CI grep: no place/modify/cancel order calls in codebase |
| P4-06 | Trade-ticket generator + pre-trade checks | P4-03 | Ranked tickets per name: side, qty (lots/shares), limit price band, urgency, expected cost, reason; pre-trade checks (bands, lots, freeze qty, ban, ASM/GSM, risk limits) run before a ticket is shown; export as Kite basket CSV / printable sheet | Ticket never violates a risk limit; quantities are lot multiples |
| P4-07 | Manual execution log | P4-06 | Trader marks each ticket done / partial / skipped with actual fill price and time (UI form or tradebook import); hash-chained | Every ticket closed by EOD with a status |
| P4-08 | Reconciler (read-only) | P4-05 | Broker holdings/positions/tradebook vs internal book at 08:20, 15:45 and 16:20; EXTERNAL trades tagged | Injected mismatch raises P1 and blocks next-day tickets until resolved |
| P4-09 | Risk alarms (manual kill) | P4-08 | K0-K5 thresholds as alerts with prescribed manual action (stop new tickets, cut gross, flatten list); intraday P&L and VaR monitor from read-only quotes | Each threshold fires a Telegram P1 with the action list |
| P4-10 | Market data gateway | P4-05 | Read-only ticks -> bars, staleness | Stale > 30 s flags tickets as stale |
| P4-11 | API v1 | P4-02..10 | Endpoints in 11 s6, WebSocket topics | Latency targets met on VPN |
| P4-12 | UI v1 (Streamlit or React minimal) | P4-11 | SIG, TGT, TICKETS, EXEC log, POS, PNL, RISK, RECON, HLTH | Ticket -> manual fill -> recon flow end-to-end |
| P4-13 | Runbook automation | P4-03..10 | Daily IST schedule (doc 9.1) as Prefect + supervisors | One full simulated trading day passes |
| P4-14 | Monitoring and alerts | P0-08 | Metrics and rules in doc 13.2 | Each rule fires on an injected fault |
| P4-15 | Backups and DR | P4-01 | WAL-G, replica, restore test, failover runbook | Restore test green; failover drill within 30 min |
| P4-16 | Start paper trading E1/E2 | P4-01..15 | Daily paper run | 63-session clock starts |

## P5 Text layer and events (owner spec: 11 s3, 04 s6)

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P5-01 | Doc ingest | P1-02 | NSE/BSE announcement pollers, raw store, `published_at` | No missed announcements vs exchange list over 5 days |
| P5-02 | Parsing pipeline | P5-01 | pdftotext, docling, Surya OCR, VLM fallback, Hindi handling | Parse success >= 98% on sample |
| P5-03 | Event taxonomy + R0 rules | P5-01 | 31 codes, subject-line rules | R0 resolves >= 40% of volume |
| P5-04 | Gold set | P5-02 | 600 announcements, 120 results with XBRL, 60 transcripts, double-labelled | Inter-annotator agreement reported |
| P5-05 | LLM extraction (R1/R2/R3) | P5-03 | Schemas, routing, validation, cache, budget guard, cost log | ASK USER for API key; gold-set thresholds met |
| P5-06 | Lookahead controls | P5-05 | Model registry with cutoffs, LAP test, judgment-feature backtest block | Engine refuses pre-cutoff judgment features |
| P5-07 | Event-study library | P2-06 | CAR/BHAR, Patell, BMP, Kolari-Pynnonen | Known-answer test on synthetic events |
| P5-08 | Event studies per type | P5-07, P5-05 | Studies for each catalogue event | Report per event type with OOS significance |
| P5-09 | Event sleeve E3 | P5-08 | Validated events into score/sleeve | G1-G9 for E3 |
| P5-10 | RAG explain | P5-02 | pgvector + FTS + RRF, as-of filter, citations | Every claim cites doc:page; empty window says so |
| P5-11 | Freeze-entries rule | P5-05 | Red-flag events block new longs until cleared | Fixture auditor resignation blocks BUY |

## P6 F&O analytics, arbitrage and hedge (owner spec: 10)

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P6-01 | Regulatory calendar | P2-01 | Dated F&O parameters (10 s1) | Backtests read parameter in force; fixtures for 2024-11-20, 2025-09-01, 2026-01, 2026-04-01 |
| P6-02 | Black-76 + IV solver | P6-01 | Parity forward, minute clock, variance clock | Matches py_vollib to 1e-6; robust on wings |
| P6-03 | SVI/SSVI surface | P6-02 | Per-expiry SVI + Durrleman check, SSVI global | No static arbitrage on fitted surfaces |
| P6-04 | Vol metrics + RV estimators + VRP | P6-03 | 10 s2.4-2.6 | Known-answer tests |
| P6-05 | India VIX replication | P6-03 | 10 s2.7 | Tracks published VIX within tolerance |
| P6-06 | Greeks book + scenario grid | P6-02 | 10 s2.8, s4.2 | Grid runs in < 5 s for the book |
| P6-07 | SPAN replication | P6-01 | Parse risk-parameter file, ELM, expiry add-ons | Within 5% of broker margin |
| P6-08 | Positioning analytics | P1-15 | OI build-up, PCR variants, max pain, basis, rollover, participant OI | Panels render; features registered as research-only |
| P6-09 | O1 arbitrage engine | P6-07, P2-02 | Basis screen, cost-aware entry, physical settlement handling | Backtest vs Nifty 50 Arbitrage Index; paper starts |
| P6-10 | O4 hedge overlay | P6-06 | Beta hedge + put spread/collar rules | Drawdown and CVaR reduction per rupee reported |
| P6-11 | O2/O3 backtests | P6-03, P6-09 | Defined-risk short premium with filters | G1-G9 per sleeve; stress cells within limits |
| P6-12 | Options UI | P6-03 | OMON, IVS, VRP, OPOS | Renders live in paper mode |

## P7 Pilot live

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P7-01 | Manual-trading checklist | P4 | Broker account, read-only API key only, no order endpoints, tradebook import working, tax/contract-note process | All items signed; ASK USER for broker steps |
| P7-02 | Paper gate review | P4-16 | 63 sessions paper report | P1 gate passes |
| P7-03 | Go live 10-25% | P7-01, P7-02 | Trader places tickets manually in the broker app, CNC equity | Daily live-vs-paper shortfall tracked; >= 95% tickets executed same day |
| P7-04 | TCA loop | P7-03 | Perold IS decomposition, monthly impact refit | Slippage <= 1.5x model |
| P7-05 | Pilot gate review | P7-03 | 3-month pilot report | P2 gate passes |

## P8 Scale and options

| ID | Ticket | Depends | Deliverable | Acceptance |
|---|---|---|---|---|
| P8-01 | Scale steps | P7-05 | 25% -> 50% -> 100% | P3 gate per step |
| P8-02 | O2/O3 paper -> pilot | P6-11 | 3-month paper, stress review | Sleeve gates; no naked shorts |
| P8-03 | React terminal full | P4-11 | All panels in doc 12.2, command bar | Latency targets; linked panels |
| P8-04 | Execution timing study | P7-04 | Compare manual fill windows (open, midday, last hour) via TCA | Adopt the cheapest window that the trader can staff |
| P8-05 | (dropped) Auto-execution | - | Out of scope: trading is manual (R21) | - |

---

## Things the implementing LLM must ask the user before doing

- Buying or subscribing: NSE licensed EOD feed, Kite Connect, Dhan Data API, NSE historical trade data, PIT fundamentals vendor, Lightsail hosts, Anthropic API.
- Entering any credential.
- Any code that could place, modify or cancel an order (forbidden by R21; requires the user to reverse R21 first), and every capital step.
- Destructive migrations on populated tables.
