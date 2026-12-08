# BharatTerminal Spec Pack - README for the implementing LLM

Date: 2026-12-08. Status: plan only. No code exists yet. Build starts only when the user says so.
Human-readable summary: Claude Doc "BharatTerminal - Master Build Spec v1" (https://claude.ai/artifact/Ffkcue6qRCAL1goeT5e94G).

## 1. What this is

An institutional-grade quant research and trading system for Indian markets (NSE/BSE cash, F&O, macro): a point-in-time data spine, a factor library, a deterministic signal engine with calibrated BUY/HOLD/AVOID labels, a risk model and optimiser, an evaluation harness with overfitting controls, a human-approved live execution path, an LLM text layer that only extracts features and explains, and a Bloomberg-style terminal.

Execution is MANUAL (R21): the system recommends, a human trades.

Prime directive: capital follows evidence. No strategy gets live capital until it passes gates G1-G11 (08 s5.3), P1 paper (>= 63 sessions), P2 pilot and P3 scale steps.

## 2. Files and precedence

| Order | File | Role |
|---|---|---|
| 1 | `00-README.md` (this file) | Decision register; overrides everything below where they conflict |
| 2 | `14-build-plan.md` | Phases, tickets, acceptance criteria, ask-the-user list |
| 3 | `research/02-data-spine.md` | Data spine (owner of data contracts) |
| 3 | `research/04-alpha-signals.md` | Factors, combination, calibration, events, regimes |
| 3 | `research/07-portfolio-risk-execution.md` | Costs, optimiser, sizing, risk model, limits, execution, TCA |
| 3 | `research/08-validation.md` | Backtest engines, validation, metrics, pitfalls, governance |
| 3 | `research/10-fno-options.md` | F&O market structure, options analytics, strategies, options risk |
| 3 | `research/11-platform-llm-ops.md` | Architecture, LLM layer, live ops, compliance, API, UI, infra |
| 4 | Claude Doc | Summary for humans |

Section ownership when two section files disagree on a topic not in the register: the file that owns the topic wins (data contracts -> 02; costs and risk limits -> 07; engine and gates -> 08; options -> 10; platform, OMS, LLM -> 11; factors and labels -> 04).

## 3. Decision register (cross-section conflicts resolved)

| # | Topic | Conflict | Decision |
|---|---|---|---|
| R1 | Database | 02 says Postgres 16+, 11 says 17; earlier draft said TimescaleDB | PostgreSQL 17 + btree_gist + pgvector as system of record. Parquet + DuckDB for market data. ClickHouse phase 2 for minute bars. No TimescaleDB, ArcticDB, kdb+ or Kafka |
| R2 | Orchestrator | 11 Q3 asks Prefect vs Dagster | Prefect 3 self-hosted for batch flows only; live services are supervised containers |
| R3 | Tradable universe liquidity | Earlier draft 20d median >= Rs 5 cr | 04 D1: 63-day median traded value >= Rs 10 cr, >= 240 sessions history, circuit-hit ratio < 20% over 252d, ASM/GSM excluded. Risk-model coverage universe stays broader (07 s5.1) |
| R4 | Delisting return | 02: -55% default (Shumway); 04: -100% compulsory | -55% default when no exit price, configurable; every backtest report also shows the -100% sensitivity. 0% for mergers with a known swap ratio |
| R5 | Execution timing | 07 D6: solve 14:15, execute 14:30-15:30; 11 runbook: approve 08:45-09:10, execute from 09:20; 08 D3 default fill VWAP_NEXT | v1: signal + optimiser run after EOD data (19:45), human approval next morning 08:45-09:10, VWAP schedule 09:20-15:00 (matches backtest VWAP_NEXT from bhavcopy turnover/volume). v1.1: intraday 14:15 re-solve with closing-auction participation, only if TCA shows benefit |
| R6 | Kill switch | 07 has K0-K5; 11 has L1-L3 | One ladder: K0-K5 from 07 s8. 11's L1 HALT_NEW, L2 CANCEL_ALL, L3 FLATTEN are the actions those levels invoke. FLATTEN always needs a human click |
| R7 | Position limits in pre-trade checks | 11 default max position 8% NAV | Pre-trade checks read `config/risk.yaml`, whose values are 07 s6.1 (long 3% soft / 4% hard, short 2% / 3%). 11's defaults are placeholders |
| R8 | Paper trading length | 08: max(60 sessions, 6 cycles, 2 expiries); doc gates: 63 sessions | max(63 sessions, 6 rebalance cycles, 2 monthly expiries for F&O) |
| R9 | Calibration bar | v2 brief ECE < 0.05 | ECE <= 0.03 and Brier skill > 0 (04 T16, 08 G11) |
| R10 | Signal horizon | v2 brief had 5/21/63/252d | 5/21/63d models; 252d dropped from v1 (blend 0.2/0.6/0.2) |
| R11 | Size factor | v2 brief listed size among factors | Size is a neutralisation variable only (negative premium in India) |
| R12 | LLM signals | v2 brief allowed LLM agents | LLMs produce typed features and explanations only; judgment features usable only post-cutoff |
| R13 | Shorting | - | Shorts only via single-stock futures; SLB out of scope v1; no overnight cash shorts |
| R14 | Longs via futures | - | Longs in cash; SSF longs only for F&O names with expected hold < 10 sessions (roll STT ~67 bps/yr) |
| R15 | Options | - | No naked short options live; defined-risk structures only until 3-month paper + stress review |
| R16 | Automation | - | Every order human-approved through P7; exits-only automation is a separately reviewed P8 item. Internal order cap 5/s (SEBI threshold 10/s) |
| R17 | Market orders | - | Never. Every child order is a limit order; CI grep gate |
| R18 | Hosting | - | Ops host in Mumbai with static IP A, standby with static IP B; research host never holds order credentials |
| R19 | Fundamentals vintage | - | Backtests use first-reported values; restatements stored as new rows |
| R21 | Execution mode | Spec assumed API orders via OpenAlgo under the SEBI retail algo framework | **MANUAL TRADING (user decision 2026-12-08).** The system never sends, modifies or cancels orders. It produces trade tickets (side, qty, limit band, urgency, expected cost, reason) and a Kite basket CSV; the trader places orders in the broker app and logs fills (form or tradebook import). Broker APIs are used read-only (quotes, holdings, positions, tradebook). OpenAlgo order path, OMS submission, static-IP whitelisting, algo undertaking, rate limiter and auto kill-switch cancellation are out of scope; kill levels become alerts with prescribed manual actions. Overrides R5, R6, R16, R17 order-path parts and 11 s4.4-4.5, s5. Manual-mode adjustments: E1/E2 weekly rebalance + daily risk-only tickets, ~20 tickets/day cap, 5d sleeve weight 0.1, brackets as broker GTT/OCO placed by the trader, O3 only if hedges can be done twice daily, override log scored as its own signal |
| R20 | Timestamps | 02 tri-temporal vs 08 `knowledge_ts` naming | `published_at` (02) is the `knowledge_ts` used by 08's DataPortal; `sys_period` + `release_id` for audit replay |

## 4. How to work

1. Read this file, then `14-build-plan.md`, then the section file for the current ticket.
2. One ticket = one PR. PR body: ticket id, summary, tests added, acceptance evidence, any `UNVERIFIED` items touched.
3. Before coding anything marked UNVERIFIED, check the primary source (SEBI/NSE/BSE circulars, broker docs) and record the URL in the PR. If it cannot be verified, make it config and flag it.
4. Ask the user before: any purchase or subscription, any credential, static-IP or broker paperwork, any live order path, each capital step, destructive migrations.
5. Never relax a gate to make a strategy pass. A failed vault kills the hypothesis id.
6. Never write code that places, modifies or cancels orders (R21), and never give an LLM any order tool.
