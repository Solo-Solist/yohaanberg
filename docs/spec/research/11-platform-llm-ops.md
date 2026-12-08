# 11 - Platform, LLM Text Layer, Live Operations, Terminal UI/API, Infra, Compliance

Section owner: platform-llm-ops research agent. Research date: 2026-12-08. Status: draft spec for the implementing LLM.
Conventions: "MUST/SHOULD/MAY" are normative. "UNVERIFIED" marks facts that could not be confirmed on a primary or broker page. All times are IST (UTC+05:30). Money is INR unless marked USD.

---

## 0. Decisions (read first)

| # | Decision | Rationale (short) |
|---|---|---|
| D1 | **Modular monolith in Python 3.12, one repo, several long-running processes.** No microservice mesh. | Small team. NautilusTrader runs one single-threaded core per node and recommends putting multiple strategies in one process [S9]. Regulation caps us at about 10 orders/sec anyway [S2][S4]. |
| D2 | **PostgreSQL 17 is the system of record** (orders, fills, signal log, LLM features, docs, pgvector embeddings). **Parquet + DuckDB** hold the research lake (bars, bhavcopy, factor panels). **Redis 7 Streams** carry live messages (ticks, order events, alerts). **No Kafka.** | The event volume is small: at most a few thousand subscribed instruments, at most 10 OPS by rule, and roughly 10^3 to 10^4 documents/day. Kafka adds ZooKeeper/KRaft operations, schema registry and JVM tuning for no gain. Nautilus also uses Redis as an optional message-bus backing [S9]. |
| D3 | **Two hosts.** (a) **Ops host**, Mumbai region, static IP, holds broker credentials and runs live services. (b) **Research host** (workstation or any cloud) with no order credentials. Research publishes artifacts (model files, target weights) to the ops host through a signed, pull-only channel. | Keeps blast radius small and keeps the static-IP host minimal. The static IP only matters for order placement [S6]. |
| D4 | **Broker connectivity goes through self-hosted OpenAlgo** on the ops host, bound to loopback only. Primary broker: Zerodha Kite Connect (Rs 500/month, includes WebSocket and historical data [S6]). A secondary broker account (Dhan or Upstox) is configured in OpenAlgo for data failover only. | OpenAlgo gives one REST/WebSocket API over 37 Indian brokers, an Analyzer sandbox, a WebSocket proxy, Telegram hooks and an MCP server [S12][S13][S14]. It avoids writing per-broker adapters. |
| D5 | **Orchestration: Prefect 3, self-hosted** (Postgres backend), for batch flows only (EOD ingest, signal run, LLM batches, reports, backups). **Live services (market data, OMS, risk, reconciliation) are NOT orchestrator tasks.** They run as supervised long-running containers. | Prefect is the lightest option with plain-Python `@flow`/`@task` [S27]. Dagster's asset lineage is attractive for research but heavier. Airflow is heaviest. This is revisited in open question Q3 if the data-layer section chooses Dagster. |
| D6 | **Every live order needs human approval** (Phase 1 to 3). The system stages orders, a human approves a batch in the UI, and only then are orders sent to OpenAlgo. Auto-execution is a later, separately gated phase limited to exits and risk reductions. | Brokers are liable for all API orders. All API orders are treated as algo orders [S2]. Human gating reduces regulatory and operational risk for a one-trader account. |
| D7 | **Compliance posture: "tech-savvy individual client, self-built algo, own account, below 10 OPS".** Internal hard cap 5 OPS and 150 orders/min. Generic exchange algo-ID tagging is applied by the broker. Static IP primary plus secondary. Daily manual 2FA login. No market orders. Never share strategies or signals with third parties. | This stays inside the unregistered-algo lane [S2][S4][S5][S7]. Sharing or selling strategies would require empanelment and, for black-box logic, an RA licence [S8]. |
| D8 | **LLMs never produce signals.** They output typed features (event type, numbers, flags, tone scores) into versioned tables. The deterministic quant core decides whether to consume them. LLMs also write explanations and reports. | Matches the project charter. Limits model risk. |
| D9 | **Model routing:** Claude Haiku 5.5 for bulk classification and extraction. Claude Sonnet 5.5 for transcripts, results PDFs, schemes of arrangement, and escalations. Batch API for anything not needed within 30 minutes. Open-weight Qwen 3.6 class is a planned fallback and a contamination control, not the primary. | Haiku 5.5 costs $0.10/$0.50 per MTok (prompts up to 100K tokens), with batch at $0.05/$0.25 and cache hits at $0.01. Sonnet 5.5 costs $2/$10, with batch at $1/$5 [S20]. |
| D10 | **Lookahead control for LLM features:** each feature row stores `model_id` and `model_training_cutoff`. Judgment features (tone, sentiment, guidance direction) MUST be evaluated only on documents published after the model's cutoff, with entity masking and a Lookahead-Propensity test. Pure factual extraction (numbers, dates, event type) may be backfilled, but only after reconciling it against structured sources (XBRL, exchange fields). | Memorisation is widespread and masking only partly works [S17][S18][S19]. |
| D11 | **Signal log is append-only and hash-chained.** The daily head hash is anchored to an S3 Object Lock (WORM) bucket and sent to Telegram. | Gives a tamper-evident research record. Brokers must keep audit trails for 5 years [S7], and we keep our own log for the same period. |
| D12 | **Single VM with Docker Compose, no Kubernetes.** Ops host: AWS Lightsail Mumbai, 16 GB plan ($84/month, static IP included) [S24], plus a 4 GB warm standby ($24/month) holding the secondary static IP. | One person can run it. k8s adds control-plane cost and failure modes that are not justified at this scale. |
| D13 | **UI:** React 19 + TypeScript + Vite, TradingView Lightweight Charts v5 (Apache-2.0, attribution required [S22][S23]), AG Grid Community, and a Bloomberg-style command line. **API:** FastAPI (REST + one multiplexed WebSocket). **Access:** reachable only over WireGuard/Tailscale, never on the public internet. | Low latency, small bundle (Lightweight Charts base is about 35 kB [S22]), and a familiar UX for terminal users. |

---

## 1. Reference architectures - what we copy and what we skip

| System | Relevant design | Adopt in BharatTerminal |
|---|---|---|
| **Microsoft Qlib** [S10] | Loosely coupled modules (data, model, strategy/executor, analysis), each usable alone. Offline or online data server. `qrun` runs a YAML-configured workflow (dataset, train, backtest, evaluate). Point-in-time database. Nested strategies and executors. RD-Agent for automated factor mining. | Research host only. YAML experiment configs and a "recorder" concept (every run stores config hash, data snapshot id, metrics, artifacts). Qlib's PIT idea maps to our `available_at` column. **Do not** run Qlib on the ops host. Note that Qlib now restricts unpickling recorder artifacts without `trusted=True` [S10], so artifact signing is needed (see 3.9). |
| **QuantConnect LEAN** [S11] | Algorithm manager syncs data, delivers it to `OnData(Slice)`, processes orders and updates state. The same algorithm code runs in backtest and live, with portfolio and reality models. | **Backtest/live parity:** the quant core exposes one pure function `generate_targets(as_of, data_view) -> TargetPortfolio`. The backtester and the live signal run call it identically. |
| **NautilusTrader** [S9] | Kernel, MessageBus (pub/sub, req/rep, command/event endpoints), Cache, DataEngine, ExecutionEngine, RiskEngine. Backtest, sandbox and live contexts. Single-threaded core with I/O on background threads. Optional Redis-backed bus. Crash-only design: abort on panic, supervisor restarts, recovery through normal startup. Venue commands are never blindly retried; reconciliation handles them. | Copy the **component split** (DataEngine, RiskEngine, ExecutionEngine/OMS, Cache), the **crash-only + reconcile-on-start** pattern, and the **no blind retry** rule. Consider Nautilus itself as the Phase 4 execution engine for intraday work (Q5). |
| **OpenBB Platform / ODP** [S15] | `openbb-core` on FastAPI + Pydantic. Provider extensions implement a TET fetcher (Transform query, Extract raw, Transform to standard `Data` model). Routers subclass `fastapi.APIRouter`. One codebase serves both a Python interface and a REST API. | Use the **TET provider pattern** for every data adapter (NSE, BSE, broker, RBI/MOSPI). Use the **standard model + provider** split so the quant core never sees vendor schemas. Same Pydantic models for Python and REST. |
| **OpenAlgo** [S12][S13][S14] | Self-hosted Flask + React app with SQLite and DuckDB. REST `/api/v1`, WebSocket proxy on 127.0.0.1:8765, Flask on 127.0.0.1:5000. Default limits 50 req/s overall and 10 orders/s. Analyzer mode (sandbox, Rs 1 crore virtual capital by default, live prices, margin enforced). Action Center (semi-auto approval queue). Telegram bot. MCP server with 49 tools; remote transport is OAuth 2.1 and off by default. | **Execution gateway** and **paper-integration sandbox**. We keep our own OMS, risk engine and approval flow, and use OpenAlgo as a broker abstraction. Its MCP server stays **disabled**: LLMs must not have order tools (D8). |

### 1.1 Broker API limits (design inputs)

| Broker | Order rate | Other limits | WebSocket | Historical | Session |
|---|---|---|---|---|---|
| Zerodha Kite Connect | 10/s per client account; 400/min; 5,000/day per user/API key; 25 modifications per order [S5][S6] | Quote 1 req/s; historical 3 req/s; others 10 req/s [S5] | 3 connections per API key x 3,000 instruments (forum moderator statement [S26]; official doc not opened, so UNVERIFIED) | Days per request: minute 60; 3/5/10-min 100; 15/30-min 200; 60-min 400; day 2,000. Minute data from about 2015 [S25] | Access token valid for the trading day and expires the next morning before market open. A new login invalidates the old token [S6] |
| Upstox | Regular algo orders 10/s, 500/min, 2,000/30 min. Registered algos 50/s [S28] | Standard APIs 50/s, 500/min, 2,000/30 min [S28] | 2 connections (5 on Plus). LTPC 5,000 keys; Greeks 3,000; Full 2,000 [S28] | not opened | Market orders not allowed via API; MPP on by default; MCX API temporarily disabled [S29] |
| Dhan | Orders 10/s; data 5/s; quotes 1/s; non-trading 20/s [S30] | per-minute/day: see Dhan docs (not opened) | 5 connections x 5,000 instruments = 25,000 [S31] | not opened | not opened |

Design rules that follow from this table:
- **R-LIM-1:** The OMS token bucket is 5 orders/s and 150 orders/min, summed over place, modify and cancel. Invalid requests count against broker limits [S6], so pre-validation is mandatory.
- **R-LIM-2:** The historical backfill client respects 3 req/s for Kite, chunked by the per-interval day caps above. Backfill runs only between 20:00 and 07:30.
- **R-LIM-3:** Live subscriptions are capped at 2,500 instruments per Kite connection, which leaves headroom. The universe manager decides which instruments get Full mode and which get LTP only.

---

## 2. Component architecture

### 2.1 Process and container map (ops host)

```
                +-------------------- ops host (Mumbai, static IP A) --------------------+
 Broker  <----> | openalgo (Flask :5000, WS proxy :8765, loopback only)                    |
 (Kite)         |      ^ REST /api/v1          | WS ticks/order updates                    |
                |      |                       v                                           |
                |  oms-risk  <--- Redis Streams ---  md-gateway                             |
                |  (OMS, pre-trade risk,      (ticks->bars, staleness,                      |
                |   reconciler, kill switch)   universe mgr)                                |
                |      |  ^                       |                                         |
                |      v  |                       v                                         |
                |  postgres 17 (+pgvector)  <--- api (FastAPI REST + WS /ws)  <--- caddy <-- WireGuard
                |      ^                           ^                                        |
                |      |                           |                                        |
                |  prefect-server + prefect-worker (EOD ingest, signal run, reports, LLM batches)
                |  doc-ingest (NSE/BSE pollers, PDF parse/OCR)   llm-worker (extraction, explain)
                |  notifier (Telegram)   prometheus/grafana/loki/alertmanager   backup (wal-g)  |
                +--------------------------------------------------------------------------+
 research host (no order creds): Qlib/backtests/model training -> signed artifacts -> ops host pull
 standby host (Mumbai, static IP B, registered as broker secondary IP): postgres replica + cold containers
```

### 2.2 Components, responsibilities, interfaces

| Component | Responsibility | Inputs | Outputs / interface | Failure behaviour |
|---|---|---|---|---|
| `openalgo` | Broker abstraction, sessions, order routing, sandbox (Analyzer) | Broker login (daily 2FA), REST from `oms-risk` | Broker REST/WS, local WS proxy | If it is down, `oms-risk` moves to L1 kill (no new orders) |
| `md-gateway` | Subscribe ticks through the OpenAlgo WS proxy, build 1-minute bars, compute staleness, publish | OpenAlgo WS | Redis streams `md.tick.{exchange}`, `md.bar1m`; Postgres `bars_1m` (Timescale optional) | Reconnect with jittered backoff. Any symbol with more than 30 s of staleness in market hours raises `DATA_STALE` |
| `oms-risk` | Order state machine, pre-trade risk, OPS limiter, approval enforcement, reconciler, kill switch | `order_intents` (from signal run), approvals (from API), broker order updates | REST calls to OpenAlgo; tables `orders`, `order_events`, `fills`, `positions_internal`; stream `oms.events` | Crash-only. On start it reconciles with the broker before accepting any command, and never blindly retries a timed-out submit [S9][S13] |
| `doc-ingest` | Poll NSE/BSE announcements, fetch attachments, content-address them, detect scanned pages, parse/OCR | Exchange endpoints, IR pages | `documents`, `doc_pages`, `doc_chunks` (+ embeddings); stream `doc.new` | Per-source circuit breaker; documents that fail parsing go to a review queue |
| `llm-worker` | Route, call LLM, validate, persist features; explanation jobs | `doc.new`, scheduled batch jobs | `llm_extractions`, `event_features`, `llm_calls` (cost log) | Retries with validation feedback (max 2), then escalates the model, then routes to human review |
| `quant-core` (library, run by Prefect) | Deterministic signals and target portfolio | Lake (Parquet/DuckDB), `event_features` (PIT-filtered), risk model | `signal_log` (append-only), `target_portfolios`, `order_intents` | A failed run means no new intents, and the previous targets are kept, not traded |
| `paper-ledger` | Simulated fills of every approved or unapproved intent against a deterministic fill model | `order_intents`, bars/ticks | `paper_fills`, `paper_positions`, `paper_nav` | Independent of the broker |
| `api` | FastAPI REST + WebSocket fan-out, auth, command parser backend | Postgres, Redis | See section 6 | Stateless; restartable |
| `ui` | React SPA served by Caddy | API | Browser | - |
| `notifier` | Telegram alerts and commands with a rate limit (1 msg/s per chat; 20/min for groups [S32]) | `alerts` stream | Telegram Bot API | Queue with deduplication (same alert key suppressed for 5 minutes) |
| `prefect-*` | Batch scheduling and retries | Schedules in section 4 | Flow runs | Missed-run alert after 15 minutes |
| `observability` | Prometheus, Grafana, Loki, Alertmanager, node/postgres exporters | Metrics/logs | Dashboards, alerts to `notifier` | - |
| `backup` | WAL-G continuous archive to S3 ap-south-1; nightly base backup; lake sync | Postgres, lake | S3 (versioned), S3 Object Lock bucket for hash anchors | Alert if the last WAL push is more than 10 minutes old |

### 2.3 Message passing

- **Redis Streams**, consumer groups, `MAXLEN ~ 1,000,000` per stream. Stream names: `md.tick.NSE`, `md.tick.NFO`, `md.bar1m`, `oms.cmd`, `oms.events`, `risk.alerts`, `doc.new`, `llm.done`, `alerts`, `ui.push`.
- Each message is JSON with an envelope: `{"v":1,"type":"...","ts":"ISO8601+05:30","src":"component","id":"ulid","payload":{...}}`.
- **Durability rule:** Redis is transport only. Every business fact (order event, fill, signal, extraction) MUST be committed to Postgres **before** it is published (transactional outbox: write to an `outbox` table in the same transaction, and a relay publishes and marks it sent). If Redis is lost, nothing is lost.
- **Why not Kafka:** peak flow is about 3,000 instruments x a few ticks/s, roughly 10^4 msgs/s at bursts. Redis handles this on one core. Replay comes from Postgres and Parquet, not from a log. Revisit only if more than 3 hosts or more than 50k msgs/s sustained.

### 2.4 Data flows (end to end)

1. **EOD flow:** exchange files are ingested to the lake, then data-quality checks run, then `quant-core` writes `signal_log` and `target_portfolios`, then `order_intents` are created (as diffs against reconciled positions), and the paper ledger simulates them. Next morning a human approves, then `oms-risk` sends orders to OpenAlgo and the broker, fills flow back to `fills`, and the reconciler checks the result.
2. **Text flow:** an exchange announcement lands in `doc-ingest` (raw document, sha256), is parsed or OCR'd, routed by `llm-worker`, extracted, validated and stored in `event_features` with `available_at`. It is consumed by the quant core only through a PIT view `event_features_asof(as_of)`. High-materiality events also raise a UI/Telegram alert and may trigger **deterministic** pre-registered rules (for example "freeze new entries in symbol X pending review").
3. **Explain flow:** the user asks in the UI. RAG over `doc_chunks` (filtered by `available_at <= as_of`) plus structured facts go to Sonnet 5.5, which returns an explanation with citations (doc_id, page). The explanation is stored and has no write path into signals.

---

## 3. LLM text layer

### 3.1 Evidence base (what the literature supports)

- LLM sentiment on **post-cutoff** headlines predicts drift. The effect is strongest for small stocks and negative news, and it decays as adoption rises [S16]. The implication: expect alpha mainly in small/mid caps and in negative events, and expect decay, so monitor feature IC monthly.
- **Look-ahead and distraction:** in-sample, anonymised headlines did *better* than named ones, so the "distraction" effect from prior knowledge of the company is real. It is strongest for large companies. Anonymisation is recommended for both live use and de-biased backtests [S17].
- **Memorisation:** GPT-4o recalls pre-cutoff index levels, macro prints and prominent stock prices. Prompt instructions to "ignore later data" do not work. Masked earnings calls were re-identified 100% of the time for Apple, Meta and Microsoft. The authors call for post-cutoff evaluation as the primary test [S18].
- **Lookahead Propensity (LAP) test:** ask the model, given only the firm, ticker and date, whether the outcome went up, down or is unknown. LAP = P(up) + P(down). A positive forecast x LAP interaction in-sample that vanishes post-cutoff indicates leakage [S19]. We adopt this test (section 3.7).
- **India-specific data:** MiMIC (133 Nifty 50/Midcap/Smallcap firms, 1,042 earnings-call instances, Jan 2019 to Nov 2024, transcripts + slides + numeric features, CC BY-NC-SA 4.0). Multimodal beat numeric-only for next-day open prediction [S21]. It is usable as a research eval set. The non-commercial licence means it is acceptable for internal research but must not ship in any product (Q8).
- **Indic OCR:** on Hindi, Gemini-2.5-Flash scored best, with the fine-tuned Chitrapathak-2 (Nanonets-OCR2-3B base) and **Surya** close behind. Surya had word/char ANLS 20.11/8.38 against Gemini's 16.01/5.88. GPT-4o was much worse (54.62/35.54). For known schemas, the paper recommends structured extraction over generic OCR [S33].
- **PDF parsing:** docling is the best everyday default for text and tables. pdftotext is fastest (about 0.2 s for 52 pages). Marker gives the best tables but is slow and memory heavy. OCR must be enabled explicitly for scanned PDFs [S34].

### 3.2 Document sources and types

| Source | Content | Cadence | Notes |
|---|---|---|---|
| NSE corporate announcements (equities) | Subject + attachment PDF | Poll every 60 s from 07:00 to 23:00, every 10 min otherwise | Endpoint and anti-bot behaviour UNVERIFIED. Use a polite UA, session cookies and backoff. Store the exchange timestamp. |
| BSE corporate announcements | Same | Same | Many SMEs are BSE-only |
| Financial results (Reg 33) PDFs + XBRL | Quarterly P&L, balance sheet (half-yearly), segment data | Results season peaks | XBRL is the numeric ground truth when available; the PDF is the fallback |
| Con-call transcripts and investor presentations | Q&A, guidance | Within days of results | Transcript posting deadline UNVERIFIED |
| Credit rating agency releases | Rating actions | Event | Also filed as Reg 30 disclosures |
| RBI/MOSPI/SEBI press releases | Macro, regulation | Scheduled | English only |

### 3.3 Parsing pipeline (deterministic, before any LLM)

1. Download, then compute `sha256`, then store at `s3://bt-raw/{yyyy}/{mm}/{dd}/{sha256}.pdf`. Deduplicate on sha256.
2. Run `pdftotext -layout` per page. A page is **text** if it has at least 200 non-whitespace chars and the text is at least 85% printable; otherwise it is **scanned**.
3. Detect script per page (Unicode block counts). Classes: `latin`, `devanagari`, `mixed`.
4. Route:
   - Text pages with tables (heuristic: at least 3 lines with at least 3 numeric columns) go to **docling** (table structure to Markdown/JSON).
   - Scanned pages go to **Surya OCR** (Hindi + English) on CPU. If the mean OCR confidence is below 0.80, or the page is a financial table, send it to a **VLM page transcription** call (Sonnet 5.5 with the page image, schema = table JSON).
   - `devanagari`-only pages: if an English version of the same document exists (common in bilingual PSU filings), drop the Hindi pages. Otherwise OCR them and **translate with Haiku 5.5** to English, keeping both texts. Flag `translated=true`.
5. Chunk for RAG: about 800 tokens with 100-token overlap, aligned to headings and pages. Each chunk keeps `doc_id`, `page_from`, `page_to`.
6. Embed: one embedding model, fixed and versioned (provider choice is Q6). Store as `vector(1024)` in pgvector with an HNSW index (`m=16, ef_construction=64`). Enable `hnsw.iterative_scan` (pgvector 0.8+) so filtered queries do not overfilter [S35].

### 3.4 Routing and cost control

| Step | Model | Mode | Trigger |
|---|---|---|---|
| R0 subject-rule classifier | none (regex/dictionary on the exchange subject line) | - | All announcements. Resolves trivial types (trading window, newspaper ad, loss of share certificate) with no LLM call. Target: at least 40% of volume |
| R1 announcement extraction | `claude-haiku-5-5` | Realtime 07:00 to 16:00; Batch API otherwise | R0 unresolved |
| R2 escalation | `claude-sonnet-5-5` | Realtime or batch | R1 schema/business-rule validation failed twice, OR `confidence < 0.7`, OR `materiality_hint = high` with market cap above Rs 2,000 cr, OR doc_type in {`results`, `concall_transcript`, `investor_presentation`, `scheme_of_arrangement`, `open_offer`} |
| R3 human review | UI queue | - | R2 failed validation, or numeric cross-check vs XBRL mismatch above 0.5% |
| Explanations/reports | `claude-sonnet-5-5` | Realtime | User request, daily report |
| Fallback provider | Open-weight Qwen 3.6-27B class via vLLM on a rented GPU [S36] | Batch | Anthropic outage longer than 2 h, or contamination cross-checks (models with different cutoffs) |

Cost controls (MUST):
- **Response cache:** key = `sha256(input_text) | prompt_version | schema_version | model_id`. A hit returns the stored output with zero API cost. Prompt or schema version bumps are explicit and logged.
- **Prompt caching:** the system prompt, taxonomy and JSON schema form a frozen prefix with `cache_control`. Volatile content (document text, as-of date) goes after the breakpoint. Verify `usage.cache_read_input_tokens > 0` in metrics.
- **Batch API** (50% off) for all overnight work and backfills [S20].
- Keep Haiku prompts **under 100K tokens** (the price steps from $0.10 to $0.50 input above that [S20]). Split long documents by section.
- **Budget guard:** daily spend cap in config (default USD 10/day). At 80% send an alert. At 100% realtime routing moves to batch-only and Sonnet escalation goes to a queue.
- All calls are logged in `llm_calls(id, ts, model_id, mode, input_tokens, cache_read_tokens, cache_write_tokens, output_tokens, usd_cost, latency_ms, prompt_version, doc_id, status)`.

API usage notes for the implementer: use structured outputs (`output_config.format` with a JSON schema) or a `strict: true` tool. Forced `tool_choice` returns 400 on Sonnet 5.5. Always check `stop_reason` (handle `refusal` and `max_tokens`) before parsing. Sampling parameters (`temperature` and similar) are not accepted on current models, so determinism comes from caching, not temperature (source: Anthropic SDK reference notes available to this agent, not a fetched page; verify against current docs).

### 3.5 Extraction schemas (JSON Schema, draft 2020-12; `additionalProperties: false` everywhere)

**3.5.1 `AnnouncementExtraction` v1**

```json
{
  "$id": "bt/announcement_extraction/v1",
  "type": "object",
  "additionalProperties": false,
  "required": ["doc_id","symbol","event_code","event_subtype","is_material","materiality_basis","effective_date","amounts","counterparties","summary_en","flags","confidence","evidence"],
  "properties": {
    "doc_id": {"type":"string"},
    "symbol": {"type":"string","description":"NSE symbol or BSE scrip code as provided by the pipeline, never inferred by the model"},
    "event_code": {"type":"string","enum":["RES_FIN","RES_DATE","BM_OUTCOME","DIV","BONUS","SPLIT","BUYBACK","RIGHTS","QIP_PREF","FUNDRAISE_DEBT","MNA_ACQ","MNA_DIVEST","SCHEME_ARR","OPEN_OFFER","ORDER_WIN","CAPEX_EXPANSION","JV_TIEUP","PRODUCT_LAUNCH","CREDIT_RATING","MGMT_CHANGE","AUDITOR_CHANGE","AUDITOR_QUAL","PROMOTER_PLEDGE","PROMOTER_TXN","INSIDER_SAD","REG_ACTION","LITIGATION","FRAUD_DEFAULT","INSOLVENCY","PLANT_DISRUPTION","GUIDANCE","ANALYST_MEET","CONCALL_SCHEDULE","AGM_EGM","RUMOUR_CLARIFICATION","DELISTING","TRADING_WINDOW","ROUTINE_ADMIN","OTHER"]},
    "event_subtype": {"type":"string","maxLength":64},
    "is_material": {"type":"boolean"},
    "materiality_basis": {"type":"string","enum":["LODR_PARA_A_DEEMED","LODR_PARA_B_THRESHOLD","COMPANY_STATED","MODEL_JUDGEMENT","NOT_MATERIAL"]},
    "effective_date": {"type":["string","null"],"format":"date"},
    "record_date": {"type":["string","null"],"format":"date"},
    "amounts": {"type":"array","maxItems":10,"items":{"type":"object","additionalProperties":false,
      "required":["label","value","unit","currency","basis"],
      "properties":{"label":{"type":"string","maxLength":48},"value":{"type":"number"},
        "unit":{"type":"string","enum":["absolute","thousand","lakh","crore","million","billion","per_share","percent"]},
        "currency":{"type":"string","enum":["INR","USD","EUR","OTHER","NA"]},
        "basis":{"type":"string","enum":["stated","computed"]}}}},
    "counterparties": {"type":"array","maxItems":10,"items":{"type":"string","maxLength":120}},
    "ratio_to_mcap_hint": {"type":["number","null"],"description":"Leave null; filled downstream deterministically"},
    "summary_en": {"type":"string","maxLength":400},
    "flags": {"type":"object","additionalProperties":false,
      "required":["is_correction","is_clarification","is_scanned_source","is_translated","mentions_related_party"],
      "properties":{"is_correction":{"type":"boolean"},"is_clarification":{"type":"boolean"},
        "is_scanned_source":{"type":"boolean"},"is_translated":{"type":"boolean"},"mentions_related_party":{"type":"boolean"}}},
    "confidence": {"type":"number","minimum":0,"maximum":1},
    "evidence": {"type":"array","minItems":1,"maxItems":5,"items":{"type":"object","additionalProperties":false,
      "required":["page","quote"],"properties":{"page":{"type":"integer","minimum":1},"quote":{"type":"string","maxLength":300}}}}
  }
}
```

**3.5.2 `ResultsExtraction` v1** (quarterly results; numbers are later cross-checked against XBRL)

```json
{
  "$id": "bt/results_extraction/v1",
  "type": "object", "additionalProperties": false,
  "required": ["doc_id","symbol","period_end","period_type","consolidation","unit","lines","audit_status","exceptional_items_present","evidence"],
  "properties": {
    "doc_id": {"type":"string"}, "symbol": {"type":"string"},
    "period_end": {"type":"string","format":"date"},
    "period_type": {"type":"string","enum":["Q","H","FY"]},
    "consolidation": {"type":"string","enum":["standalone","consolidated"]},
    "unit": {"type":"string","enum":["absolute","thousand","lakh","crore","million"]},
    "lines": {"type":"object","additionalProperties":false,
      "required":["revenue_ops","other_income","total_expenses","ebitda_reported","depreciation","finance_cost","pbt","tax","pat","pat_owners","eps_basic","eps_diluted"],
      "properties": {
        "revenue_ops":{"type":["number","null"]},"other_income":{"type":["number","null"]},"total_expenses":{"type":["number","null"]},
        "ebitda_reported":{"type":["number","null"]},"depreciation":{"type":["number","null"]},"finance_cost":{"type":["number","null"]},
        "pbt":{"type":["number","null"]},"tax":{"type":["number","null"]},"pat":{"type":["number","null"]},"pat_owners":{"type":["number","null"]},
        "eps_basic":{"type":["number","null"]},"eps_diluted":{"type":["number","null"]}}},
    "prior_year_same_period": {"type":["object","null"],"description":"same shape as lines"},
    "segments": {"type":"array","maxItems":20,"items":{"type":"object","additionalProperties":false,
      "required":["name","revenue","result"],"properties":{"name":{"type":"string"},"revenue":{"type":["number","null"]},"result":{"type":["number","null"]}}}},
    "audit_status": {"type":"string","enum":["audited","limited_review","unaudited","unknown"]},
    "auditor_qualification": {"type":["string","null"],"maxLength":400},
    "exceptional_items_present": {"type":"boolean"},
    "evidence": {"type":"array","minItems":1,"items":{"type":"object","additionalProperties":false,"required":["page","quote"],
      "properties":{"page":{"type":"integer"},"quote":{"type":"string","maxLength":200}}}}
  }
}
```

Deterministic post-validation (MUST): `pbt - tax` is within 1% of `pat` (or the difference is explained by a share of associates); `revenue_ops > 0` for non-financials; units are consistent with the prior period; EPS sign matches PAT sign. Compare with XBRL when present, with tolerance 0.5%. A failure triggers R2, then R3.

**3.5.3 `ConcallExtraction` v1** (judgment fields MUST be produced on an **entity-masked** transcript)

```json
{
  "$id": "bt/concall_extraction/v1",
  "type":"object","additionalProperties":false,
  "required":["doc_id","symbol","call_date","masked","guidance","tone","topics","risks","mgmt_evasiveness","evidence"],
  "properties":{
    "doc_id":{"type":"string"},"symbol":{"type":"string"},"call_date":{"type":"string","format":"date"},
    "masked":{"type":"boolean","const":true},
    "guidance":{"type":"array","maxItems":15,"items":{"type":"object","additionalProperties":false,
      "required":["metric","direction","horizon","quantitative","value_low","value_high","unit","vs_prior"],
      "properties":{"metric":{"type":"string","enum":["revenue_growth","volume_growth","ebitda_margin","pat_growth","capex","order_book","order_inflow","net_debt","utilisation","market_share","other"]},
        "direction":{"type":"string","enum":["up","flat","down","unclear"]},
        "horizon":{"type":"string","enum":["next_q","current_fy","next_fy","medium_term","unspecified"]},
        "quantitative":{"type":"boolean"},"value_low":{"type":["number","null"]},"value_high":{"type":["number","null"]},
        "unit":{"type":"string","enum":["percent","inr_crore","multiple","bps","units","na"]},
        "vs_prior":{"type":"string","enum":["raised","maintained","lowered","new","unknown"]}}}},
    "tone":{"type":"object","additionalProperties":false,"required":["prepared_remarks","qa"],
      "properties":{"prepared_remarks":{"type":"integer","minimum":-2,"maximum":2},"qa":{"type":"integer","minimum":-2,"maximum":2}}},
    "topics":{"type":"array","maxItems":10,"items":{"type":"string","maxLength":40}},
    "risks":{"type":"array","maxItems":10,"items":{"type":"string","enum":["demand","pricing","raw_material","regulatory","fx","working_capital","leverage","governance","competition","execution","geopolitical","other"]}},
    "mgmt_evasiveness":{"type":"integer","minimum":0,"maximum":3},
    "evidence":{"type":"array","minItems":1,"maxItems":10,"items":{"type":"object","additionalProperties":false,"required":["speaker_role","quote"],
      "properties":{"speaker_role":{"type":"string","enum":["mgmt","analyst","moderator"]},"quote":{"type":"string","maxLength":300}}}}
  }
}
```

Masking procedure (MUST, before the judgment call): replace the company name, aliases, ticker, subsidiary names, promoter/CXO names, brand/product names and city-of-plant mentions with tokens (`[CO]`, `[SUB1]`, `[EXEC1]`, `[BRAND1]`). Use a deterministic dictionary from the security master plus NER. Keep numbers and industry terms. Persist the mapping so evidence quotes can be un-masked for display.

**3.5.4 Stored feature row** (`event_features`): `feature_id, doc_id, symbol, event_code, payload_jsonb, schema_version, prompt_version, model_id, model_training_cutoff, mode(realtime|batch), exchange_ts, ingested_at, available_at, validated(bool), review_status, created_at`. `available_at = greatest(exchange_ts, ingested_at) + interval '2 minutes'`. The quant core reads only through `event_features_asof(as_of timestamptz)`, which filters `available_at <= as_of AND validated`.

### 3.6 Event taxonomy (Indian corporate announcements)

The basis is SEBI LODR Reg 30. Schedule III Para A events are "deemed material". Para B events are disclosed if material under the policy thresholds: the lowest of 2% of turnover, 2% of net worth, or 5% of the 3-year average absolute PAT. Board-meeting outcomes are due within 30 minutes; other events within 12 h (internal origin) or 24 h (external origin). These thresholds and timelines are from the SEBI board memo (proposed in 2023); final adoption is assumed but UNVERIFIED in the adopted text [S37].

| event_code | Description | LODR basis | Default materiality | Signal-relevant (quant core may consume) | Ops action on arrival |
|---|---|---|---|---|---|
| RES_FIN | Financial results | Reg 33 | High | Yes (numbers via XBRL/PDF) | Run ResultsExtraction; Sonnet route |
| RES_DATE | Board meeting intimation for results | Reg 29 | Low | Yes (event calendar) | Calendar update |
| BM_OUTCOME | Outcome of board meeting (mixed) | Para A | Med | Split into sub-events | Re-classify each item |
| DIV / BONUS / SPLIT | Corporate actions | Para A | Med | Yes (corp action adjust, yield) | Corp-action engine; adjust lake |
| BUYBACK | Buyback | Para A | High | Yes | Alert |
| RIGHTS / QIP_PREF | Equity issuance | Para A | High | Yes (dilution) | Alert |
| FUNDRAISE_DEBT | NCDs, ECB, loans | Para B | Med | Yes | - |
| MNA_ACQ / MNA_DIVEST | Acquisition / sale of a unit or subsidiary | Para A (threshold) | High | Yes | Alert; Sonnet |
| SCHEME_ARR | Merger, demerger, scheme | Para A | High | Yes | Sonnet; human review |
| OPEN_OFFER | SAST open offer | SAST | High | Yes | Alert |
| ORDER_WIN | Contract or order win | Para B | Med-High (vs revenue) | Yes (order/revenue ratio computed deterministically) | Alert if ratio is at least 5% of TTM revenue |
| CAPEX_EXPANSION | Capacity addition | Para B | Med | Yes | - |
| JV_TIEUP | JV, tie-up, new line of business | Para B | Med | Yes | - |
| PRODUCT_LAUNCH | Launch, approval (for example USFDA) | Para B | Med | Yes (sector-specific) | - |
| CREDIT_RATING | New or revised rating | Para A | Med-High | Yes (direction) | Alert on downgrade |
| MGMT_CHANGE | MD/CEO/CFO/KMP change, resignation with reasons | Para A | Med-High | Yes | Alert on CEO/CFO exit |
| AUDITOR_CHANGE | Auditor resignation | Para A | High | Yes (red flag) | Alert; freeze-entries rule |
| AUDITOR_QUAL | Qualified or adverse opinion | Reg 33 | High | Yes (red flag) | Alert |
| PROMOTER_PLEDGE | Pledge creation or release | SAST | Med | Yes | - |
| PROMOTER_TXN / INSIDER_SAD | Promoter or insider trades | PIT Regs | Low-Med | Yes | - |
| REG_ACTION | Search, seizure, penalty, SEBI/ED/tax action | Para A | High | Yes (red flag) | Alert; freeze-entries rule |
| LITIGATION | Material litigation | Para B | Med | Yes | - |
| FRAUD_DEFAULT | Fraud or default by company or KMP; arrest | Para A | High | Yes (red flag) | Alert; freeze-entries rule |
| INSOLVENCY | CIRP admission or filing | Para A | High | Yes | Alert; freeze-entries rule |
| PLANT_DISRUPTION | Fire, strike, shutdown, force majeure | Para B | Med-High | Yes | Alert |
| GUIDANCE | Explicit forward guidance | Company | Med | Yes (direction, vs prior) | - |
| ANALYST_MEET / CONCALL_SCHEDULE | Meet intimation (at least 2 working days ahead) | Para A | Low | Calendar only | Schedule transcript fetch |
| AGM_EGM | Meetings, voting results | Reg 44 | Low | Partial (rejected resolutions) | - |
| RUMOUR_CLARIFICATION | Confirm or deny a media report | Reg 30(11) | Med | Yes | Alert |
| DELISTING | Delisting offer | Delisting Regs | High | Yes | Alert |
| TRADING_WINDOW / ROUTINE_ADMIN | Closure of trading window, newspaper ads, duplicate certificates, compliance certificates | - | None | No | R0 only, no LLM |
| OTHER | Unclassified | - | Model | No until reviewed | Review queue if is_material |

"Freeze-entries rule" is a deterministic, pre-registered rule owned by the quant/risk section: no new long entries in the symbol until a human clears it. Exits are allowed.

### 3.7 LLM evaluation and bias controls

- **Gold set v1 (built before go-live):** 600 announcements (stratified, at least 15 per event_code, 20% scanned, 5% Hindi), 120 results PDFs with XBRL truth, and 60 transcripts double-labelled by two humans (Cohen's kappa reported). Freeze it and hash it. Store in `eval_items`.
- **Acceptance metrics:** event_code macro-F1 at least 0.90 (Haiku+R2 pipeline); `is_material` recall at least 0.95; results numeric exact match (after unit normalisation) at least 0.98 against XBRL; schema validity 100% after retries; evidence-quote verbatim match (fuzzy ratio at least 0.9 against page text) at least 0.97; masked re-identification rate below 20% on mid/small caps (measure by asking the model to name the company).
- **Regression gate:** any change to prompt, schema or model re-runs the gold set in CI (Batch API). The change is blocked if any metric drops by more than 1 point.
- **LAP test (quarterly, per model):** on a 2,000-document sample spanning the model cutoff, compute LAP per [S19] and the interaction regression. Results go to the `model_registry`. Judgment features from models with a significant positive interaction are **barred** from pre-cutoff backtests.
- **Post-cutoff discipline:** the backtest engine MUST refuse to use any feature where `doc.exchange_ts < model_training_cutoff` and `feature_kind = 'judgment'`. Factual features are allowed only if `validated = true`.
- **Drift:** weekly distribution of event_code, confidence, and escalation rate. Alert if the escalation rate exceeds 2x its 4-week median.

### 3.8 RAG (explanations only)

- Retrieval: hybrid search. pgvector cosine top-50 + Postgres `tsvector` top-50, fused by reciprocal rank fusion, top-12 chunks returned. **Mandatory SQL filter** `available_at <= :as_of`, plus optional `symbol = ANY(:symbols)` and `event_code = ANY(...)`. Set `SET hnsw.iterative_scan = relaxed_order` for filtered queries [S35] (exact value names per the pgvector README; verify).
- Answer contract: every claim cites `[doc_id:page]`. The UI renders citations as links to the stored PDF page. If retrieval returns nothing for the as-of window, the answer must say so.
- Time-travel mode: `as_of` defaults to now, and the user may set a past timestamp to see "what was knowable then".

### 3.9 Security of the LLM layer

- Document text is untrusted. The system prompt states that document content is data. Extraction outputs are schema-bound, with no tools and no network.
- LLM processes have **no** database write credentials beyond `llm_extractions` and `event_features` (a separate Postgres role) and no access to OpenAlgo.
- Research artifacts (pickles, models) pulled to the ops host are signed (minisign/cosign). The loader refuses unsigned files. This aligns with Qlib's own move to restrict untrusted artifact loading [S10].

---

## 4. Live operations

### 4.1 Daily IST runbook (trading day)

Market sessions (NSE): equity pre-open 09:00-09:08; normal market 09:15-15:30; closing session 15:40-16:00; block-deal windows 08:45-09:00 and 14:05-14:20; F&O normal market 09:15-15:40 (as published [S38]; verify, since equity derivatives normally close at 15:30); trade modification ends 16:15 [S38].

| Time | Job (owner) | Detail | Gate / alert |
|---|---|---|---|
| 05:30 | `ops_preflight` (Prefect) | Holiday check (exchange calendar plus OpenAlgo `get_holidays`/`get_timings` [S14]); disk above 25% free; last WAL push under 10 min; NTP offset under 50 ms; container health | Any failure: Telegram P2 |
| 06:00 | `instrument_master` | Download the broker instrument dump and NSE F&O lot sizes/freeze quantities; diff against yesterday | Lot-size change on a held contract: P2 |
| 07:00 | `doc-ingest` fast mode on | Poll every 60 s | - |
| 07:30 | `overnight_text_close` | Collect Batch API results; R3 queue summary | More than 20 unreviewed material items: P2 |
| 08:00 | **Human: broker login (2FA)** | Through the UI link to the OpenAlgo broker login; the token is stored encrypted in OpenAlgo only. Daily 2FA is required and continuous refresh tokens are not supported [S3]; the Kite token expires each morning [S6] | Not logged in by 08:40: P1 alert every 5 min |
| 08:10 | `risk_lists` | F&O ban list, ASM/GSM lists, circuit bands, surveillance flags (sources per data section) | Missing: P2 and block new entries in affected names |
| 08:20 | `pre_open_reconcile` | Broker holdings, positions and funds vs `positions_internal` (after T+1 settlement) | Mismatch: L1 kill until resolved |
| 08:30 | `stage_orders` | Load last night's `target_portfolios` and apply deterministic overrides from overnight `event_features` (freeze-entries rules), ban list, price bands. Create `order_intents`, run the risk engine, set state `PENDING_APPROVAL` | Any risk breach: intent `BLOCKED` with reason |
| 08:45-09:10 | **Human: approval window** | Review the blotter (target vs current, expected cost, the LLM explanation of each name's change, event flags). Approve all, approve a subset, or reject. Step-up auth required | No approval by 09:30: intents expire (default) |
| 09:00-09:15 | No order submission | Pre-open and its buffer. Watch indicative prices only | - |
| 09:20 | `execution_start` (`oms-risk`) | Submit approved orders as LIMIT DAY with marketable-limit pricing inside a price-protection band (default +/-0.5% from LTP, capped at circuit). Slice orders above `max_child_value` across 09:20-15:00 (exact algorithm owned by the execution section) | OPS limiter 5/s |
| 09:15-15:30 | Live loop | md-gateway staleness check every 5 s; risk monitor every 5 s (MTM, loss limits, exposure); reconciler every 60 s (orders, trades, positions); doc-ingest realtime extraction with p95 under 120 s | See kill-switch triggers (4.5) |
| 15:00 | `cutoff_unfilled` | Cancel unfilled child orders; record shortfall; re-stage for next day only with re-approval | - |
| 15:30 | Market close | Snapshot prices; stop intraday risk | - |
| 16:20 | `eod_reconcile` | Broker tradebook vs `fills` (qty, avg price, charges estimate); contract-note figures arrive later | Any qty mismatch: P1 |
| 16:30 | `pnl_eod` | Live P&L (gross, estimated costs: STT, exchange txn, SEBI fee, stamp duty, GST, brokerage), paper P&L, live-vs-paper slippage | - |
| 18:00-19:30 | `eod_ingest` | Bhavcopy (CM, F&O), delivery, indices, FII/DII, corp actions, data-quality checks (data section owns details) | DQ fail: signal run blocked, P1 |
| 19:45 | `signal_run` | `quant-core.generate_targets(as_of=today 15:30 + PIT features)`. Write `signal_log` (hash chain), `target_portfolios`; paper-ledger simulates for T+1 open | Failure: keep yesterday's targets, no intents tomorrow, P1 |
| 20:30 | `daily_report` | Sonnet 5.5 writes the narrative from structured inputs only (P&L, attributions, top events, risk). Delivered to the UI and as a Telegram summary | - |
| 21:00 | `llm_batch_submit` | Transcripts, results PDFs, backlog via Batch API | Budget guard |
| 22:00 | `historical_backfill` | Rate-limited per R-LIM-2 | - |
| 23:00 | `session_purge` | Mark broker sessions invalid in OpenAlgo/DB (API sessions must end before the next trading day [S7]) | - |
| 23:30 | `backup_nightly` | Base backup, lake sync, `signal_log` head hash to S3 Object Lock + Telegram | Failure: P1 |
| Sat 10:00 | `weekly` | Restore test (alternating weeks), gold-set regression, LAP spot check, dependency CVE scan, Prometheus retention | - |

Expiry days, special sessions (Muhurat), and exchange-announced timing changes come from the calendar table and override the schedule.

### 4.2 Signal log immutability

```
signal_log(
  seq bigserial primary key,
  run_id uuid not null,
  as_of timestamptz not null,
  strategy_id text not null, strategy_version text not null, code_git_sha text not null,
  data_snapshot_id text not null,          -- lake snapshot hash
  symbol text not null, signal_name text not null, value double precision, target_weight double precision,
  feature_refs jsonb not null,             -- feature_ids incl. LLM features used
  payload jsonb not null,
  created_at timestamptz not null default now(),
  prev_hash bytea not null, row_hash bytea not null unique
)
```
- `row_hash = sha256(prev_hash || canonical_json(all columns except seq/hashes))`, where canonical JSON means RFC 8785 JCS. Rows are written by a single writer function `append_signals(run_id, rows jsonb)` (SECURITY DEFINER) that takes `pg_advisory_xact_lock` to serialise.
- `REVOKE UPDATE, DELETE, TRUNCATE` from all roles. A `BEFORE UPDATE OR DELETE` trigger raises an exception, as defence in depth.
- Daily anchor: `{date, last_seq, last_row_hash}` goes to an S3 bucket with Object Lock in compliance mode (retention 6 years) and to Telegram.
- `verify_chain(from_seq, to_seq)` runs nightly. A failure is P1 and freezes trading.
- The same pattern (separate chain) applies to `order_events` and `approvals`.

### 4.3 Paper ledger

- Runs for **every** strategy, always, including when live is enabled, to measure implementation shortfall.
- Fill model (deterministic, versioned): fill at the next-bar VWAP proxy, or at the limit price if touched, with participation cap at 10% of bar volume, partial fills carried forward, and costs from the cost-model table (owned by the backtest/costs section). The same code is used in the backtester.
- Tables: `paper_orders`, `paper_fills`, `paper_positions`, `paper_nav_daily`.
- OpenAlgo Analyzer mode [S13] is used separately for **integration testing** of the order path (place, modify, cancel, basket, square-off). It is not the P&L record, because its fills ignore queue priority, slippage and partial fills [S13].

### 4.4 Order staging, approval, OMS state machine

States: `PROPOSED -> RISK_CHECKED | BLOCKED -> PENDING_APPROVAL -> APPROVED | REJECTED | EXPIRED -> SUBMITTING -> ACKED -> PARTIAL -> FILLED | CANCELLED | BROKER_REJECTED | UNKNOWN`.

- `SUBMITTING -> UNKNOWN` on timeout (more than 3 s with no ack). An `UNKNOWN` order is **never resubmitted**. The reconciler queries the orderbook by our tag and resolves it. If it is still unresolved after 60 s, raise L1 and P1 [S13][S9].
- Each order carries `client_tag = base32(sha256(intent_id))[:16]` in the broker tag field. The tag length limit per broker is UNVERIFIED; check it per broker adapter.
- Approval record: `approvals(id, batch_id, user_id, intent_ids[], decision, reason, auth_method, ip, ts, prev_hash, row_hash)`.
- **Pre-trade risk checks** (all MUST, evaluated in `oms-risk`, reasons machine-readable):
  1. Kill-switch level is 0.
  2. Market open for the segment; not inside 09:00-09:15.
  3. Order type is LIMIT (market orders are blocked by design; brokers reject them or convert them to MPP [S2][S29][S39]).
  4. Limit price is within +/-`price_band_pct` of LTP and inside the circuit band. LTP age must be under 5 s.
  5. Quantity is a lot-size multiple (F&O) and at or below the freeze quantity.
  6. Order notional is at or below `max_order_value` (default 2% NAV). Post-trade position is at or below `max_position_pct` (default 8% NAV equity, as per the risk section).
  7. Symbol is not in the F&O ban list for new positions, and not ASM/GSM stage at or above the configured stage.
  8. Daily realised+MTM loss is above `-daily_loss_limit` (default -1.5% NAV).
  9. OPS limiter tokens are available (5/s, 150/min, 3,000/day, against Zerodha's 5,000/day cap [S5]).
  10. Duplicate check: no other live order with the same symbol and side within 30 s unless it is part of the same intent.
  11. Modify count for the order is under 20 (Zerodha caps modifications at 25 [S5]).

### 4.5 Kill switch

| Level | Effect | Triggers (auto) | Manual |
|---|---|---|---|
| L1 HALT_NEW | Reject new orders; working orders untouched | Data stale more than 30 s in market hours; reconciliation mismatch; `UNKNOWN` order unresolved; OpenAlgo/broker API error rate above 20% over 1 min; egress IP mismatch; OpenAlgo down | UI `KILL 1`, Telegram `/halt <PIN>` |
| L2 CANCEL_ALL | L1 + cancel all open orders (our tags only, then confirm none open) | Daily loss limit hit; order-rate anomaly (more than 50 orders in 60 s); signal-log chain verification failure | UI `KILL 2`, Telegram `/cancelall <PIN>` |
| L3 FLATTEN | L2 + stage exit orders for all positions; **requires a human approval click** | Never automatic | UI `KILL 3` + step-up auth |

Reset requires the UI, the admin role, a typed reason, and a log entry in `kill_events` (hash-chained). The broker-side account kill switch is the last resort and is a manual procedure documented in the runbook. Whether it is reachable via API is UNVERIFIED.

### 4.6 Reconciliation

- Every 60 s in market hours, and at 08:20 and 16:20: compare (a) `orders` vs OpenAlgo orderbook (by tag), (b) `fills` vs tradebook, (c) `positions_internal` vs positionbook/holdings, (d) funds/margin vs expected.
- Tolerance: quantity zero, price 0.01, funds Rs 1 + charges estimate.
- Results go to `recon_runs(id, ts, kind, status, diffs jsonb)`. Any diff means L1 and P1, with the diff shown in panel `RECON`.
- Manual trades placed outside the system (for example in the Kite app) appear as `EXTERNAL` diffs. The operator must tag them (`adopt` or `investigate`).

### 4.7 Alerts (Telegram)

- Priorities: **P1** (trading at risk: kill events, recon mismatch, login missing, DQ fail, backup fail), **P2** (degraded: source down, budget 80%, review backlog), **P3** (info: daily report, fills summary).
- Bot commands (allow-listed chat IDs, PIN for destructive commands): `/status`, `/pnl`, `/pos`, `/halt`, `/cancelall`, `/ack <alert_id>`, `/report`. The bot cannot approve orders. Approvals are UI-only.
- Rate: at most 1 msg/s per chat, with batching of P3 [S32]. P1 is repeated every 5 minutes until `/ack`.

### 4.8 Disaster recovery and backups

| Item | Target |
|---|---|
| RPO | 5 min for Postgres (WAL-G archive to S3, plus streaming replica on standby) |
| RTO | 30 min to resume order capability on the standby host |
| Standby | Lightsail 4 GB in Mumbai with **static IP B registered as the broker secondary IP** (Kite allows primary + secondary, changes at most once per week [S6]; Angel One similar [S40]) |
| Failover runbook | (1) L2 on primary if reachable; (2) promote replica; (3) `docker compose up` on standby with the `--profile live` set; (4) human broker login; (5) reconcile; (6) clear L1 |
| Backups | Nightly base backup + continuous WAL; lake (Parquet) to S3 with versioning; raw documents on S3 (immutable keys); config repo in git; OpenAlgo SQLite DBs nightly copy |
| Restore test | Fortnightly automated restore to a scratch container plus `verify_chain` plus row-count checks |
| Retention | Orders/fills/approvals/signal log: 6 years (audit trail at least 5 years [S7]); raw docs: indefinite; Prometheus: 30 days; Loki: 90 days |

---

## 5. Indian regulatory constraints on automation

### 5.1 What the framework says (as researched)

- SEBI circular SEBI/HO/MIRSD/MIRSD-PoD/P/CIR/2025/0000013 (4 Feb 2025), "Safer participation of retail investors in algorithmic trading". Its timeline was extended by the 30 Sep 2025 circular, with **full applicability to all brokers from 1 Apr 2026** [S1].
- **Threshold:** individuals may automate up to **10 orders per second per exchange** (Zerodha reads it as per segment per exchange) without registering the algo. Above that the algo must be registered and gets a unique algo ID [S4][S7][S40]. Brokers must reject unregistered orders above the threshold [S40].
- **Tagging:** all client API orders are treated as algo orders and tagged. Client Direct API orders use a generic tag (first 12 digits "444444444444") [S2].
- **Static IP:** API orders are accepted only from a registered App ID mapped to a whitelisted static IP [S3]. Kite: primary (mandatory) + secondary (optional), IPv4/IPv6, change at most once per calendar week, sharing only with immediate family, and the static IP is needed only for order placement [S6].
- **NSE circular dated 20 Nov 2026 (Inspection Dept):** only **individual investors who develop their own algorithms** may use a whitelisted static IP with broker APIs. They must sign an **undertaking** accepting responsibility for losses from their algo logic and waiving recourse to exchange grievance mechanisms for those losses. Brokers face penalties (Rs 5,000 per client, capped at Rs 1 lakh for a first instance, escalating) for giving static-IP access without it. Third-party strategies must go through empanelled providers hosted on broker servers [S41]. The circular number was not on the page; UNVERIFIED in primary text.
- **White box vs black box:** white box means the logic is disclosed and replicable; black box means the logic is not known to the user. Black-box providers need a SEBI RA licence, periodic reports, and re-registration on change [S8]. Algo providers must be empanelled with exchanges [S2][S7].
- **Auth and sessions:** OAuth/2FA, no open APIs [S4][S7]; daily 2FA, no continuous refresh-token sessions [S3]; all API sessions must end before the next trading day [S7].
- **Order types:** market orders are not permitted for algo orders. IOC and market orders are barred for algos in commodities [S2]. Brokers apply Market Price Protection (MPP): Upstox `market_protection` defaults to auto, accepts 1-25%, and rejects 0 [S39][S29]. Zerodha converts BSE market orders to limits with 3% protection [S42].
- **Audit trail:** at least 5 years; exchanges can switch off rogue algos [S7].
- **Mock sessions:** tech-savvy individual clients are not required to join monthly mock trading [S2].
- **Hosting location:** one secondary source says retail algo systems must be hosted in India [S43]. Zerodha comments say non-Indian IPs are allowed [S4]. UNVERIFIED either way; Mumbai hosting makes it moot.

### 5.2 Interpretation for BharatTerminal (one trader, own account, self-built)

- We are a **self-developed algo used by the account holder**. We do not need empanelment or algo registration **as long as the order rate stays below 10 OPS** and we do not offer the strategy to anyone else. Sharing with family is restricted. Any distribution, signal-selling or "copy trading" would turn us into an algo provider (empanelment), and into an RA if the logic is black box. **Not planned. Prohibited by this spec.**
- Human-approved orders sent through the API are **still algo orders** for tagging purposes [S2]. Approval does not change the regulatory status, but it does reduce operational risk.
- Static IP: the ops host egress IP must exactly equal the whitelisted IP, or orders are rejected [S6]. A NAT gateway or VPN egress change breaks trading, so this is monitored (metric `egress_ip_matches_whitelist`).
- Automating the daily TOTP (storing the TOTP seed to script logins) is common in retail tooling, but whether it is consistent with the 2FA intent is **UNVERIFIED**. This spec requires a **human interactive login** each trading day.

### 5.3 Compliance checklist (go-live gate; each item has an owner and evidence)

| # | Item | Evidence |
|---|---|---|
| C1 | Broker API account in the trader's own name; API app registered | Broker console screenshot |
| C2 | Static IP A (primary) and B (secondary) whitelisted; egress verified | `curl ifconfig` from container, plus broker console |
| C3 | Undertaking for self-developed algo signed with the broker (per the NSE Nov 2026 circular) | Signed copy stored in `/compliance` (encrypted) |
| C4 | Internal OPS limiter at 5/s, 150/min; load test proves no burst above 10/s | Test report AT-07 |
| C5 | No market orders anywhere in code; CI grep plus unit test | AT-08 |
| C6 | Daily interactive 2FA login; no TOTP secret stored | Secrets inventory |
| C7 | Sessions purged nightly | `session_purge` logs |
| C8 | Order audit trail (orders, events, approvals) retained 6 years, hash-chained | `verify_chain` reports |
| C9 | No third-party access to signals or the order path; UI not public; MCP disabled | Network scan, config |
| C10 | Strategies never sold or shared; README states this | Policy doc |
| C11 | F&O ban list, ASM/GSM, price bands enforced pre-trade | AT-09 |
| C12 | Tax and contract-note reconciliation process documented (owned by the accounting section) | Runbook |
| C13 | Re-review the framework quarterly (new exchange circulars) | Calendar entry |

---

## 6. Terminal API (FastAPI)

Conventions: base `/api/v1`. JSON. Times ISO 8601 with `+05:30`. Pagination by `?cursor=&limit=`. Errors are RFC 9457 problem+json. Auth by session cookie (HttpOnly, SameSite=Strict) after passkey/TOTP login. Roles: `viewer`, `researcher`, `trader`, `admin`.

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/auth/login`, `/auth/stepup`, `/auth/logout` | any | Passkey (WebAuthn) primary, TOTP fallback; step-up valid 5 min |
| GET | `/health`, `/health/deps` | viewer | Liveness; dependency status (db, redis, openalgo, broker session, md freshness) |
| GET | `/securities?q=` | viewer | Security master search (symbol, ISIN, name) |
| GET | `/securities/{sym}` | viewer | Description, lot size, sector, index membership |
| GET | `/bars/{sym}?tf=1m|5m|1d&from&to` | viewer | OHLCV (from lake or Postgres) |
| GET | `/quotes?syms=` | viewer | Last cached quotes (no broker call) |
| GET | `/chain/{underlying}?expiry=` | viewer | Option chain snapshot + greeks (from the quant library) |
| GET | `/events?sym=&code=&since=&material=` | viewer | `event_features` (PIT aware with `as_of`) |
| GET | `/docs/{doc_id}`, `/docs/{doc_id}/page/{n}` | viewer | Document metadata, page image/text |
| POST | `/explain` | researcher | `{question, symbols[], as_of}` returns an answer + citations (Sonnet 5.5) |
| GET | `/signals?run_id=&strategy=&as_of=` | viewer | Signal log rows |
| GET | `/signals/verify?from&to` | admin | Hash-chain verification |
| GET | `/targets/latest`, `/targets/{run_id}` | viewer | Target portfolios |
| GET | `/intents?state=` | viewer | Staged intents with risk results |
| POST | `/approvals` | trader + step-up | `{batch_id, approve:[intent_id], reject:[intent_id], reason}` |
| GET | `/orders?state=&date=`, `/orders/{id}` | viewer | Orders + events |
| POST | `/orders/{id}/cancel` | trader + step-up | Cancel a working order |
| GET | `/positions?book=live|paper` | viewer | Positions |
| GET | `/pnl?book=&from&to&granularity=` | viewer | P&L series and attribution |
| GET | `/risk/summary` | viewer | Exposure, limits utilisation, VaR (from risk section) |
| GET | `/recon/latest`, `/recon/runs` | viewer | Reconciliation |
| POST | `/kill` | trader (L1/L2), admin (L3/reset) + step-up | `{level, reason}` |
| GET | `/alerts?status=`, POST `/alerts/{id}/ack` | viewer / trader | Alerts |
| GET | `/llm/usage?from&to` | admin | Cost and tokens per model/route |
| GET | `/llm/review`, POST `/llm/review/{id}` | researcher | Human review queue for extractions |
| GET | `/jobs`, POST `/jobs/{name}/run` | admin | Prefect flow status / manual trigger (allow-listed flows only) |
| POST | `/cmd` | viewer | Parse a command-line string and return `{panel, params}` (server-side parser for consistency) |

**WebSocket** `/ws` (single connection, JSON frames, subscribe/unsubscribe by topic; server heartbeat every 15 s; client must pong within 30 s):

| Topic | Payload | Rate |
|---|---|---|
| `quote:{sym}` | ltp, bid, ask, vol, ts | Coalesced to at most 4/s per symbol |
| `bar1m:{sym}` | OHLCV | On close |
| `orders` | Order state transitions | Event |
| `positions:{book}` | Position deltas | Event, at most 2/s |
| `pnl:{book}` | NAV, day P&L | 1/s in market hours |
| `risk` | Limit utilisation, kill level | Event + 1/5 s |
| `events` | New validated event_features (material first) | Event |
| `alerts` | P1-P3 | Event |
| `jobs` | Flow state changes | Event |
| `recon` | Recon result | Every run |

**Latency targets (p95, measured from a client in India over the VPN):** REST cached reads under 150 ms; `/cmd` round trip under 100 ms; tick (broker) to UI under 500 ms; approval click to broker submit under 300 ms; broker ack under 1 s; announcement exchange timestamp to validated feature under 120 s in market hours (Haiku realtime) and under 6 h for batch; `/explain` first token under 3 s and full answer under 20 s.

---

## 7. Terminal UI

### 7.1 Stack

React 19 + TypeScript + Vite; Zustand state; TanStack Query for REST; a single WebSocket client with topic multiplexing; **TradingView Lightweight Charts v5** (multi-pane, plugins, markers) [S22]. It is Apache-2.0 and the NOTICE attribution + tradingview.com link must be visible, for example via the `attributionLogo` option [S23]. **AG Grid Community** for blotters (virtualised rows, column state persisted per user). Golden-layout style docking (FlexLayout) with saved workspaces. Dark theme, monospaced numerics, IN locale formatting (lakh/crore toggle).

### 7.2 Command line UX

- A global command bar is always focused by `Ctrl+K` or the backtick key. Grammar: `[SECURITY] [ASSET_CLASS] FUNCTION [ARGS] <Enter>`, Bloomberg-like, for example `RELIANCE EQ GP 1Y`, `NIFTY IDX OMON 26DEC`, `TOP`, `EVTS MATERIAL 1D`.
- Security resolution: symbol, ISIN, or fuzzy name. Ambiguous input shows a picker. `EQ` is the default asset class.
- Autocomplete shows function mnemonics with one-line help. `HELP <FN>` shows usage. Command history uses arrow up/down. `F1`-`F12` map to user-defined workspaces.
- A panel opened from a command is "linked" to a colour group, so selecting a symbol in one linked panel updates the others.

### 7.3 Function list (panels)

| Mnemonic | Panel | Content |
|---|---|---|
| `DES` | Description | Security master, lot/freeze qty, sector, index weights, corporate-action history |
| `GP` / `GIP` | Price chart (daily / intraday) | Lightweight Charts with volume pane, event markers (event_code icons), signal markers, position overlay |
| `OMON` | Option monitor | Chain, IV, greeks, OI change, ban flag |
| `EVTS` | Events feed | Validated `event_features`, filters, materiality badges, click opens `DOC` |
| `DOC` | Document viewer | PDF page + extracted JSON side by side + evidence highlights |
| `TOP` | Market top | Gainers/losers, breadth, sector heatmap, FII/DII |
| `SIG` | Signals | Latest signal run, per-strategy values, contribution, chain-verified badge |
| `TGT` | Targets vs current | Target weights, deltas, expected turnover and costs |
| `APPR` | Approval blotter | Pending intents, risk results, LLM explanation per name, approve/reject (step-up) |
| `BLOT` / `ORD` | Order blotter | Live orders, state, fills, slippage vs arrival |
| `POS` | Positions | Live and paper books side by side |
| `PNL` | P&L | Daily/MTD/YTD, attribution, live vs paper shortfall |
| `RISK` | Risk | Exposures, limits, kill level, loss-limit gauge |
| `RECON` | Reconciliation | Latest diffs, adopt/investigate actions |
| `KILL` | Kill switch | Level control with reason (step-up) |
| `ASK` | Explain/RAG | Question box with as-of selector and cited answers |
| `REVQ` | LLM review queue | R3 items with accept/edit/reject |
| `LLMU` | LLM usage | Cost per day/model/route, cache hit rate, escalation rate |
| `JOBS` | Jobs | Prefect runs, last success, durations |
| `HLTH` | Health | Data freshness, broker session, egress IP check, backups |
| `ALRT` | Alerts | Open/acked alerts |
| `CAL` | Calendar | Results dates, board meetings, expiries, holidays, macro releases |
| `HELP` | Help | Function catalogue |

---

## 8. Infrastructure, observability, security

### 8.1 Deployment

- Ops host: Ubuntu 24.04 LTS, Docker Engine + Compose v2. Compose profiles: `core` (postgres, redis, api, ui/caddy, observability), `live` (openalgo, md-gateway, oms-risk, notifier), `batch` (prefect-server, prefect-worker, doc-ingest, llm-worker). systemd unit `bharatterminal.service` runs `docker compose --profile core --profile live --profile batch up`.
- Images are pinned by digest; Renovate PRs are weekly and deploys happen only on weekends or after 20:00.
- Network: only WireGuard (UDP) and SSH (keys only, from the VPN) are exposed. The UI and API are served on the VPN interface. OpenAlgo binds to 127.0.0.1 in a dedicated Docker network shared only with `oms-risk` and `md-gateway`.
- **Why not k8s:** one node, about 15 containers, and one operator. k8s adds etcd, ingress and CNI failure modes with no scaling need. Revisit if there are more than 3 hosts.
- **Prefect vs Airflow vs Dagster:** Prefect gives plain Python flows, quick local iteration and a small footprint [S27]. Airflow brings a scheduler + workers + metadata DB with heavier local development [S27]. Dagster's asset model and lineage suit the research lake [S27]. If the data section adopts Dagster for the lake, use it for batch jobs too, and keep the live services out of either orchestrator.

### 8.2 Monitoring (Prometheus metrics; alert rules)

| Metric | Alert rule |
|---|---|
| `md_last_tick_age_seconds{symbol}` (max over held symbols) | More than 30 s in market hours: L1 + P1 |
| `md_ws_connected` | 0 for more than 10 s: P1 |
| `broker_session_valid` | 0 after 08:40 on a trading day: P1 |
| `egress_ip_matches_whitelist` | 0: P1 + L1 |
| `oms_orders_total{state}`, `oms_ops_current` | OPS above 5 is impossible by limiter; above 4 for 10 s: P2 |
| `oms_unknown_orders` | Above 0 for 60 s: P1 + L1 |
| `recon_diffs` | Above 0: P1 + L1 |
| `pnl_day_pct_nav{book}` | Below -1.0%: P2; below -1.5%: L2 |
| `live_vs_paper_shortfall_bps` (daily) | Above 2x the 20-day median: P2 |
| `data_freshness_hours{dataset}` (bhavcopy, FII/DII, corp actions) | Missing by 20:00: P1 |
| `dq_checks_failed` | Above 0: P1, signal run blocked |
| `signal_run_success`, `signal_chain_verified` | 0: P1 |
| `feature_ic_rolling_60d{feature}` | Sign flip or below 50% of the backtest IC for 3 months: P3 review (drift) |
| `llm_usd_daily`, `llm_cache_hit_ratio`, `llm_escalation_rate`, `llm_validation_fail_rate` | Budget 80%: P2; cache hit below 50%: P3; escalation above 2x median: P2 |
| `doc_ingest_lag_seconds` | p95 above 300 s in market hours: P2 |
| `pg_wal_last_push_age_seconds` | Above 600: P1 |
| `node_filesystem_avail_ratio` | Below 0.25: P2; below 0.10: P1 |
| `prefect_flow_late_minutes` | Above 15: P2 |

Grafana dashboards: Trading (P&L, orders, risk), Data (freshness, DQ), Text/LLM (ingest lag, cost, quality), Infra (CPU, RAM, disk, Postgres).

### 8.3 Secrets

- **sops + age**-encrypted `secrets.enc.yaml` in the repo. It is decrypted at deploy into `/run/secrets/*` (tmpfs) and mounted as Docker secrets files, never env vars in images.
- Secrets: broker API key/secret (inside OpenAlgo's encrypted store; OpenAlgo app key), Anthropic API key (with an Anthropic Console workspace spend limit), Telegram bot token, S3 credentials (IAM user limited to the backup buckets; Object Lock bucket write-only), Postgres role passwords (separate roles: `app`, `oms`, `llm`, `readonly`, `backup`).
- Rotation: Anthropic/Telegram/S3 every 90 days; Postgres every 180 days; broker per broker policy. **No TOTP seeds stored** (C6).
- Host hardening: unattended security updates, fail2ban, auditd, SSH keys only, a monthly Lynis scan.

### 8.4 Monthly cost estimate (December 2026 prices; USD-INR assumed at 88, UNVERIFIED)

| Item | Spec | USD/month | INR/month | Source |
|---|---|---|---|---|
| Ops host | Lightsail Mumbai 16 GB, 4 vCPU, 320 GB SSD, static IP included (transfer allowance halved in Mumbai) | 84 | 7,392 | [S24] |
| Standby host | Lightsail Mumbai 4 GB, 2 vCPU, 80 GB | 24 | 2,112 | [S24] |
| Research host | Owner workstation (0), or E2E C3.16GB (8 vCPU/16 GB, Rs 6,733 + 18% GST; Delhi/Chennai regions) | 0-90 | 0-7,945 | [S44] |
| S3 storage + requests (ap-south-1), about 300 GB incl. raw docs and WAL | estimate | 10 | 880 | UNVERIFIED |
| Kite Connect | Data + WebSocket | 5.7 | 500 | [S6] |
| Secondary broker API (data failover) | Varies | 0-6 | 0-500 | UNVERIFIED |
| Anthropic API | Haiku 5.5 bulk (realtime + batch), Sonnet 5.5 transcripts/results/explain; worked estimate below | 40-120 | 3,520-10,560 | [S20] |
| Optional GPU for open-weight fallback/backfills | On-demand only, a few hours/month | 0-30 | 0-2,640 | UNVERIFIED |
| Domain, Tailscale/WireGuard, Telegram, Grafana OSS | Free tiers / self-hosted | 0-2 | 0-176 | - |
| **Total** | | **about 165-370** | **about 14,500-32,600** | |

LLM worked estimate (assumptions UNVERIFIED: 2,000 announcements/day across NSE+BSE, 40% resolved by R0, average 3,000 input + 400 output tokens, 1,500-token cached prefix):
- Haiku realtime for 1,200 docs/day: 3.6M input tokens x $0.10 = $0.36 + 0.48M output x $0.50 = $0.24, about $0.60/day, about $13/month (22 trading days). Batch halves this.
- Sonnet escalations at 10%: 120 docs x 6K in / 800 out, about $1.40 + $0.96 = $2.4/day, about $53/month (lower if batched).
- Transcripts + results: about 1,500 of each per quarter, about 15K in / 2K out via Sonnet batch, about $45 + $30 per quarter per type, about $50/month averaged.
- Explanations + daily report: about $0.30/day, about $7/month.

### 8.5 Capacity check (ops host 16 GB)

Postgres 4 GB shared_buffers (8 GB effective), Redis 512 MB, OpenAlgo 512 MB, API 512 MB, md-gateway 512 MB, oms-risk 256 MB, Prefect 1 GB, doc-ingest + Surya OCR (CPU) 2 GB peak, Prometheus/Loki/Grafana 1.5 GB. The total of about 11 GB leaves headroom. Docling and Surya at volume can saturate 4 vCPUs during results season, so OCR backlog work is scheduled after 20:00 or moved to the research host.

---

## 9. Acceptance tests (must pass before each phase gate)

| ID | Test | Pass criteria |
|---|---|---|
| AT-01 | Cold start with broker session missing | `oms-risk` starts at L1, UI shows the login prompt, no order is possible |
| AT-02 | Crash `oms-risk` mid-submission (kill -9 after send, before ack) | On restart the order is `UNKNOWN`, then resolved via orderbook within 60 s; no duplicate order at the broker (Analyzer mode) |
| AT-03 | Redis flush during market hours | No loss of orders/fills (Postgres outbox replays); md-gateway resubscribes within 10 s |
| AT-04 | Signal log tamper (manual UPDATE as superuser in a test DB) | `verify_chain` fails, P1 raised, trading frozen |
| AT-05 | Approval required | An intent without an approval record can never reach `SUBMITTING` (property test, 10k random sequences) |
| AT-06 | Step-up auth | Approval with a step-up older than 5 min gets 401 |
| AT-07 | OPS limiter | Burst of 100 intents; broker-side (Analyzer) receives at most 5/s and at most 150/min; zero 429s |
| AT-08 | No market orders | Static check: no `MARKET`/`SL-M` order type constant reachable in the submit path; runtime test rejects |
| AT-09 | Risk rules | Each rule in 4.4 has a failing and a passing fixture; F&O ban symbol blocked for new positions |
| AT-10 | Kill switch | L2 cancels all tagged open orders within 5 s (Analyzer); L3 stages exits and requires approval |
| AT-11 | Reconciliation | An injected external trade gives an `EXTERNAL` diff, L1 and P1 within 60 s |
| AT-12 | Data staleness | Freeze the WS feed for 31 s gives L1; resume and manual reset clears it |
| AT-13 | Egress IP change | Changing the egress IP sets `egress_ip_matches_whitelist=0`, giving L1 within 60 s |
| AT-14 | PIT features | Backtest query `event_features_asof(t)` never returns rows with `available_at > t` (property test over 1M random t) |
| AT-15 | Lookahead guard | Backtest requesting a judgment feature before the model cutoff raises an error |
| AT-16 | LLM gold set | Meets all section 3.7 metrics |
| AT-17 | Prompt-cache effectiveness | `cache_read_input_tokens > 0` on at least 90% of R1 calls after warm-up |
| AT-18 | Budget guard | Simulated spend of 100% of cap gives realtime moved to batch, P2 |
| AT-19 | Scanned/Hindi doc | Fixture set of 30 scanned and 10 Hindi PDFs: at least 90% pass validation or route to R3 (none silently wrong on numeric fields vs labels) |
| AT-20 | RAG time filter | `/explain` with past `as_of` cites no doc with `available_at > as_of` (100 queries) |
| AT-21 | DR drill | Standby promoted and order capability restored in 30 min or less; RPO 5 min or less verified |
| AT-22 | Backup restore | Fortnightly restore succeeds and the hash chain verifies |
| AT-23 | Latency | Section 6 p95 targets met in a 1-hour market-hours soak (synthetic load: 2,500 subscribed instruments, 20 UI panels) |
| AT-24 | Telegram | P1 delivered within 10 s and repeats until ack; `/halt` with a wrong PIN is refused and logged |
| AT-25 | Session purge | After 23:00 no valid broker session exists in OpenAlgo DB/logs |

---

## 10. Phasing (platform view)

1. **Phase 0 (weeks 1-4):** ops host, Postgres, lake sync, EOD ingest, signal log, paper ledger, UI read-only panels, Telegram, monitoring.
2. **Phase 1 (weeks 5-8):** doc-ingest + LLM extraction with the gold set, `EVTS`/`DOC`/`ASK`, OpenAlgo in Analyzer mode, OMS + risk + approvals end-to-end in sandbox. AT-01 to AT-20 green.
3. **Phase 2 (weeks 9-12):** live with human approval, small capital (for example 10% of planned), CNC equity only. Live-vs-paper shortfall tracked for at least 40 trading days.
4. **Phase 3:** F&O (NRML), larger capital, DR drill passed.
5. **Phase 4 (optional):** auto-execution for exits/risk reductions only; evaluate NautilusTrader as the execution engine for intraday.

---

## 11. Open questions

| # | Question | Owner / how to resolve |
|---|---|---|
| Q1 | Exact NSE circular number and full text for the 20 Nov 2026 static-IP/undertaking guideline; does it change anything for a self-developed, human-approved system? | Compliance; read the NSE circular PDF and ask the broker |
| Q2 | Is scripted TOTP login (stored seed) permitted under the daily-2FA requirement at Zerodha? | Ask broker support in writing; until then, manual login |
| Q3 | Orchestrator alignment with the data-layer section (Prefect vs Dagster) | Architecture review |
| Q4 | Official Kite WebSocket limits (3 x 3,000 is from the forum) and the max length of the order `tag` field | Read the Kite docs; test in sandbox |
| Q5 | NautilusTrader vs custom OMS for Phase 4 intraday execution; Indian broker adapter availability | Spike, 2 weeks |
| Q6 | Embedding model choice (hosted vs local, e.g. multilingual for Hindi) and dimension | Eval on 200 queries |
| Q7 | Reliable, ToS-compliant access to NSE/BSE announcement feeds (endpoints, rate limits, anti-bot); consider a paid vendor | Data section |
| Q8 | MiMIC licence (CC BY-NC-SA) is fine for internal research; confirm no redistribution | Legal check |
| Q9 | Does the "hosted in India" requirement exist in primary text? | Compliance |
| Q10 | Model training cutoffs for Haiku 5.5 / Sonnet 5.5 (needed for D10 guards); obtain from model cards | Read the Anthropic model pages |
| Q11 | Whether the F&O normal-market end is 15:30 or 15:40 (the NSE page fetch showed 15:40) | Re-verify on NSE |
| Q12 | Transcript posting timeline under LODR (affects the CAL-driven fetch schedule) | Compliance |

---

## Sources (pages actually opened)

- [S1] SEBI, Extension of timeline for implementation of circular dated 4 Feb 2025 (PDF, 30 Sep 2025): https://www.sebi.gov.in/sebi_data/attachdocs/sep-2025/1759232056254.pdf
- [S2] NSE, FAQ Retail Algo (3 Nov 2025): https://nsearchives.nseindia.com/web/sites/default/files/inline-files/FAQ_Retail_Algo_03112025_NSE.pdf
- [S3] Fyers support, New SEBI rules for retail algo trading from 1 Apr 2026: https://support.fyers.in/portal/en/kb/articles/what-are-the-new-sebi-rules-for-retail-algo-trading-from-april-01-2026
- [S4] Zerodha Z-Connect, Overview of NSE's circular on the new retail algo framework: https://zerodha.com/z-connect/general/a-comprehensive-overview-of-nses-circular-on-the-new-retail-algo-trading-framework
- [S5] Kite Connect v3 docs, Exceptions and rate limits: https://kite.trade/docs/connect/v3/exceptions/
- [S6] Zerodha support, Kite Connect API FAQs: https://support.zerodha.com/category/trading-and-markets/general-kite/kite-api/articles/kite-connect-api-faqs
- [S7] Kotak Neo, NSE's new retail algo trading rules: https://www.kotakneo.com/investing-guide/articles/retail-algo-trading-rules-nse-circular/
- [S8] Zerodha Z-Connect, Explaining the latest SEBI algo trading regulations: https://zerodha.com/z-connect/featured/explaining-the-latest-sebi-algo-trading-regulations
- [S9] NautilusTrader docs, Architecture: https://nautilustrader.io/docs/latest/concepts/architecture/
- [S10] Microsoft Qlib README: https://github.com/microsoft/qlib/blob/main/README.md
- [S11] QuantConnect docs, Algorithm engine: https://www.quantconnect.com/docs/v2/writing-algorithms/key-concepts/algorithm-engine
- [S12] OpenAlgo docs (llms-full): https://docs.openalgo.in/llms-full.txt
- [S13] OpenAlgo docs, API Analyzer: https://docs.openalgo.in/new-features/api-analyzer
- [S14] OpenAlgo docs, MCP: https://docs.openalgo.in/mcp
- [S15] OpenBB ODP architecture overview: https://docs.openbb.co/odp/python/developer/architecture_overview
- [S16] Lopez-Lira and Tang, Can ChatGPT forecast stock price movements? (arXiv 2304.07619v6): https://arxiv.org/abs/2304.07619v6
- [S17] Glasserman and Lin, Assessing look-ahead bias in stock return predictions generated by GPT sentiment analysis (arXiv 2309.17322): https://arxiv.org/abs/2309.17322
- [S18] The Memorization Problem: Can we trust LLMs' economic forecasts? (arXiv 2504.14765v2): https://arxiv.org/html/2504.14765v2
- [S19] Detecting Lookahead Bias in LLM Forecasts (arXiv 2512.23847): https://arxiv.org/pdf/2512.23847
- [S20] Anthropic, Pricing: https://platform.claude.com/docs/about-claude/pricing
- [S21] MiMIC: Multi-Modal Indian Earnings Calls dataset (arXiv 2504.09257v1): https://arxiv.org/html/2504.09257v1
- [S22] TradingView blog, Lightweight Charts version 5: https://www.tradingview.com/blog/en/tradingview-lightweight-charts-version-5-50837
- [S23] npm, lightweight-charts (licence and attribution): https://www.npmjs.com/package/lightweight-charts
- [S24] AWS Lightsail pricing: https://aws.amazon.com/lightsail/pricing
- [S25] Kite forum, Historical data availability through the Kite Connect API: https://kite.trade/forum/discussion/comment/53245/
- [S26] Kite forum, WebSocket limits comment: https://kite.trade/forum/discussion/comment/51590/ (also opened: https://kite.trade/forum/discussion/3620/how-many-instruments-can-we-subscribe-maximum-using-kite-connect-3-0)
- [S27] pdpspectra, Airflow vs Dagster vs Prefect 2026: https://pdpspectra.com/blog/airflow-vs-dagster-vs-prefect-2026
- [S28] Upstox developer docs, Rate limiting: https://upstox.com/developer/api-documentation/rate-limiting
- [S29] Upstox community, Regulatory changes for API and algo trading now live: https://community.upstox.com/t/important-update-regulatory-changes-for-api-and-algo-trading-are-now-live/14874
- [S30] Dhan support, API rate limits: https://dhan.co/support/platforms/dhanhq-api/what-are-the-api-rate-limits-for-dhan/
- [S31] Dhan support, Live market feed instrument limits: https://dhan.co/support/platforms/dhanhq-api/how-many-instruments-can-i-track-using-dhan-s-live-market-feed/
- [S32] Telegram Bots FAQ: https://core.telegram.org/bots/faq
- [S33] Designing Production-Scale OCR for India (arXiv 2602.16430): https://arxiv.org/html/2602.16430
- [S34] CUHK SCRP blog, Which PDF tool should you use? (31 Jul 2026): https://scrp.econ.cuhk.edu.hk/blog/analysis/2026/07/31/pdf-processing.html
- [S35] PostgreSQL news, pgvector 0.8.0 released: https://www.postgresql.org/about/news/pgvector-0.8.0-released-2952/
- [S36] Digital Applied, Open-weight models H1 2026 retrospective: https://www.digitalapplied.com/blog/open-weight-models-h1-2026-retrospective-deepseek-qwen-llama
- [S37] SEBI board memo on LODR material events (Apr 2023): https://www.sebi.gov.in/sebi_data/meetingfiles/apr-2023/1681703089597_1.pdf
- [S38] NSE, Market timings: https://www.nseindia.in/static/market-data/market-timings
- [S39] Upstox developer docs, Market Price Protection: https://upstox.com/developer/api-documentation/announcements/market-protection
- [S40] Angel One, What's changing in SmartAPI access from 1 Apr 2026: https://www.angelone.in/news/market-updates/what-s-changing-in-angel-one-s-smartapi-access-from-april-1-2026
- [S41] Angel One, NSE limits static IP access in retail algo trading, sets penalties for brokers (Nov 2026): https://www.angelone.in/news/market-updates/nse-limits-static-ip-access-in-retail-algo-trading-sets-penalties-for-brokers
- [S42] Zerodha support, Market price protection: https://support.zerodha.com/category/trading-and-markets/charts-and-orders/order/articles/market-price-protection
- [S43] dev.to, SEBI's new algo trading rules for retail traders (secondary, low confidence): https://dev.to/reyazk08/sebis-new-algo-trading-rules-for-retail-traders-what-changed-in-april-2026-4k04
- [S44] E2E Networks pricing: https://www.e2enetworks.com/pricing.md
- Also opened, no usable content: SEBI circular landing page 4 Feb 2025 (https://www.sebi.gov.in/legal/circulars/feb-2025/safer-participation-of-retail-investors-in-algorithmic-trading_91614.html - PDF not readable through the fetch tool).
