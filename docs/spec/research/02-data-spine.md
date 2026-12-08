# 02 - Data Spine and Point-in-Time (PIT) Data Engineering

Status: research draft for the BharatTerminal master spec. Research date: 2026-12-08.
Owner agent: data-spine. Scope: ingestion, identifiers, bitemporal storage, corporate-action adjustment, survivorship, index membership, fundamentals PIT, data quality, sizing.

Conventions in this section:
- "UNVERIFIED" = stated from domain knowledge or a secondary source, not confirmed on a primary page during this research. The implementer must confirm before relying on it.
- All timestamps are stored in UTC. Display and calendar logic use Asia/Kolkata (IST, UTC+05:30, no DST).
- "Valid time" = when a fact was true in the world. "Published time" = when the market could first know it (exchange dissemination). "System time" = when BharatTerminal recorded it. (Terminology follows Fowler's actual/record split; see Sources.)

---

## 1. Decisions (read this first)

D1. Three-layer architecture: (a) immutable RAW landing zone of original exchange files, byte-for-byte, content-addressed; (b) CANONICAL normalized Parquet lake + a Postgres reference database for bitemporal master data; (c) DERIVED products (adjusted prices, total-return series, factor inputs) that are always recomputable from (a)+(b) and are versioned by `release_id`.

D2. Never store adjusted prices as truth. Store raw exchange prices plus a bitemporal corporate-action table. Adjusted series are a pure function `adjust(raw, corporate_actions, as_of_valid_date, as_of_knowledge_ts)`, materialized per data release for speed.

D3. Permanent internal `security_id` (int64, never reused). ISIN, NSE symbol, NSE series, BSE scrip code, and names are time-ranged attributes of a `security_id`, never keys. ISINs change on face-value splits in India (verified: Kotak Mahindra Bank new ISIN INE237A01036 on split Rs 5 to Re 1, effective 2026-01-14), and symbols get renamed; both must map to the same `security_id`.

D4. Tri-temporal stamps on every PIT fact: `valid_period` (actual), `published_at` (exchange knowledge time; this is what backtests filter on), `sys_period` (our record time; this is what reproducibility filters on). Backtests use `published_at <= decision_ts`; audit replays use `sys_period @> replay_ts` plus a pinned `release_id`.

D5. Storage engines:
- Postgres 16+ (with `btree_gist`) for reference/bitemporal data: security master, identifiers, corporate actions, index membership, filings metadata, calendars. Small, relational, needs exclusion constraints and transactions.
- Parquet (zstd, Hive-partitioned) + DuckDB as the research query engine for EOD equities, F&O EOD, fundamentals facts, and all derived panels. Single-node scale (tens of GB) does not justify a cluster.
- ClickHouse (single node, phase 2) for 1-minute bars and full option-chain minute data (billions of rows), using `ReplacingMergeTree(ingested_at)` with `FINAL` or argMax reads.
- Rejected as primary: TimescaleDB (slower analytical scans in published benchmarks; row-oriented ingestion is not our bottleneck), ArcticDB (good versioning, but adds a second versioning system next to our manifests; license terms for production use UNVERIFIED), kdb+ (cost/skills).

D6. Reproducibility via data releases: every canonical/derived write produces Parquet files whose paths + sha256 are recorded in a `release_manifest`. A backtest records `release_id` + code git SHA; re-running must give identical output hashes.

D7. Universe is built from what traded on each date (bhavcopy rows), never from today's listed-securities file. Survivorship-free by construction.

D8. Data acquisition policy: start with free NSE/BSE archive files for bootstrap and reconciliation, but budget for the NSE licensed EOD feed for production (verified NSE price list, March 2026: EOD data INR 1,00,000 per annum per segment for CM and for F&O; EOD Corporate Data INR 5,00,000 per annum). NSE terms of use restrict systematic collection (per dailybulls summary of NSE terms; UNVERIFIED on the terms page itself). The scrapers must be polite, cached, and replaceable by licensed feeds without schema change.

D9. Ingestion runs from an Indian IP (e.g. a Mumbai cloud region or an on-prem box in India). During this research NSE pages returned "not accessible in the visitor's region" to a non-Indian fetcher, and `www.nseindia.com` returned HTTP 302 to `www.nseindia.in`. Host names must be configuration, not code.

D10. Fundamentals PIT keyed on the exchange dissemination timestamp of each XBRL filing; restatements are new rows, never updates. Where the true dissemination time is unknown (old history), impute a conservative knowledge time (period end + regulatory deadline) and flag `kt_quality='imputed'`.

---

## 2. How institutions do PIT and survivorship-free data (what we copy)

| Vendor / system | Mechanism | What we copy |
|---|---|---|
| CRSP | Permanent identifiers (PERMNO/PERMCO); raw prices; per-event factors `facpr`/`facshr` and cumulative `cfacpr`/`cfacshr`; adjusted price = abs(prc)/cfacpr; returns `ret` already include distributions; delisting returns stored separately. Event rules: splits/stock dividends = additional shares per old share; cash dividends facpr = 0; spin-offs/rights facpr = distribution value / ex-date price; mergers/total liquidations = -1; if no price on ex-date, use first price within 10 periods. | Permanent IDs; event table with explicit price and share factors; separate delisting return field; factor on spin-offs = value/price. |
| Compustat Snapshot / PIT | Keeps each historical version of each fundamental item with the date it changed (S&P query library "returns all changes to an item over time"). Details of internal layout not verified (vendor pages not readable). | Append-only fact versions per (company, item, period). |
| Bloomberg Company Financials, Estimates and Pricing PIT (launched 2024-04-09) | Earnings date+time stamps per fiscal period; flags company revisions and Bloomberg corrections separately; forward adjustment factors for price, shares, volume; active + inactive universe (58,000 companies). | Separate "company restated" vs "vendor corrected" flags; inactive companies in universe; factor-based adjustment. |
| Qlib PIT database | Per-feature binary files `XXX_q.data`/`XXX_a.data` with 20-byte rows (date=publication date, period like 200704, value float64, `_next` byte offset of next revision), plus an index file. Query = latest revision with date <= query time. Quarterly/annual only. | The (publication_date, period, value) triple and "latest revision on or before T" semantics. We use Parquet rather than custom binary. |
| Norgate | Active and delisted databases kept separate and must be unioned; daily 0/1 index-membership time series per symbol; renamed/restructured symbols carry suffixes (e.g. `AABA-201910`). | Daily membership materialization; delisted securities are first-class. |
| ArcticDB | Immutable versions per symbol; `as_of` by version number, UTC timestamp, or snapshot name; snapshots pin a set of symbol-versions. | Snapshot = named set of (dataset, version); we implement with release manifests. |
| Fowler bitemporal | Actual vs record time; record history append-only; avoid bitemporality where possible, but where needed plan for it explicitly. | Use bitemporal only on reference/fundamental data; market prints are effectively uni-temporal (append-only + corrections tracked by release). |

India-specific survivorship evidence: an arXiv study (2603.19380) reconstructing Nifty Smallcap 250 from bhavcopies (2016-2025) reports survivors-only equal-weight return 26.17% vs 21.23% for the complete universe (+4.94 pp/yr), and states NSE does not publish historical constituent lists. Treat magnitudes as the paper's own claims (the paper has internal inconsistencies), but the direction confirms D7.

---

## 3. India source inventory (verified where marked)

Base hosts: `https://nsearchives.nseindia.com` (static archives), `https://archives.nseindia.com` (older static host, still used by libraries), `https://www.nseindia.com/api/...` (JSON, Akamai-protected; observed redirecting to `www.nseindia.in` in Dec 2026; NseIndiaApi library now uses `https://www.nseindia.in/api`).

### 3.1 NSE cash market (CM)

| Dataset | URL pattern | Coverage | Notes |
|---|---|---|---|
| Legacy CM bhavcopy | `/content/historical/EQUITIES/{YYYY}/{MON}/cm{DD}{MON}{YYYY}bhav.csv.zip` (MON upper-case, e.g. `JUL`) | Until 2024-07-05 (last session before switch). Start of archive: NSE CM began Nov 1994; archive depth UNVERIFIED (users report 2010+ works; a user reports pre-2016 fails from scripts but works in browser). | Columns: `SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN` (verified via nselib column list; exact order UNVERIFIED). ISIN column absent in the oldest files (UNVERIFIED). |
| UDiFF CM bhavcopy | `/content/cm/BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip` | From 2024-07-08. Old bhavcopy discontinued from 2024-07-08 per NSE circular 62424 dated 2024-06-12 (as quoted in jugaad-data issue #79; circular itself not opened). NseIndiaApi hard-codes `UDIFF_SWITCH_DATE = date(2024, 7, 8)`. | 34 columns (verified from finance-quote source): `TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4`. Same layout used for FO. Naming follows UDiFF convention `<Format>_<Entity>_<Segment>_<Market>_<TM/CM>_<Member>_<YYYYMMDD>_<P/F>_<hhmm>` (BSE UDiFF guidance doc). |
| Full bhavcopy with delivery | `/products/content/sec_bhavdata_full_{DDMMYYYY}.csv` | jugaad-data uses it for "all historical dates" before the switch; true start date UNVERIFIED. Still published after 2024 (community posts Aug 2026). | Columns: `SYMBOL,SERIES,DATE1,PREV_CLOSE,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,LAST_PRICE,CLOSE_PRICE,AVG_PRICE,TTL_TRD_QNTY,TURNOVER_LACS,NO_OF_TRADES,DELIV_QTY,DELIV_PER` (jugaad lists `DATE`; header has leading spaces in real files - UNVERIFIED; strip all header/field whitespace). `TURNOVER_LACS` is in INR lakhs (1 lakh = 100,000). Non-delivery series show `-` in delivery fields. |
| PR bundle | `/archives/equities/bhavcopy/pr/PR{DDMMYY}.zip` | Users report errors before 2010-01-01 (UNVERIFIED). | Contains daily files per NSE EOD spec v1.8: `BC{DDMMYY}.CSV` corporate actions (series, symbol, security, record date, BC start/end, ND start/end, purpose), `PD`/`PR` price files, `BH` band hitters, `AN` announcements, `BM` board meetings, `ETF`, `HL`, `TT`, `MA`, `GL`. Formats changed over years. Publication ~17:45 IST. |
| Security master | `/content/cm/NSE_CM_security_{DDMMYYYY}.csv.gz`; `/content/equities/sec_list_{DDMMYYYY}.csv`; current-only `/content/equities/EQUITY_L.csv` | Daily | Snapshot daily from day 1 of operation; EQUITY_L is current-only and survivorship-biased - never use for history. |
| Index closes | `/content/indices/ind_close_all_{DDMMYYYY}.csv` | Daily | Index OHLC; long history via niftyindices.com `Backpage.aspx/getHistoricaldatatabletoString` and `getTotalReturnIndexString` (POST, Cloudflare-protected, needs `cloudscraper`-class client). Index data typically from 1999 (nse-data docs). |
| Surveillance flags | `REG_IND{DDMMYY}.csv` (under `/archives/equities/mkt/` per community catalog) | Daily | Verified field list: ScripCode, Symbol, NSE Exclusive, Status, Series, GSM stage (0-4, 6; 100 = none), Long-term ASM (1-4), Unsolicited SMS, IRP (IBC stage), Short-term ASM (1-2), Default, ICA, Pledge, Add-on price band, Total Pledge, Social Media, ESM (1-2), Loss making, Encumbered >50%, BZ/SZ, Listing fee default, Moving out of F&O. Start date UNVERIFIED. |
| Bulk/block deals | Current day: `/content/equities/bulk.csv`, `block.csv`; history: `api/historicalOR/bulk-block-short-deals` (max 365 days per call in NseIndiaApi) | Daily | Columns: Date, Symbol, Security Name, Client Name, Buy/Sell, Quantity, Trade Price/Wght Avg Price, Remarks. |
| Market activity | `/archives/equities/mkt/MA{DDMMYY}.csv` | Daily | Low priority. |

### 3.2 NSE F&O

| Dataset | URL pattern | Coverage | Notes |
|---|---|---|---|
| Legacy FO bhavcopy | `/content/historical/DERIVATIVES/{YYYY}/{MON}/fo{DD}{MON}{YYYY}bhav.csv.zip` | Index futures launched 2000-06-12; index options 2001-06-04; stock options 2001-07-02; stock futures 2001-11-09 (verified, NSE F&O data details). Archive start UNVERIFIED. | Columns (UNVERIFIED, from memory, confirm on a sample): `INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP`. INSTRUMENT in {FUTIDX,FUTSTK,OPTIDX,OPTSTK,FUTIVX}; OPTION_TYP XX for futures. `VAL_INLAKH` in lakhs; `CONTRACTS` = number of contracts (not quantity). |
| UDiFF FO bhavcopy | `/content/fo/BhavCopy_NSE_FO_0_0_0_{YYYYMMDD}_F_0000.csv.zip` | From 2024-07-08 (jugaad-data: permanent archive from that date) | Same 34-column layout as CM. `FinInstrmTp` codes (IDF/STF/IDO/STO) UNVERIFIED. `TtlTradgVol` is quantity vs legacy contracts - UNVERIFIED; `NewBrdLotQty` gives the lot size per row (useful for lot-size history). `FinInstrmId` is an exchange token that can be reused after expiry - never use as a key. |
| Lot sizes | `/content/fo/fo_mktlots.csv` | Current only | Snapshot daily; for history derive from UDiFF `NewBrdLotQty` (2024+) and NSE circulars (pre-2024). |
| Participant-wise OI | `https://archives.nseindia.com/content/nsccl/fao_participant_oi_{DDMMYYYY}.csv` (verified in nsepython source); volume twin `fao_participant_vol_` (UNVERIFIED name) | Daily | Client/DII/FII/Pro long-short by instrument. |
| F&O ban list | `fo_secban_{DDMMYYYY}.csv` (name verified in NSE REG_IND doc; path UNVERIFIED, commonly `/archives/fo/sec_ban/`) | Daily | Not in REG_IND. |
| Corporate-action adjusted contracts | Monthly `mpl_`, `fopl_`, `ffpl_{MONTHYYYY}.csv` files when F&O CAs occur (NSE EOD spec) | Event | Strike/lot adjustments create a new contract version ("corporate action level" field exists in NSE licensed F&O bhavcopy). |

Calendar edge cases for F&O (all UNVERIFIED, confirm via circulars and the contract master): weekly expiries limited to one benchmark index per exchange from late 2024; NSE expiry day moved from Thursday to Tuesday in Sept 2025; expiries shift when the expiry day is a holiday. Rule: never compute expiries from weekday rules in history; read `XpryDt`/`EXPIRY_DT` from the files and maintain an `fo_contract` master.

### 3.3 NSE JSON endpoints (Akamai-protected; base `https://www.nseindia.com/api` or `.in`)

Verified in NseIndiaApi / nsepython source: `corporates-corporateActions?index=equities&symbol=&from_date=DD-MM-YYYY&to_date=DD-MM-YYYY`, `corporate-announcements`, `corporate-board-meetings`, `corporates-financial-results?index=&period=`, `integrated-filing-results`, `results-comparision` (sic), `corporate-share-holdings-master?index=equities&symbol=`, `historicalOR/bulk-block-short-deals`, `holiday-master?type=trading|clearing`, `fiidiiTradeReact` (current only), `circulars?fromDate=&toDate=`, `annual-reports?index=&symbol=`, `daily-reports?key=CM|FO` (lists current+previous day files incl. `CM-UDIFF-BHAVCOPY-CSV`, `CM-BULK-DEAL`, `CM-VOLATILITY`, etc.).

Corporate actions JSON sample (verified): `{"symbol":"GENSOL","series":"EQ","ind":"-","faceVal":"10","subject":"Bonus 2:1","exDate":"17-Oct-2023","recDate":"17-Oct-2023","bcStartDate":"-","bcEndDate":"-","ndStartDate":"-","comp":"Gensol Engineering Limited","isin":"INE06H201014","ndEndDate":"-","caBroadcastDate":null}`. Note: `subject` is free text - ratios must be parsed; `caBroadcastDate` is often null, so `published_at` must come from the matching announcement or from first-seen time.

NSE also reportedly runs official no-auth MCP servers (`https://mcp.nseindia.in/bhavcopy/cm/mcp`, `https://mcp.nseindia.in/cmmkt/mcp`) exposing history and corporate actions (documented in nsepython source comments; NSE page geo-blocked for us - UNVERIFIED). Possible low-friction secondary source for reconciliation; not a system of record.

### 3.4 Anti-scraping behaviour and how libraries cope

| Library | Approach (verified from source/docs) |
|---|---|
| nsepython | `curl_cffi` session with `impersonate="chrome124"` (TLS fingerprint), warms cookies by GET `https://www.nseindia.com` then `/option-chain`, retries once with re-warm on 401/403/404/429/503, raises instead of returning `{}`; comments name "Akamai Bot Manager". |
| NseIndiaApi (`nse` package) | 3 req/s default throttle shared by API and downloads; 5 retries with exponential backoff capped at 8 s; honours Retry-After; retries 429/502/503/504; cookies persisted to `cookies.txt`; date-range chunking (equity history >100 days chunked; F&O 90-day chunks). |
| NseKit (v0.0.56, 2026-12-05) | `max_rps` 3.0, `retries` 2, `retry_delay` 2.0, cookie cache. Covers CA, shareholding, insider trading, bulk/block, FII/DII, participant OI/vol, ban list, surveillance indicator, quarterly results. |
| jugaad-data (v0.37.0, 2026-10-22) | Static archives via `nsearchives`; reports API with Referer `https://www.nseindia.com/all-reports` and cookie warm-up on 403; local cache to avoid blocks; switches legacy/UDiFF by date. |
| nse-data docs | Recommend <= 1 request/second; NSE may 403 and temporarily block IPs after bursts; niftyindices needs Cloudflare challenge solving. |
| OpenAlgo | Does not scrape NSE; pulls broker APIs into a local DuckDB ("Historify", 1m and D stored, upsert on symbol/exchange/interval/timestamp; no corporate-action adjustment). |

Our policy: single egress IP in India; `curl_cffi` (or equivalent) browser impersonation; cookie warm-up; global token bucket 1 req/s for `/api`, 3 req/s for static archives; exponential backoff with jitter; circuit-breaker after 5 consecutive 403s (pause 30 min, alert); every response cached in RAW with sha256 so nothing is fetched twice.

### 3.5 BSE

BSE publishes UDiFF files with the same convention (e.g. `BhavCopy_BSE_CD_0_0_0_20230601_F_0000.csv` from the BSE guidance doc). BSE CM bhavcopy URL paths, legacy `EQ_ISINCODE_DDMMYY` format and switch date are UNVERIFIED. BSE corporate actions available via `api.bseindia.com` (used by `india-corp-actions`). BSE matters for (a) BSE-only listings, (b) Sensex derivatives, (c) cross-checking NSE corporate actions.

### 3.6 Filings, ownership, flows

- XBRL (verified, NSE XBRL information page): separate taxonomies/utilities for Reg 33 Financial Results Ind AS, Other than Banks, Banking, NBFC, General/Life Insurance, REIT/InvIT; Reg 31 Shareholding Pattern (SHP taxonomy file dated 2025-10-31); Reg 27(2) Corporate Governance; new "Integrated Filing - Financial" taxonomies (updated 2026-11-25). A taxonomy archive zip exists. Taxonomy effective dates are not stated on the page.
- When XBRL became mandatory for results on NSE/BSE and whether pre-Ind AS (pre-FY2016-17) filings are in XBRL: UNVERIFIED. Plan for a PDF-only period with lower-quality extraction.
- Parsing: use Arelle (open-source XBRL processor) to load instance + taxonomy, extract facts with contexts (period, dimensions such as consolidated/standalone), units and decimals. NseKit has `html_tables(url)` for NSE iXBRL pages (fragile).
- Results timing: SEBI LODR Reg 33 deadlines (45 days after quarter end; 60 days for annual audited) - from domain knowledge, not re-fetched; used only for the imputed knowledge-time fallback.
- Shareholding pattern quarterly (`corporate-share-holdings-master`); promoter pledge and encumbrance flags in REG_IND; SAST and PIT insider disclosures via NseKit `cm_live_hist_insider_trading`; disclosure deadlines (PIT Reg 7(2): 2 trading days) - UNVERIFIED.
- FII/DII cash: `api/fiidiiTradeReact` (current day only - must be captured daily from day 1; history needs NSDL FPI data, URL UNVERIFIED).
- AMFI/AMC monthly portfolios: AMFI portfolio-disclosure page opened but content is JS-rendered; SEBI cadence (monthly within 10 days, fortnightly for debt) UNVERIFIED. Expect per-AMC Excel files with heterogeneous layouts; map holdings by ISIN.

### 3.7 Macro

- MoSPI API (verified CPI manual): base `https://api.mospi.gov.in`; `/api/users/usersignup`, `/api/login` (token valid 15 min), `/api/getCPIIndex` (group/subgroup, Jan 2013+), `/api/getItemIndex` (item level, Jan 2014+); without token only 10 records returned; `Format=CSV|JSON`. eSankhyiki portal exists for other series.
- Base revisions (verified): new CPI base 2024=100 released Feb 2026 with a linking factor using calendar 2025 overlap; new GDP series base 2022-23 (Feb 2026). These are textbook PIT traps: store each vintage, never overwrite old-base values; macro facts are bitemporal with `published_at` = release timestamp from the MoSPI advance release calendar.
- RBI DBIE (`data.rbi.org.in`): could not open RBI pages during research; API availability UNVERIFIED. RBI launched an "RBIDATA" app in Feb 2025 (Business Standard headline). Plan for scheduled Excel/CSV downloads with vintage capture.

### 3.8 Paid vendors (for PIT gaps, especially fundamentals and pre-2010 history)

| Vendor | Coverage (verified where stated) | Price |
|---|---|---|
| NSE Data & Analytics | EOD CM / F&O; historical trade data; snapshots | Verified (Mar 2026, per annum excl. tax): EOD CM 1,00,000; EOD F&O 1,00,000; Historical trade data CM 1,10,000, F&O 1,10,000; 1-min snapshot CM/F&O 16,00,000 each; 15-min delayed 1-min snapshot 1,20,000; EOD corporate data 5,00,000; realtime corporate data 10,60,000. |
| CMIE Prowess dx | ~35,000 companies, listed + unlisted, time series since 1990; P&L, BS, cash flow, quarterly, prices, CAs, total returns, standalone + consolidated | UNVERIFIED (institutional licence; quote needed). PIT-ness of restatements UNVERIFIED - ask CMIE whether they keep as-first-reported values. |
| ACE Equity, Capitaline | All listed companies; Capitaline ~650 ratio fields, shareholding, notes | UNVERIFIED |
| Global Datafeeds (GDFL) | IEOD 1-min: NSE F&O since 2010-09-01 (back-adjusted futures format), NSE currency since 2014-04-07; daily zipped CSV per segment | UNVERIFIED (pricing table did not render) |
| TrueData | Tick, intraday and EOD, CA-adjusted | UNVERIFIED |
| Broker APIs | Fyers Prime INR 499/month (5+ yrs intraday); Dhan Data INR 499/month (5 yrs 1-60 min, expired options by moneyness); Kite Connect INR 500/month; Upstox minute candles from Jan 2022; Angel SmartAPI intraday from 2016, unadjusted | Verified via INDfolio comparison (secondary source). |
| Trendlyne | Not researched (search budget exhausted) | UNVERIFIED |

Recommendation: buy NSE EOD (CM + F&O, ~INR 2 lakh/yr) and NSE historical trade data for the minute-bar build (aggregate trades to 1-min ourselves, avoids vendor adjustment ambiguity); trial CMIE Prowess for fundamentals history pre-XBRL; use broker APIs only for live/recent bars.

---

## 4. Identifier and security master design

- `issuer_id`: one per company. Linking heuristic: Indian ISIN = `IN` + issuer-type char + 4-char issuer code + 2-char security type + 2-char serial + check digit (verified, NSDL structure via india-isin-data). For INE equity, chars 4-7 (issuer code) are stable across splits; serial changes (Kotak `INE237A01036` = issuer `237A`, type `01`, serial `03`). Use issuer code as a candidate link, confirm with CA records.
- `security_id`: one per economic line of equity. Continuity events (same `security_id`): face-value split/consolidation with ISIN change, symbol rename, series change (EQ <-> BE/BZ under surveillance), name change, migration SME -> main board (UNVERIFIED whether ISIN changes). New `security_id`: demerged entity (e.g. JFS), merger survivor already exists (target ends), IPO, relisting after scheme with new ISIN where economic line differs (manual review).
- Primary attachment rule for daily bhavcopy rows: match on ISIN where present (valid on trade date), else (symbol, series) valid on trade date, else quarantine. Never match on symbol alone across time.
- F&O contract key: (`underlying_security_id`, `instrument_type`, `expiry_date`, `strike`, `option_type`, `ca_level`). `ca_level` increments when NSE adjusts strikes/lots for a corporate action.

---

## 5. DDL

### 5.1 Postgres reference schema (bitemporal)

```sql
CREATE EXTENSION IF NOT EXISTS btree_gist;
CREATE SCHEMA IF NOT EXISTS raw; CREATE SCHEMA IF NOT EXISTS ref; CREATE SCHEMA IF NOT EXISTS fin; CREATE SCHEMA IF NOT EXISTS ops;

-- Every fetched byte-stream
CREATE TABLE raw.source_document (
  doc_id         BIGSERIAL PRIMARY KEY,
  source         TEXT NOT NULL,          -- 'NSE_CM_UDIFF','NSE_CM_LEGACY','NSE_SEC_BHAVDATA','NSE_FO_UDIFF','NSE_CA_API','NSE_XBRL',...
  url            TEXT NOT NULL,
  business_date  DATE,                   -- trade date the file describes, if any
  fetched_at     TIMESTAMPTZ NOT NULL,
  http_status    INT NOT NULL,
  http_headers   JSONB,
  sha256         CHAR(64) NOT NULL,
  bytes          BIGINT NOT NULL,
  storage_path   TEXT NOT NULL,          -- lake/raw/... content-addressed
  published_at   TIMESTAMPTZ,            -- exchange dissemination time if known (Last-Modified, API field)
  parser_version TEXT,
  UNIQUE (source, sha256)
);

CREATE TABLE ref.issuer (
  issuer_id        BIGSERIAL PRIMARY KEY,
  isin_issuer_code CHAR(4),
  cin              TEXT,
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE ref.security (
  security_id      BIGSERIAL PRIMARY KEY,
  issuer_id        BIGINT REFERENCES ref.issuer,
  asset_class      TEXT NOT NULL CHECK (asset_class IN ('EQUITY','ETF','REIT','INVIT','INDEX','PREF','DEBT','MF')),
  first_trade_date DATE,
  last_trade_date  DATE,
  terminal_event   TEXT CHECK (terminal_event IN ('MERGED','VOL_DELIST','COMP_DELIST','IBC_EXTINGUISHED','SUSPENDED_INDEF','MATURED') OR terminal_event IS NULL),
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Time-ranged identifiers and attributes
CREATE TABLE ref.security_attr (
  security_id   BIGINT NOT NULL REFERENCES ref.security,
  attr          TEXT NOT NULL CHECK (attr IN ('ISIN','NSE_SYMBOL','NSE_SERIES','BSE_SCRIP','BSE_SYMBOL','NAME','FACE_VALUE','LISTING_STATUS','FO_ELIGIBLE','LOT_SIZE','SURV_GSM','SURV_ASM_LT','SURV_ASM_ST','SURV_ESM','FO_BAN')),
  value         TEXT NOT NULL,
  valid_period  DATERANGE NOT NULL,                  -- [first_valid, first_invalid)
  published_at  TIMESTAMPTZ NOT NULL,
  sys_period    TSTZRANGE NOT NULL DEFAULT tstzrange(now(), NULL),
  source_doc_id BIGINT REFERENCES raw.source_document,
  EXCLUDE USING gist (security_id WITH =, attr WITH =, valid_period WITH &&, sys_period WITH &&)
);
-- an identifier value cannot point to two securities at once
ALTER TABLE ref.security_attr ADD CONSTRAINT symbol_unique_in_time
  EXCLUDE USING gist (attr WITH =, value WITH =, valid_period WITH &&, sys_period WITH &&)
  WHERE (attr IN ('ISIN','NSE_SYMBOL','BSE_SCRIP'));

CREATE TYPE ref.ca_type AS ENUM ('SPLIT','CONSOLIDATION','BONUS','RIGHTS','DIVIDEND','SPECIAL_DIVIDEND','DEMERGER',
  'MERGER','BUYBACK','CAPITAL_REDUCTION','ISIN_CHANGE','SYMBOL_CHANGE','NAME_CHANGE','SERIES_CHANGE','DELISTING',
  'SUSPENSION','REVOCATION','INTEREST','REDEMPTION','OTHER');

CREATE TABLE ref.corporate_action (
  ca_id            BIGINT NOT NULL,
  version          INT NOT NULL,
  security_id      BIGINT NOT NULL REFERENCES ref.security,
  ca_type          ref.ca_type NOT NULL,
  ex_date          DATE,
  record_date      DATE,
  ratio_new        NUMERIC(20,8),   -- bonus x:y -> x ; rights x:y -> x ; split uses fv_*
  ratio_old        NUMERIC(20,8),   -- bonus x:y -> y
  fv_old           NUMERIC(20,8),
  fv_new           NUMERIC(20,8),
  cash_per_share   NUMERIC(20,8),   -- INR
  rights_price     NUMERIC(20,8),
  child_security_id BIGINT REFERENCES ref.security,   -- demerged entity / merger acquirer
  child_ratio      NUMERIC(20,8),   -- child shares per parent share
  price_factor     NUMERIC(24,14),  -- r_e, multiply pre-ex prices
  share_factor     NUMERIC(24,14),  -- m_e, shares after per share before
  factor_method    TEXT,            -- 'FV_RATIO','BONUS_RATIO','TERP','SPECIAL_PREOPEN','DIV_CLOSE','MANUAL'
  factor_status    TEXT NOT NULL CHECK (factor_status IN ('auto','verified','manual_override','pending_review','rejected')),
  raw_subject      TEXT,            -- exchange text, e.g. 'Bonus 2:1'
  exchange         TEXT NOT NULL CHECK (exchange IN ('NSE','BSE','BOTH')),
  published_at     TIMESTAMPTZ NOT NULL,
  sys_period       TSTZRANGE NOT NULL DEFAULT tstzrange(now(), NULL),
  source_doc_id    BIGINT REFERENCES raw.source_document,
  PRIMARY KEY (ca_id, version)
);
CREATE INDEX ON ref.corporate_action (security_id, ex_date);

CREATE TABLE ref.index_membership (
  index_code    TEXT NOT NULL,            -- 'NIFTY50','NIFTY500','NIFTYBANK',...
  security_id   BIGINT NOT NULL REFERENCES ref.security,
  valid_period  DATERANGE NOT NULL,       -- [effective_date, exit_effective_date)
  announced_at  TIMESTAMPTZ NOT NULL,     -- press release time
  is_dummy      BOOLEAN NOT NULL DEFAULT false,   -- demerger dummy constituent at constant price
  sys_period    TSTZRANGE NOT NULL DEFAULT tstzrange(now(), NULL),
  source_doc_id BIGINT REFERENCES raw.source_document,
  EXCLUDE USING gist (index_code WITH =, security_id WITH =, valid_period WITH &&, sys_period WITH &&)
);

CREATE TABLE ref.trading_calendar (
  exchange      TEXT NOT NULL,
  segment       TEXT NOT NULL,            -- 'CM','FO'
  session_date  DATE NOT NULL,
  session_type  TEXT NOT NULL CHECK (session_type IN ('REGULAR','MUHURAT','SPECIAL','HOLIDAY_NO_TRADE')),
  evidence      TEXT NOT NULL,            -- 'BHAVCOPY_PRESENT','HOLIDAY_MASTER','CIRCULAR'
  PRIMARY KEY (exchange, segment, session_date)
);

-- Fundamentals
CREATE TABLE fin.filing (
  filing_id        BIGSERIAL PRIMARY KEY,
  issuer_id        BIGINT NOT NULL REFERENCES ref.issuer,
  exchange         TEXT NOT NULL,
  filing_type      TEXT NOT NULL CHECK (filing_type IN ('RESULT','INTEGRATED_FIN','SHP','CG','ANNUAL_REPORT')),
  period_start     DATE, period_end DATE NOT NULL,
  period_kind      TEXT CHECK (period_kind IN ('Q','H','9M','FY')),
  consolidation    TEXT CHECK (consolidation IN ('STANDALONE','CONSOLIDATED')),
  audited          BOOLEAN,
  is_revision      BOOLEAN NOT NULL DEFAULT false,
  supersedes_id    BIGINT REFERENCES fin.filing,
  exchange_disseminated_at TIMESTAMPTZ,     -- PIT knowledge time
  kt_quality       TEXT NOT NULL CHECK (kt_quality IN ('exact','date_only','imputed')),
  taxonomy         TEXT,
  source_doc_id    BIGINT REFERENCES raw.source_document,
  sys_period       TSTZRANGE NOT NULL DEFAULT tstzrange(now(), NULL)
);
CREATE TABLE fin.fact (
  filing_id   BIGINT NOT NULL REFERENCES fin.filing,
  concept     TEXT NOT NULL,          -- QName from taxonomy
  ctx_start   DATE, ctx_end DATE NOT NULL, ctx_instant BOOLEAN NOT NULL,
  dims        JSONB NOT NULL DEFAULT '{}',
  value_num   NUMERIC, value_text TEXT,
  unit        TEXT, decimals INT,
  PRIMARY KEY (filing_id, concept, ctx_end, dims)
);

-- Releases
CREATE TABLE ops.release (
  release_id   BIGSERIAL PRIMARY KEY,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
  kind         TEXT NOT NULL CHECK (kind IN ('daily','weekly','adhoc')),
  code_sha     TEXT NOT NULL,
  parent_id    BIGINT REFERENCES ops.release,
  notes        TEXT
);
CREATE TABLE ops.release_file (
  release_id BIGINT REFERENCES ops.release, dataset TEXT NOT NULL, path TEXT NOT NULL,
  sha256 CHAR(64) NOT NULL, row_count BIGINT NOT NULL, min_date DATE, max_date DATE,
  PRIMARY KEY (release_id, dataset, path)
);
```

Bitemporal update rule (all `ref.*` and `fin.filing`): to correct a row, set `sys_period = tstzrange(lower(sys_period), now())` on the old row and insert the corrected row with `sys_period = tstzrange(now(), NULL)` in one transaction. Never DELETE. PIT read:

```sql
-- what did we believe at system time :S about the state valid on :D, using only info published by :K
SELECT * FROM ref.security_attr
WHERE sys_period @> :S::timestamptz AND valid_period @> :D::date AND published_at <= :K::timestamptz;
```

### 5.2 Parquet lake layout (canonical)

```
lake/raw/{source}/{YYYY}/{MM}/{DD}/{sha256}.{ext}            + {sha256}.meta.json
lake/canonical/eq_eod/exchange={NSE|BSE}/year={YYYY}/part-{release_id}-{n}.parquet
lake/canonical/fo_eod/exchange=NSE/year={YYYY}/month={MM}/part-....parquet
lake/canonical/fo_contract/exchange=NSE/part-....parquet
lake/canonical/participant_oi/year={YYYY}/...
lake/derived/eq_adjusted/as_of={YYYYMMDD}/release={id}/...
lake/derived/total_return/release={id}/...
```

Parquet settings: zstd level 6, row group ~128 MB, sorted by (security_id, trade_date), dictionary encoding on symbol/series. Writes via DuckDB `COPY ... (FORMAT parquet, PARTITION_BY (exchange, year))` (DuckDB 2.0 LTS docs: PARTITION_BY takes column names only; NULL partition written as `__HIVE_DEFAULT_PARTITION__`).

`eq_eod` columns: `trade_date DATE, exchange VARCHAR, security_id BIGINT, symbol VARCHAR, series VARCHAR, isin VARCHAR, open DECIMAL(18,4), high, low, close, last, prev_close DECIMAL(18,4), vwap DECIMAL(18,4) NULL, volume BIGINT, turnover_inr DECIMAL(24,2), trades BIGINT NULL, deliv_qty BIGINT NULL, deliv_pct DOUBLE NULL, source_format VARCHAR, source_doc_id BIGINT, published_at TIMESTAMP WITH TIME ZONE, ingested_at TIMESTAMP WITH TIME ZONE`. Normalize all values to INR (multiply lakh fields by 1e5).

`fo_eod` columns: `trade_date, exchange, contract_id BIGINT, underlying_security_id BIGINT NULL (NULL for index underlyings -> use index_id), underlying_symbol, instrument_type ('FUTIDX','FUTSTK','OPTIDX','OPTSTK','FUTIVX'), expiry_date, strike DECIMAL(18,4) NULL, option_type ('CE','PE',NULL), open, high, low, close, settle_price, underlying_price NULL, contracts BIGINT NULL, quantity BIGINT NULL, lot_size INT NULL, turnover_inr, oi BIGINT, oi_change BIGINT, exch_token BIGINT NULL, source_format, source_doc_id, published_at, ingested_at`.

### 5.3 ClickHouse (phase 2, minute bars)

```sql
CREATE TABLE md.bars_1m (
  ts            DateTime64(0, 'UTC') CODEC(DoubleDelta, ZSTD(3)),   -- bar open time
  instrument_id UInt64,                                             -- security_id or contract_id (high bit flags contracts)
  open          Decimal64(4) CODEC(ZSTD(3)),
  high          Decimal64(4) CODEC(ZSTD(3)),
  low           Decimal64(4) CODEC(ZSTD(3)),
  close         Decimal64(4) CODEC(ZSTD(3)),
  volume        UInt64 CODEC(T64, ZSTD(3)),
  oi            UInt64 CODEC(T64, ZSTD(3)),
  trades        UInt32 CODEC(T64, ZSTD(3)),
  source        LowCardinality(String),
  release_id    UInt32,
  ingested_at   DateTime64(3, 'UTC')
) ENGINE = ReplacingMergeTree(ingested_at)
PARTITION BY toYYYYMM(ts)
ORDER BY (instrument_id, ts);
```

ReplacingMergeTree dedups only at merge time; queries that need exact results must use `FINAL` or `argMax(col, ingested_at) GROUP BY instrument_id, ts` (ClickHouse docs). Reproducible reads add `WHERE ingested_at <= :release_cutoff`.

---

## 6. Algorithms

### 6.1 Ingestion state machine (per source, per business date)

`PENDING -> FETCHED (raw stored, sha256) -> PARSED (canonical rows staged) -> VALIDATED (checks pass) -> PUBLISHED (in release)`; failures go to `QUARANTINED` with reason. Idempotent: same sha256 = no-op. A changed file for an already-published date (exchange re-issued) creates a new canonical version in the next release and an `ops.revision_log` entry; old release unchanged.

Format router for CM: `trade_date < 2024-07-08 -> legacy parser (+ sec_bhavdata_full for delivery/vwap)`; `>= 2024-07-08 -> UDiFF parser (+ sec_bhavdata_full)`. Column mapping UDiFF -> canonical: TckrSymb->symbol, SctySrs->series, ISIN->isin, OpnPric/HghPric/LwPric/ClsPric/LastPric/PrvsClsgPric -> open/high/low/close/last/prev_close, TtlTradgVol->volume, TtlTrfVal->turnover_inr (unit to confirm, see tests), TtlNbOfTxsExctd->trades. Legacy: SYMBOL, SERIES, OPEN, HIGH, LOW, CLOSE, LAST, PREVCLOSE, TOTTRDQTY, TOTTRDVAL, TOTALTRADES, ISIN.

Series policy: ingest all series; canonical keeps all; research universe default = {EQ, BE, BZ} main board (+ {SM, ST, SZ} SME as a separate flag), following the eod2 VALID_SERIES set; exclude debt/ETF/govt series by `asset_class`.

### 6.2 Corporate-action parsing

1. Ingest CA records from NSE JSON (`corporates-corporateActions`, daily window plus monthly full refresh), PR-bundle `BC` files (historical), and BSE API. Merge on (isin or security_id, ex_date, normalized type).
2. Parse `subject` with ordered regexes, then require cross-source agreement or price-gap confirmation:
   - Split: `(?i)(sub-?division|split).*?(?:rs\.?|re\.?)\s*([\d.]+).*?(?:rs\.?|re\.?)\s*([\d.]+)` -> fv_old, fv_new. eod2 uses a looser `(\d+\.?\d*)[\/\- a-z\.]+(\d+\.?\d*)` and ratio group1/group2.
   - Bonus: `(?i)bonus\s*(\d+)\s*:\s*(\d+)` -> x new for y held (eod2 factor `1 + x/y` on shares).
   - Rights: `(?i)rights\s*(\d+)\s*:\s*(\d+).*?(?:premium|price|@)\s*(?:rs\.?)?\s*([\d.]+)`; rights price may need face value + premium.
   - Dividend: `(?i)(interim|final|special)?\s*dividend.*?(?:rs\.?|re\.?)\s*([\d.]+)` per share; multiple dividends in one subject must be summed ("Final Dividend - Rs 8 Per Share / Special Dividend - Rs 2 Per Share").
   - Demerger/merger/capital reduction: never auto-factor; `factor_status='pending_review'`, analyst fills `child_security_id`, `child_ratio`, method.
3. Price-gap confirmation: for split/bonus, expected ratio `r` vs observed `prev_close_on_ex_day / close_on_day_before`. In UDiFF/legacy files, `PrvsClsgPric` on ex-date is already exchange-adjusted, so `observed_r = PrvsClsgPric(ex) / ClsPric(ex-1)`. Accept if `abs(observed_r / r - 1) < 0.5%`; else `pending_review`. This exchange-adjusted previous close is the single best automated factor check available in India.

### 6.3 Price factor per event (r_e: multiply all prices strictly before ex_date)

- Split / consolidation: `r = fv_new / fv_old` (10->2 gives 0.2; 1->10 gives 10). Share factor `m = fv_old / fv_new`.
- Bonus x:y: `r = y / (x + y)`, `m = (x + y) / y`. Gensol "Bonus 2:1" -> r = 1/3.
- Rights x:y at S, with P_c = close on last cum-rights day: if S < P_c, `TERP = (y*P_c + x*S)/(x+y)`, `r = TERP / P_c`; else r = 1. m = 1 for price/volume series (shares outstanding handled separately).
- Demerger (India): use the special pre-open discovered price: `r = P_discovered / P_prev_close`. RIL/JFS: prev close 2841.85, discovered 2580.00, r = 0.907859; implied JFS value 261.85 per RIL share (1:1 entitlement). If no special session (older demergers), `r = (P_c - V_child*child_ratio)/P_c` with V_child = first listing-day close of the child, flagged `factor_method='CHILD_FIRST_CLOSE'` (contains look-ahead between ex-date and listing date; acceptable for adjustment but flag).
- Cash dividend (total-return and "fully adjusted" series only; NOT in split-only series): `r = (P_c - D) / P_c` with P_c = close on day before ex-date.
- Merger (target): terminal event, no factor; handled in returns (6.5).

### 6.4 Adjusted series (back-adjusted to an as-of date)

```
inputs: raw closes P[t], events E with (ex_date d_e, r_e, m_e, published_at p_e),
        as_of_date A, knowledge_ts K, mode in {SPLIT_ONLY, SPLIT_DIV}
events_used = { e : d_e <= A and p_e <= K and status in (auto, verified, manual_override)
                and (mode == SPLIT_DIV or type(e) != DIVIDEND) }
CPF[t] = product over e in events_used with d_e > t of r_e         # price factor
CSF[t] = product over e in events_used with d_e > t of m_e         # share factor
adj_price[t]  = P[t] * CPF[t]          (for t <= A)
adj_volume[t] = V[t] * CSF[t]
```

Equivalence: CRSP stores `cfacpr` anchored so that dividing by it yields prices in a base-date share unit (adj = abs(prc)/cfacpr); our CPF is `cfacpr(A)/cfacpr(t)`. Do not round adjusted prices to tick size (eod2 rounds to 0.05; we keep full precision). Adjusted series depend on A and K, so they live under `derived/eq_adjusted/as_of=...`; a backtest at decision date T must use A = T, K = T (or use raw prices + returns, which is cheaper and preferred).

### 6.5 Daily total return and delisting returns

For security i on trading day t (previous trading day of the security = t-1; if the security did not trade on some days, return spans the gap and is flagged `stale_days`):

```
R[t] = (P[t] * M[t] + D[t] + C[t]) / P[t-1] - 1
  M[t] = product of m_e for split/bonus with d_e = t  (1 otherwise)
  D[t] = cash per pre-event share with ex_date = t
  C[t] = child value per pre-event share with ex_date = t
         (demerger: child_ratio * child price; India: use special pre-open implied value)
  rights: R[t] = P[t] / (P[t-1] * r_rights) - 1   (CRSP-style, ignores subscription cash)
TRI[t] = TRI[t-1] * (1 + R[t]), TRI[first] = 1
```

Delisting (Shumway): the last return must include the delisting value.
- Merger/scheme: final R = value of consideration (acquirer shares * acquirer close on effective/listing date + cash) / last close - 1, booked on the last trading day + carry position into acquirer if stock consideration.
- Voluntary delisting (reverse book building): R = exit price / last close - 1, paid on exit date.
- Compulsory/performance delisting, IBC with equity extinguished, indefinite suspension with no exit: if no market value, apply replacement return -30% (Shumway 1997 NYSE/AMEX finding - number from literature, not on the abstract page) or -55% (Shumway and Warther 1999, Nasdaq, verified). Default for Indian small caps: -55%, configurable; IBC extinguished = -100%.
- Suspension: mark days as untradeable in `security_attr` (LISTING_STATUS); backtester must not fill orders on untradeable days and must hold through suspension.
Store `delist_return`, `delist_method` separately from `R` (CRSP practice), and combine as `(1+R_last)*(1+delist_return)-1` in derived panels.

### 6.6 Historical index membership reconstruction

1. Seed: current constituent list for each index from niftyindices (download daily from day one going forward - this is exact PIT).
2. Gather every change event: niftyindices press releases (`https://niftyindices.com/Press_Release/ind_prs{DDMMYYYY}.pdf`, suffix variants `_1`, and newer `https://nsearchives.nseindia.com/web/pressrelease/{YYYY-MM}/ind_prs{DDMMYYYY}_{timestamp}.pdf`), NSE F&O circulars announcing index changes (`/content/circulars/FAOP*.pdf`), and ad-hoc replacements (suspensions, mergers, demergers). Verified press release format: announcement date, effective date ("effective from Sept 30, 2025 (close of Sept 29, 2025)"), per-index "excluded" and "included" tables with Company Name and Symbol, no ISIN.
3. Walk backward from the seed: for each event (latest first) remove included, add excluded. Map symbols to `security_id` using symbol validity on the announcement date (symbols get renamed; this is why the press-release symbol must be resolved at that date).
4. `valid_period` lower bound = effective date (first session as a member); `announced_at` = press release date (use 17:00 IST if no time known). Announcement-effect research uses `announced_at`; holdings replication uses `valid_period`.
5. Demerger dummy: when a demerger occurs, NSE adds a dummy constituent at constant price (prev close - special pre-open price) after close T-1, keeps it until listing, then holds the real symbol and removes it after close of the third listing day (verified, NSE RIL methodology page). Represent with `is_dummy=true`; Nifty 50 then has 51 members during that window.
6. Validate: count = target count per day (except dummy windows); replicate index daily return from constituents (needs free-float factors; derive IWF from shareholding pattern public holding) and compare with official close; residual > 25 bps on any day triggers a "missing change" investigation.
Gaps: pre-2008 press releases may not be online (UNVERIFIED). Fallback: rank-based proxy (as in the arXiv study) flagged `source='PROXY'`, never mixed silently with official membership.

### 6.7 Fundamentals PIT selection

```
value(issuer, concept, period_end, consolidation, K) =
  fact from filing f where f.exchange_disseminated_at <= K
  choose f with max(exchange_disseminated_at), tie -> max(filing_id)
```
TTM built only from filings all known at K. If `kt_quality='imputed'`, knowledge time = period_end + 45 days (quarterly) or + 60 days (annual), shifted to the next trading day 09:15 IST.

---

## 7. Edge cases (must be handled and tested)

1. UDiFF switch 2024-07-08: different headers, ISO dates, file names; old URLs return 404 after switch (jugaad-data doc).
2. Unit mismatches: legacy `TOTTRDVAL` (INR), `sec_bhavdata TURNOVER_LACS` (lakhs), legacy FO `VAL_INLAKH` (lakhs), FO `CONTRACTS` vs UDiFF `TtlTradgVol` (quantity?) - normalize and test.
3. Header whitespace and `-` placeholders in sec_bhavdata delivery columns for non-delivery series.
4. Series migrations EQ <-> BE/BZ (surveillance) - same security, price continuity, different settlement (trade-to-trade).
5. ISIN change on split (Kotak 2026-01-14) and on capital reduction (UNVERIFIED examples) - same security_id.
6. Symbol rename (e.g. company name changes) - same security_id; press releases quote symbol at announcement date.
7. Demergers with special pre-open session (RIL/JFS 2023-07-20); child trades only weeks later; index dummy constituent.
8. Mergers: target stops trading; holders receive acquirer shares at swap ratio (e.g. HDFC Ltd into HDFC Bank 2023 - ratio and dates UNVERIFIED).
9. Multiple CAs with same ex-date (bonus + split same day; dividend + bonus) - multiply factors; order irrelevant for multiplicative factors but share-count math must use both.
10. CA announced then revised or cancelled (ex-date moved for holiday: Ajmera Realty ex-date revised to 2026-01-14 due to 2026-01-15 holiday) - new version row; old version's `sys_period` closed.
11. Dividends with record date but ex-date = record date under T+1 settlement (since 2023; UNVERIFIED exact date) vs earlier T+2 era where ex-date = record date - 1 trading day. Never derive ex-date from record date; read exDate.
12. Trading calendar: Saturday special sessions, Muhurat sessions (evening, ~1 hour), unscheduled closures. Calendar = presence of bhavcopy, cross-checked with holiday master.
13. F&O: expiry weekday changes, holiday-shifted expiries, weekly expiry discontinuations, lot-size revisions mid-contract, strike adjustments after CAs (new `ca_level`), token reuse after expiry.
14. Stocks suspended for months then delisted - stale last price; returns must not use stale prices as tradeable.
15. SME platform securities (SM/ST/SZ series) - separate lot-based trading; exclude by default.
16. Partly paid shares (`IN9` ISINs) and rights entitlements (RE series, UNVERIFIED code) - separate securities, exclude from equity universe.
17. Restated financials: a later filing for the same period (revision) must not overwrite the first-reported values.
18. Consolidated vs standalone: companies without subsidiaries file standalone only; never fall back silently - record the choice.
19. Macro base-year changes (CPI 2024=100, GDP 2022-23) - old vintages preserved; linked series are a derived product.
20. NSE host change (`nseindia.com` -> `nseindia.in` redirect observed) and geo-blocking.
21. Duplicate rows for same key within a file (conflicting) - quarantine both, do not take last (dailybulls guidance).
22. Timezone: naive timestamps in files are IST; convert explicitly.

---

## 8. Data quality framework

Implementation: pandera `DataFrameModel` per canonical dataset (`strict=True`, `coerce=True`, field constraints `ge/le/isin/nullable/unique`, `@pa.check` for column rules, `@pa.dataframe_check` for row rules), run lazily (collect all failures). Cross-dataset and temporal checks run as SQL in DuckDB and write to `ops.dq_result(check_id, dataset, business_date, severity, n_fail, sample_json, release_id)`. Great Expectations is optional (heavier); pandera is sufficient and code-native.

Severity: `BLOCK` (dataset not published), `WARN` (published, alert), `INFO`.

| ID | Dataset | Check | Severity |
|---|---|---|---|
| Q01 | eq_eod | `0 < low <= min(open, close) <= max(open, close) <= high` | BLOCK if >0.1% rows, else WARN |
| Q02 | eq_eod | unique (exchange, trade_date, security_id, series) | BLOCK |
| Q03 | eq_eod | row count within +/-20% of trailing 20-session median | WARN |
| Q04 | eq_eod | every trading_calendar session has a file; no file on a non-session | BLOCK |
| Q05 | eq_eod | `prev_close(t) == close(t-1)` for same security, unless a CA has ex_date t; mismatch without CA -> CA candidate | WARN (feeds CA discovery) |
| Q06 | eq_eod | abs daily return > 30% (EQ) without CA or listing event | WARN, manual review queue |
| Q07 | eq_eod | `deliv_qty <= volume`, `0 <= deliv_pct <= 100` | BLOCK |
| Q08 | eq_eod | unmapped rows (no security_id) = 0 | BLOCK (quarantine rows, publish rest only if <0.05%) |
| Q09 | eq_eod | NSE vs BSE close for dual-listed EQ within 2% | WARN |
| Q10 | fo_eod | `expiry_date >= trade_date`; options `strike > 0`; futures strike null | BLOCK |
| Q11 | fo_eod | `oi(t) - oi(t-1) == oi_change(t)` per contract | WARN |
| Q12 | fo_eod | futures close vs underlying close within 5% (index) / 10% (stock) | WARN |
| Q13 | fo_eod | put-call parity sanity on ATM near-month (|C - P - (F - K)*DF| / F < 1%) | INFO |
| Q14 | corporate_action | every `auto` factor confirmed by Q05 observed ratio within 0.5% | WARN -> pending_review |
| Q15 | corporate_action | factor in (0, 50]; bonus/split r < 1 unless consolidation | BLOCK |
| Q16 | index_membership | member count per day = target (or target+dummies) | BLOCK |
| Q17 | index_membership | replication residual vs official index <= 25 bps daily (when IWF available) | WARN |
| Q18 | security_attr | no identifier value maps to two securities at the same valid & sys time (DB-enforced) | BLOCK |
| Q19 | fin.fact | balance sheet identity: total assets = total equity + liabilities within 0.5% | WARN |
| Q20 | all | freshness SLA (below) | WARN -> page on-call |
| Q21 | all | raw sha256 re-verification on weekly sample of 1% of files | BLOCK on mismatch |

Freshness SLAs (IST; publication times per NSE EOD spec "~17:45" and community "by 6 PM"):

| Feed | Expected | SLA (published to release) | Escalation |
|---|---|---|---|
| NSE CM UDiFF + sec_bhavdata_full | 17:45-18:30 | 19:30 | 20:30 page |
| NSE FO UDiFF | 18:00-19:00 (UNVERIFIED) | 20:00 | 21:00 page |
| Participant OI, ban list, REG_IND | evening (UNVERIFIED) | 22:00; ban list re-check 08:00 next day | 08:30 |
| Corporate actions | intraday | poll 08:00, 13:00, 21:00 | daily diff report |
| Results/XBRL filings | intraday, often post-market | poll every 5 min 08:00-24:00 on results season, 30 min otherwise | 60 min lag alert |
| Macro (MoSPI/RBI) | per release calendar | release time + 2h | +6h |

Reconciliation jobs: (1) daily NSE vs BSE closes; (2) weekly scraped vs licensed feed (once purchased) full diff; (3) monthly re-download of a random 2% sample of historical dates, compare sha256 (detects silent exchange re-issues); (4) quarterly index replication report.

---

## 9. Sizing (estimates; assumptions explicit)

Assumptions: ~248 sessions/yr; 20 yrs = ~4,960 sessions. NSE CM rows/day avg 2,500 (all series, rising over time); BSE CM rows/day avg 4,000. NSE FO rows/day: 5k (2001-2010), 20k (2011-2018), 45k (2019-2026) - UNVERIFIED, measure on real files. Parquet compressed ~40 B/row for EOD, ~12-15 B/row for sorted 1-min bars in ClickHouse/Parquet.

| Dataset | Rows | Compressed size |
|---|---|---|
| NSE CM EOD 20y | ~12.4 M | ~0.5 GB |
| BSE CM EOD 20y | ~20 M | ~0.8 GB |
| sec_bhavdata delivery 20y | ~12 M | ~0.4 GB |
| NSE FO EOD 2000-2026 | ~140 M (12.5M + 40M + 90M) | ~5-7 GB |
| BSE FO EOD (Sensex options era) | ~20 M | ~1 GB |
| 1-min equities 5y (2,000 NSE stocks x 375 bars x 1,240 sessions) | ~0.93 B | ~12-15 GB |
| 1-min indices 5y (100 indices) | ~47 M | <1 GB |
| 1-min futures 5y (~600 live contracts) | ~0.28 B | ~4 GB |
| 1-min options 5y, restricted (5 indices x 2 expiries x 41 strikes x 2 + 200 stocks x 21 strikes x 2 near-month = ~9,200 contracts, dense) | ~4.3 B dense, ~2 B sparse (only bars with trades) | ~25-60 GB |
| 1-min options 5y, full chain | ~10-15 B upper bound | ~150-200 GB |
| Fundamentals facts (3,000 issuers x 4 filings/yr x 15 yrs x ~400 facts x 2 consolidation) | ~144 M | ~2 GB |
| Raw landing zone (all original files, 20y) | - | ~50-150 GB (UNVERIFIED) |

Conclusion: EOD + fundamentals fit comfortably in Parquet/DuckDB on one workstation (<20 GB). Minute data with options drives the ClickHouse choice; one server with 64-128 GB RAM, 2-4 TB NVMe is enough for 5 years.

Storage engine evidence: arXiv 2301.12561 (single-threaded, open-source editions) found kdb+ fastest, TimescaleDB highest query latency in most tests, ClickHouse slowest bulk write but better queries than TimescaleDB. Tinybird (vendor) cites ClickBench where TimescaleDB is 6.8x slower than ClickHouse on analytical queries, ClickHouse compression 10-100x vs TimescaleDB 2-10x, and ClickHouse's eventual-consistency model (acceptable for batch-loaded, append-only market data).

---

## 10. Snapshotting and reproducibility

- RAW is write-once (object store with versioning/object-lock, or ZFS snapshots on NAS). Never delete.
- Each daily job ends with `ops.release` row: lists every Parquet file (path, sha256, rows, date span) of every dataset as of that release; unchanged files are referenced, not copied (copy-on-write).
- Postgres reference data is bitemporal; the release stores `sys_cutoff = release.created_at`; readers use `sys_period @> sys_cutoff`. Nightly `pg_dump` retained 90 days + monthly forever.
- Research API: `load(dataset, release_id, start, end, as_of=None)`; a backtest record stores `release_id`, `code_sha`, parameters, and output hash.
- Weekly "golden" release is immutable and used for published research; daily releases can be garbage-collected after 90 days except when referenced by a recorded backtest.

---

## 11. Acceptance tests

AT-01 Format continuity: for 2024-07-05 (legacy) -> 2024-07-08 (UDiFF), for EQ securities trading both days without CA, `PrvsClsgPric(2024-07-08) == CLOSE(2024-07-05)` for >= 99.9% of rows.
AT-02 Unit normalization: for a 2024 date with both legacy-era sec_bhavdata and UDiFF available, `turnover_inr` from UDiFF and `TURNOVER_LACS*1e5` agree within 0.1% for >= 99% of EQ rows (establishes UDiFF TtlTrfVal unit).
AT-03 RIL demerger: with A >= 2023-07-20, adjusted close of RELIANCE on 2023-07-19 = 2841.85 x 2580/2841.85 = 2580.00 (+/- 0.01); with K < 2023-07-20 09:00 IST the factor is not applied.
AT-04 Bonus: GENSOL "Bonus 2:1" ex 2023-10-17 parses to x=2, y=1, r=0.333333, m=3; observed `PrvsClsgPric/ClsPric(prev)` within 0.5% of r.
AT-05 Split + ISIN change: KOTAKBANK split Rs 5 -> Re 1 effective 2026-01-14 -> r = 0.2; new ISIN INE237A01036 and the pre-split ISIN both resolve to one `security_id`; the adjusted series has no >5% jump on 2026-01-14 attributable to the split.
AT-06 Survivorship: the universe on 2015-06-30 includes every security with an EQ/BE/BZ row in that day's bhavcopy, including ones absent from the current EQUITY_L.csv; count equals bhavcopy distinct ISINs in those series.
AT-07 Membership: NIFTY50 has 50 members on every session except the JFS dummy window (2023-07-20 to JFS removal date) where it has 51 including `is_dummy`; the 2025-09-30 changes from press release ind_prs22082025 are reflected with valid_period lower bound 2025-09-30.
AT-08 Index replication: equal to or below 25 bps daily residual on 95% of sessions for NIFTY50 over 2020-2026 once IWF data is loaded.
AT-09 Fundamentals PIT: for a company with a revised filing, `value(..., K)` returns the original figure for K before the revision timestamp and the revised figure after.
AT-10 Reproducibility: running the reference backtest twice against the same `release_id` produces identical output hashes; running it against a later release that only added new dates produces identical results for the overlapping window.
AT-11 Idempotency: re-ingesting an already ingested file produces zero new canonical rows and no new release files.
AT-12 Delisting: a compulsorily delisted security with no exit price receives `delist_return = -0.55` (configurable) and its final position is closed in the backtest at that return.
AT-13 F&O contract identity: a contract whose exchange token is reused after expiry by a new contract maps to two different `contract_id`s.
AT-14 Calendar: every session in `ref.trading_calendar` with `session_type IN ('REGULAR','MUHURAT','SPECIAL')` has CM and FO files; no files exist for `HOLIDAY_NO_TRADE`.
AT-15 Scraper politeness: under a simulated 100-request burst, the client never exceeds 1 req/s to `/api` and pauses 30 min after 5 consecutive 403s.

---

## 12. Open questions

1. Licensing: buy NSE EOD (CM + F&O) now, or after scraped bootstrap? Is NSE "Historical trade data" (INR 1.1 lakh/segment/yr) delivered with multi-year back history, or only forward? Ask NSE Data & Analytics.
2. Exact archive start dates for legacy CM/FO bhavcopy, sec_bhavdata_full, REG_IND, participant OI - measure by probing (politely) from an Indian IP.
3. UDiFF FO `TtlTradgVol` semantics (contracts vs quantity) and `FinInstrmTp` code list - confirm from NSE UDiFF file-format PDF on the "forms-formats-members" page.
4. Pre-XBRL fundamentals: buy CMIE Prowess/ACE, or extract from PDFs? Does CMIE keep as-first-reported values (true PIT)?
5. Exact dissemination timestamps for historical filings: does NSE `corporates-financial-results` expose a broadcast datetime for old filings?
6. Historical free-float (IWF) factors for index replication - derive from SHP or source from NSE Indices (paid)?
7. Pre-2008 Nifty change press releases availability.
8. NSE official MCP servers: confirm existence, terms of use, and whether they may be used for systematic reconciliation.
9. Replacement delisting return calibration for India (-30% vs -55%): estimate from Indian cases where post-delisting OTC/exit values are known.
10. BSE bhavcopy URL patterns and UDiFF switch date (not verified in this research).

Research limits: the web-search budget for this session was exhausted before BSE, SAST/PIT disclosure rules, NSDL FPI, Trendlyne and vendor prices could be searched; those items are marked UNVERIFIED. The CRSP methodology PDF (robots.txt unreachable), RBI press-release page, and one GitHub issue (hariharanvisves/indian-market-skills #42, fetch-service rate limit) could not be read.

---

## Sources (pages actually opened)

NSE / BSE primary
- https://nsearchives.nseindia.com/content/circulars/CMTR62825.pdf (interim bhavcopy revision, July 2024)
- https://nsearchives.nseindia.com/content/circulars/MSD74764.pdf (Extranet .DAT bhavcopy, June 2026)
- https://nsearchives.nseindia.com/content/circulars/MSD77208.pdf (Extranet/NNF bhavcopy discontinuation moved to 2027-01-09)
- https://nsearchives.nseindia.com/content/press/Data_Details_F_n_O.pdf
- https://nsearchives.nseindia.com/content/press/EOD_CM_n_FAO.pdf
- https://nsearchives.nseindia.com/web/sites/default/files/inline-files/REG_INDDDMMYY_File%20Structure%201.pdf
- https://www.nseindia.in/static/companies-listing/xbrl-information
- https://www.nseindia.in/static/resources/nse-corporate-adjustment-for-reliance-Industries-Ltd-in-nifty-indices
- https://www.nseindia.in/nse-mcp (returned geo-block notice)
- https://nsearchives.nseindia.com//web/mediaattachment/2026-03/NSE_Pricing_file_-_Domestic_clients_20260309171343.pdf
- https://niftyindices.com/Press_Release/ind_prs22082025.pdf
- https://www.bseindia.com/downloads1/UDiFF_guidance_document_Ver1_0.pdf

Open-source libraries and community
- https://raw.githubusercontent.com/jugaad-py/jugaad-data/master/docs/HISTORICAL_DATA_GUIDE.md
- https://raw.githubusercontent.com/jugaad-py/jugaad-data/master/jugaad_data/nse/archives.py
- https://github.com/jugaad-py/jugaad-data/issues/79
- https://raw.githubusercontent.com/RuchiTanmay/nselib/main/nselib/constants.py
- https://github.com/finance-quote/finance-quote/blob/master/lib/Finance/Quote/NSEIndia.pm (UDiFF header, via GitHub code search)
- https://github.com/BennyThadikaran/eod2/blob/main/README.md and https://raw.githubusercontent.com/BennyThadikaran/eod2/main/src/defs/defs.py
- https://bennythadikaran.github.io/NseIndiaApi/api.html and https://raw.githubusercontent.com/BennyThadikaran/NseIndiaApi/main/src/nse/NSE.py and .../src/samples/actions.json
- https://raw.githubusercontent.com/aeron7/nsepython/master/nsepython/rahu.py
- https://pypi.org/project/NseKit/
- https://pypi.org/project/india-corp-actions/
- https://docs.openalgo.in/new-features/historify
- https://nikhilsuthar.github.io/indian-market-data/data-sources.html
- https://nikhilsuthar.github.io/indian-market-data/data-catalog.html
- https://tradingqna.com/t/has-nse-changed-bhavcopy-location/169551
- https://dailybulls.in/building-clean-nse-data-pipeline-bhavcopy-pandas/
- https://indfolio.com/blog/nse-historical-data-free
- https://rhnvrm.github.io/stock-market-circulars/tags/isin-change/
- https://git.captnemo.in/nemo/india-isin-data/raw/commit/5dd903adde23c608962a2cae2833cb5b0af7e28e/README.md
- https://archive.linux.duke.edu/cran/web/packages/nser/vignettes/fobhav.html
- https://www.businesstoday.in/markets/company-stock/story/ril-share-price-settles-at-rs-2580-in-special-pre-open-session-jio-financial-at-rs-26185-390530-2023-07-20

PIT methodology, vendors, research
- https://leiq.bus.umich.edu/docs/crsp_factor_adjustment.pdf
- https://mk0417.github.io/financial-database/_sources/class02.md.txt
- https://ideas.repec.org/a/bla/jfinan/v52y1997i1p327-40.html (Shumway 1997)
- https://ideas.repec.org/a/bla/jfinan/v54y1999i6p2361-2379.html (Shumway and Warther 1999)
- https://www.bloomberg.com/company/press/bloomberg-launches-point-in-time-data-solution-that-gives-quants-a-competitive-edge
- https://qlib.readthedocs.io/en/latest/advanced/PIT.html
- https://concretumgroup.com/historical-constituents-of-an-equity-index-in-python-norgate-data/
- https://arcticdb.io/blog/time-travel-in-arcticdb/
- https://martinfowler.com/articles/bitemporal-history.html
- https://arxiv.org/pdf/2603.19380 (Nifty Smallcap 250 survivorship)
- https://www.iimtrichy.ac.in/lrc-compinfo (Prowess/ACE/Capitaline coverage)
- https://www.marketcalls.in/?p=47645 (GDFL IEOD)
- https://subscriptions.fyers.in/true-data.html
- https://www.amfiindia.com/online-center/portfolio-disclosure (JS-rendered, no content extracted)

Storage and data quality
- https://clickhouse.com/docs/engines/table-engines/mergetree-family/replacingmergetree
- https://duckdb.org/docs/2.0/data/partitioning/hive_partitioning.html
- https://www.tinybird.co/blog/clickhouse-vs-timescaledb
- https://arxiv.org/pdf/2301.12561
- https://pandera.readthedocs.io/en/stable/schema_models.html

Macro
- https://api.mospi.gov.in/API/CPI%20API%20User%20Manual.pdf
- https://www.drishtiias.com/daily-updates/daily-news-analysis/cpi-base-year-revised-to-2024/print_manually
