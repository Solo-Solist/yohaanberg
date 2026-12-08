# 04 - Alpha Signals: Factor Library, Signal Combination, Calibration, Events, Regimes

Status: research draft for the BharatTerminal master spec, 2026-12-08. Audience: the implementing LLM/engineer. Everything below is a requirement unless marked "OPTION" or "OPEN". Items not confirmed against a page actually opened are marked UNVERIFIED. Costs, risk model, portfolio construction and data plumbing are owned by other sections. This section only states what it needs from them.

---

## 0. Decisions (read first)

D1. **Universe.** Research universe = Nifty 500 constituents as of each date (PIT membership), plus any F&O-eligible stock not in Nifty 500. Tradable alpha universe = stocks with 63-day median daily traded value >= INR 10 crore and >= 240 trading days of history. Expected size 450-650 names. Exclude stocks in ASM/GSM surveillance stages and stocks that hit upper/lower circuit on >= 20% of days in the last 252 (mirrors the NSE momentum-index exclusion).

D2. **Rebalance cadence and horizon.** Primary signal horizon is 21 trading days (monthly), with a fast sleeve at 5 days and a slow sleeve at 63 days. Signals are computed after the close on day t and can be traded no earlier than day t+1 (VWAP or close). All targets skip one day: the label for features at t is the return from close(t+1) to close(t+1+h).

D3. **Size is a risk control, not an alpha.** In India the size premium is negative over long samples. The IIMA SMB factor has -4.54% annualised geometric return since 1994 and an -86.9% drawdown that has never recovered (IIMA library). log(mcap) is a neutralisation variable only.

D4. **Core alpha families, in priority order:** (1) momentum, in residual / volatility-scaled / 52-week-high forms; (2) quality/profitability (QMJ-style); (3) low-risk (BAB / low volatility / Jensen alpha); (4) value (E/P, B/P, CF/P, EBITDA/EV); (5) earnings surprise (SUE, announcement return); (6) ownership and insider (promoter/insider net buying, pledge); (7) short-term reversal, used only in the fast sleeve and only on liquid names. Investment, accruals, seasonality, delivery %, FII and MF changes are "candidate" factors. They enter production only if they pass the acceptance tests in Section 9.

D5. **Combination architecture.** Three model families are trained on the same preprocessed features and the same target: (a) linear: shrunk-ICIR weighted composite plus ridge; (b) GBDT: LightGBM regression plus LambdaRank; (c) a small MLP ensemble. They are blended equally after cross-sectional rank-gauss, then partially neutralised. The linear model is the production baseline. ML members replace it only if they beat it out of sample net of costs (Section 9, test T14).

D6. **Validation.** Purged, embargoed walk-forward only: monthly retrain, expanding window from 2008-01, embargo = h + 5 trading days. The final holdout 2023-01 to latest is touched once per model release. Probability of backtest overfitting (CSCV) must be < 0.2.

D7. **Outputs per stock per day:** `score` (rank-gauss, mean 0, sd 1); `exp_resid_ret_h` (bps, h = 5/21/63); `p_top`, `p_mid`, `p_bottom` (calibrated tercile probabilities for 21d residual return); `label` in {BUY, HOLD, AVOID}; `confidence`; and the top 5 factor contributions (SHAP for GBDT, weight x exposure for linear).

D8. **Regime model.** Use a 3-state Gaussian HMM on weekly market features, with filtered probabilities only, plus a transparent rules overlay. Regimes are allowed to change (i) the momentum weight (crash guard), (ii) gross exposure suggestions, and (iii) nothing else, unless an OOS test shows t >= 2 improvement.

D9. **Point-in-time is non-negotiable.** Every fundamental, ownership or event input carries `as_of_ts` = exchange dissemination timestamp. Missing timestamps use the conservative fallback lags in Section 2.3.

D10. **Banks, NBFCs and insurers** form a separate "FIN" group with their own quality/value definitions (Section 3.3). Non-financial accounting factors are set to missing for FIN, never computed.

D11. **Priors are deliberately modest.** Composite monthly rank IC planning number is 0.04-0.06. Long-only active IR after costs is 0.4-0.7. Any backtest showing a net Sharpe above 2 on this universe is treated as a bug until proven otherwise (Section 8).

---

## 1. Evidence base for India (what we believe and why)

| Factor | Indian evidence (sample, magnitude) | Source | Prior strength |
|---|---|---|---|
| Momentum 12-1 (WML) | ~20.7% p.a. log return, 1993-2012, value-weighted, monthly rebalance. Strongest of 4 factors | Agarwalla, Jacob, Varma (2013) IIMA WP | Strong |
| Momentum, updated | WML 11.00% annualised geometric since Jan 1994 (to Mar 2023). Max DD -63.5% (Mar 2000 - Dec 2000, recovered Mar 2005) | IIMA Indian FF-Momentum library | Strong but crash-prone |
| Momentum and liquidity | Momentum significant for BSE stocks 2000-2021, stronger in the most liquid stocks. Illiquid stocks show reversals | Chui, Ranganathan, Rohit, Veeraraghavan (2023) PBFJ | Strong; supports a liquidity filter |
| Momentum index | Nifty200 Momentum 30: 19.19% CAGR vs 15.08% for Nifty 200 (Apr 2005 - Feb 2026). Return/risk 0.92 vs 0.79. DD -67.7% (2008). Weak years 2008, 2009, 2018, 2022 | NSE momentum whitepaper 2026 | Strong long-run, cyclical |
| Momentum, recent | Index 1Y -8.48%, 5Y CAGR 7.93% vs Nifty 200 8.26% (to 31-Oct-2026). Drawdown Sep 2024 - Mar 2025. 2025 return ~3% | NSE Index Dashboard Oct 2026; Value Research; Outlook Money | Decay/crowding warning |
| Momentum crowding | Dec 2025 rebalance: 19 replacements, ~INR 16,130 cr round-trip passive flow. Flows into 27 stocks > 1-day ADV. Jun 2025: 20 of 30 replaced | Business Standard (Dec 2025); Value Research | Crowding is real |
| Residual momentum | Sharpe roughly doubles vs total-return momentum (US, 1930-2009: 0.90 vs 0.45) | Blitz, Huij, Martens (2011) | Strong (US). India UNVERIFIED |
| 52-week high | Nearness to the 52w high predicts returns better than past return. No long-run reversal (US) | George and Hwang (2004), via Alpha Architect | Medium. India UNVERIFIED |
| Value (HML) | HML ~5.9% p.a. 1993-2012. 6.55% annualised since 1994. Large Indian firms are mostly growth | AJV (2013); IIMA library | Medium-strong |
| Value, recent | Nifty200 Value 30: 5Y CAGR 22.42% vs 8.26% (Oct 2026). Best factor in 2025 (~15.7%) | NSE Dashboard Oct 2026; Outlook Money | Strong recent, cyclical |
| Value in 5-factor | Value significant in India (unlike the US). Investment (CMA) redundant given profitability (RMW). BSE-500, 1999-2020 | Singh, Singh, Prakash (2022) IJMF | Medium |
| Quality (QMJ) | QMJ 4-factor alpha 0.92%/month. Long-only quality alpha 0.69%/month. Driven by profitability and payout. Low churn | Jacob, Pradeep, Varma (2022) IIMA WP | Strong |
| Low beta / BAB | BAB 4-factor alpha 1.08%/month. Mean annual return 29.1% (1998-2013). High-vol quintile 4F alpha -2.63%/month | Agarwalla, Jacob, Varma, Vasudevan (2014) IIMA WP | Strong |
| Low beta (Nifty 500) | lb-hb 15.15% p.a. (Sharpe 0.54). BAB 4F alpha 15.48% p.a., 2001-2014. Tilts: -HML, +WML | Joshipura and Joshipura (2017) | Strong |
| Low vol + profitability | Volatility scaled by (1+net margin) keeps an inverse relation with returns. Nifty 500, 2003-2022 | Tulsyan (2026) EEL | Medium |
| Alpha + low vol index | Nifty Alpha Low-Vol 30: 19.0% CAGR, vol 18.5%, return/risk 1.03 vs 0.58 for Nifty 100 | NSE whitepaper 2020 | Medium (index backtest) |
| PEAD / SUE | P10-P1 drift 4.8% over days +2..+64 (Nifty 500, 2002-2017). Drift fell from 5.7% to 4.2% after 2008. Stronger in small, high-P/B, low-beta stocks | Harshita, Singh, Yadav (2018) | Strong |
| PEAD (second sample) | High-minus-low UE quartile hedge 7.3% over +2..+64 (1,398 NSE firms, 2008-2014) | Krishnan and Rangan (2016) NSE-IGIDR WP | Strong |
| Insider trades | Buy-minus-sell CAR 1.53% at 3 months, 8.22% at 12 months. Driven by sells (-7.32% over 12m) and by promoters | Krishnan and Rangan (2016) | Medium-strong |
| Promoter pledge | Univariate negative reaction; multivariate positive on average; mixed. First-year pledgers manage earnings upward | Bang, Sonti, Thirumalai (ISB); Asija, Marisetty, Rangan (NSE WP) | Weak as alpha; use as risk filter |
| Index inclusion | Nifty additions +1.47% on the effective day, reversal -1.53% by day 9. Deletions -1.60% with later reversal (1996-2003) | Kumar (NSE research paper) | Medium; event trade |
| Index rebalance ownership | Institutional ownership rises for added stocks, FIIs react faster than MFs (2002-2016) | Ahluwalia, Mishra, Tripathy (2020) JMFM | Medium |
| FII flows (stock-level) | High FII flow innovation gives a permanent price rise. Low innovation gives a decline that partly reverses within a week. Stronger in stress | Anshuman et al., IGC / Ideas for India | Medium. Daily stock-level data may not be public (OPEN) |
| Buybacks | No long-run repurchase anomaly. Open-market BHARs insignificant. Tender offers insignificant under FF3/FF4 | Agarwalla, Jacob, Vasudevan (IIMA) | Do not trade |
| Seasonality | November effect (EGARCH month dummies); not stable over time | Harshita, Singh, Yadav (2018) JAMR | Weak |
| Delivery % | Only practitioner screens and low-tier studies found | Search only | UNVERIFIED; candidate |
| MF holding changes | Herding studies exist; no robust return-predictability evidence opened | Search only | UNVERIFIED; candidate |
| Analyst revisions | No India-specific study opened. Coverage is thin outside ~250 names | none | UNVERIFIED; depends on vendor |
| ML cross-section | 71 countries: the combination forecast is best (OOS R2 2.21%/month). Predictability higher in emerging, less liquid markets. Top predictors: long-term reversal, size, E/P, momentum | Cakici and Zaremba (2021) | Medium |

**What the evidence implies for design:**
1. India has stronger anomaly premia than the US, but with deep factor drawdowns (WML -63%, HML -66%).
2. Momentum is the strongest long-run premium. It is now heavily replicated by passive products (Nifty200 Momentum 30 ETFs/index funds) and had a weak 2024-2026. Prefer residual and less-crowded momentum variants, and avoid trading at the index rebalance dates.
3. Quality and low-risk have the best risk-adjusted Indian evidence. Their likely mechanism is governance and tunnelling, plus leverage constraints. Both were weak in 2025-26 (Quality 30 5Y CAGR 6.96%), so do not over-weight on recent data.
4. Published-factor decay: Jensen-Kelly-Pedersen estimate OOS alpha at about 2/3 of in-sample (0.45%/m to 0.31%/m) globally. Haircut every literature number by >= 1/3. In India, crowded factors (momentum) should be haircut by 1/2.

---

## 2. Global data and preprocessing conventions

### 2.1 Required inputs (from the data section)
- Daily adjusted OHLCV, VWAP, number of trades, delivery quantity and delivery % (NSE security-wise delivery file), total return index for Nifty 50/200/500 and sector indices. Corporate-action factors for splits, bonus, rights, dividends.
- Free-float market cap, shares outstanding (PIT), sector classification. Use NSE's 4-level industry classification as of each date (UNVERIFIED level names; confirm with data section).
- Quarterly standalone and consolidated P&L. Half-yearly balance sheet and cash flow (LODR half-yearly cash-flow requirement UNVERIFIED). Annual report items. All with filing `as_of_ts`.
- Quarterly shareholding pattern: promoter, FPI, MF, insurance, retail, pledged %. Promoter/insider trade disclosures (SEBI PIT). SAST pledge/encumbrance disclosures. Monthly MF scheme portfolios. Bulk/block deals.
- Corporate announcement feed with timestamps: results dates, board-meeting intimations, buybacks, index changes, rating actions.
- Macro: India VIX, 10y G-sec yield, 91d T-bill, USDINR, Brent (INR), NSDL daily FPI equity flows, Nifty 500 breadth.
- Optional/vendor: analyst consensus EPS (FY1/FY2) with history (UNVERIFIED availability).

### 2.2 Accounting conventions
- Use **consolidated** statements when available, else standalone. Store both. Flag a switch from standalone to consolidated and do not compute growth across the switch.
- TTM = sum of the last 4 reported quarters (P&L). Balance-sheet items = latest reported half-year or annual value. Averages use (current + same period last year)/2.
- Remove exceptional/extraordinary items from earnings where tagged (field `pat_excl_exceptional`).
- Negative denominators (book equity <= 0, EBITDA <= 0 for EV/EBITDA): use the yield form (E/P, B/P, EBITDA/EV), which handles negatives monotonically. Do not invert.

### 2.3 Point-in-time and lag rules
- A field becomes usable on the **first trading session that opens after `as_of_ts` + 15 minutes**. Filings disseminated during market hours on day d are usable from day d+1 open for daily-close signals, i.e. in the score computed at close of d+1. This deliberately gives up intraday reaction alpha.
- Fallback when no timestamp exists: quarterly results = quarter end + 60 calendar days. Q4/annual = fiscal year end + 75 days. Shareholding pattern = quarter end + 30 days. MF portfolios = month end + 15 days. Insider/promoter trades = trade date + 5 trading days. These are deliberately later than the regulatory deadlines (LODR 45/60 days for results, 21 days for shareholding; deadlines UNVERIFIED in this research).
- Restatements: keep the first-reported vintage for backtests ("as first reported"). Never overwrite.
- Index membership, F&O eligibility and sector are PIT. Delisted and suspended names stay in history. Their delisting return = last traded price to final settlement if known, else -100% for compulsory delistings and 0% for mergers with a known swap ratio. IIMA used -100% if the last price was < 50% of face value.

### 2.4 Cross-sectional transform pipeline (applied per date, per factor)
1. **Coverage gate:** compute only if >= 70% of the tradable universe has a value. Otherwise the factor is NaN for that date.
2. **Winsorise:** clip at median +/- 5 x 1.4826 x MAD (robust z = 5). Fallback 1st/99th percentile.
3. **Sign:** multiply by the factor's sign so that higher = more attractive.
4. **Rank-gauss:** z = Phi^-1((rank - 0.5)/N_valid).
5. **Neutralise:** OLS residual of z on [sector dummies (NSE sector level; merge sectors with < 8 names into the parent macro-sector), log free-float mcap, beta_252 (vs Nifty 500)]. Non-neutralised versions are kept for diagnostics. Exception: industry momentum (F06) is not sector-neutralised.
6. **Re-standardise** to mean 0, sd 1 across valid names.
7. **Missing:** set to 0 after step 6 and emit `isna_<factor>` (used by ML models only). If a stock is missing > 40% of factors in its group (non-FIN or FIN), exclude it from scoring that date.
8. **FIN group:** steps 2-6 run separately within FIN and non-FIN for accounting factors (within-group z), then the two groups are concatenated. Price-based factors run on the full universe.

---

## 3. Factor library

Notation: P = adjusted close, r = daily simple return, R(a,b) = compounded return from t-a to t-b trading days, sd_n = sample sd over n days, mcap = free-float market cap at t, TTM = trailing four quarters, A = total assets, BE = book equity, NI = PAT excluding exceptionals, CFO = cash flow from operations. "Sign" is the direction of expected return. "FIN" = computed for banks/NBFCs/insurers (Y/N/alt). Lags in Section 2.3 apply everywhere. Status: CORE = enters baseline; CAND = candidate; EVENT = event sleeve.

### 3.1 Price/volume factors

| ID | Name | Formula | Window | Sign | FIN | Status | Basis |
|---|---|---|---|---|---|---|---|
| F01 | MOM_12_1 | R(252,21) | 252d, skip 21 | + | Y | CORE | AJV 2013; IIMA WML |
| F02 | MOM_6_1 | R(126,21) | 126d, skip 21 | + | Y | CORE | NSE Mom index uses 6m and 12m |
| F03 | NMS (NSE-style normalised momentum) | MR_k = R(k,0)/(sd_252(log r) x sqrt(252)) for k = 126, 252. Z_k = cross-sectional z of MR_k (winsorised +/-3). Z = 0.5 Z_126 + 0.5 Z_252. Score = 1+Z if Z >= 0, else 1/(1-Z) | 252d | + | Y | CORE (crowding monitor) | NSE whitepaper says "6m and 12m returns adjusted for volatility". Exact formula UNVERIFIED; confirm in NSE methodology document. Also used to replicate index membership (F41) |
| F04 | RESMOM | Each month regress the stock's monthly excess return on [Nifty 500 excess, SMB, HML] over months t-36..t-1 (no alpha in residual; require 36 obs). RESMOM = sum(eps, t-12..t-2) / sd(eps, t-12..t-2). Daily variant OPTION: 252d regression on Nifty 500 + own sector index, residual sum over t-252..t-21 / residual sd | 36m | + | Y | CORE | Blitz, Huij, Martens 2011. SMB/HML built in-house to IIMA spec |
| F05 | HIGH52 | P_t / max(P over t-251..t) | 252d | + | Y | CORE | George and Hwang 2004 |
| F06 | INDMOM | Mcap-weighted R(126,21) of the stock's NSE sector (excluding the stock) | 126d | + | Y | CAND | Moskowitz-Grinblatt (not opened) |
| F07 | FIP (frog-in-the-pan) | sign(R(252,21)) x (pct_neg_days - pct_pos_days) over t-252..t-21 | 252d | + (higher = smoother trend) | Y | CAND | Da, Gurun, Warachka (not opened, UNVERIFIED) |
| F08 | STR_1M | -R(21,0), residualised vs sector | 21d | + | Y | CAND (fast sleeve) | Chui et al. 2023: reversal in illiquid names |
| F09 | STR_1W | -R(5,0) minus sector R(5,0) | 5d | + | Y | CAND (fast sleeve; liquid names only) | Physical-momentum paper: daily horizon contrarian (Tripurana and Devulapally 2023) |
| F10 | VOL_252 | sd_252(r) x sqrt(252) | 252d | - | Y | CORE | AJVV 2014; NSE Low Vol definition (1y daily sd) |
| F11 | BETA_BAB | Frazzini-Pedersen: beta = rho_5y(3-day overlapping log returns vs Nifty 500) x sd_1y(stock)/sd_1y(mkt). Shrunk beta = 0.6 beta + 0.4 x 1 | rho 750d, sd 252d | - | Y | CORE | AJVV 2014; Joshipura 2017 |
| F12 | IVOL_63 | sd of residuals of daily r on [Nifty 500, sector index] over 63d | 63d | - | Y | CORE | AJVV 2014 (vol quintile alphas) |
| F13 | MAX5 | Mean of the 5 highest daily returns in the last 21d | 21d | - | Y | CAND | Bali-Cakici-Whitelaw (not opened) |
| F14 | JALPHA_252 | Jensen alpha: mean(r_i - rf) - beta x mean(r_m - rf), daily over 252d, m = Nifty 50, rf = 3m MIBOR/T-bill. Annualise | 252d | + | Y | CORE | NSE Alpha definition |
| F15 | AMIHUD | log(mean over 63d of abs(r_d)/traded_value_d (INR cr)) | 63d | + (premium) | Y | CAND; mainly a conditioner | GKX: liquidity is a top predictor |
| F16 | TURN_ABN | log(ADV_21 / ADV_252) | 252d | - (attention reversal; UNVERIFIED in India) | Y | CAND | none opened |
| F17 | DELIV_ABN | D = mean delivery % over 5d; DELIV_ABN = (D - median_252(delivery %)) / MAD_252. Interaction feature DELIV_X_RET = DELIV_ABN x sign(R(5,0)) | 252d | + (UNVERIFIED) | Y | CAND | India-specific; evidence UNVERIFIED |
| F18 | SEAS_SM | Mean return in the same calendar month over the previous 10 years (minimum 5) | 10y | + | Y | CAND | Heston-Sadka (not opened). India November effect (Harshita et al. 2018) |

### 3.2 Fundamental factors (non-financial companies)

| ID | Name | Formula | Update | Sign | FIN | Status | Basis |
|---|---|---|---|---|---|---|---|
| F19 | EP | NI_TTM / mcap | quarterly | + | alt (F37) | CORE | Value significant in India (Singh et al.); NSE Value uses P/E |
| F20 | BP | BE_latest / mcap | half-yearly | + | Y (as P/B input to F38) | CORE | HML (IIMA, AJV) |
| F21 | CFP | CFO_TTM (or latest 2 half-years) / mcap | half-yearly | + | N | CORE | Value composite |
| F22 | EBITDA_EV | EBITDA_TTM / (mcap + total debt + minority interest - cash and liquid investments) | quarterly | + | N | CORE | Standard (UNVERIFIED for India specifically) |
| F23 | DY | Dividends per share paid, trailing 12m / P | event | + | Y | CAND | NSE Value uses dividend yield |
| F24 | VALUE_COMP | Equal-weight mean of z(F19, F20, F21, F22) after Section 2.4 | - | + | - | CORE (as composite) | - |
| F25 | GPA | (Revenue - COGS)_TTM / A_avg. COGS = materials consumed + purchases of stock-in-trade + change in inventories | quarterly/half-year | + | N | CORE | Novy-Marx (not opened); QMJ profitability (Jacob et al.) |
| F26 | ROE | NI_TTM / BE_avg; BE <= 0 gives NaN | quarterly | + | Y | CORE | NSE Quality uses ROE |
| F27 | CFOA | CFO_TTM / A_avg | half-yearly | + | N | CORE | QMJ |
| F28 | GMAR | (Revenue - COGS)/Revenue, TTM | quarterly | + | N | CAND | QMJ |
| F29 | LEV | -(total debt / BE). BE <= 0 gives the worst rank | half-yearly | + | N | CORE | NSE Quality uses low D/E |
| F30 | EVOL | -sd of YoY quarterly NI growth (NI_q - NI_{q-4})/abs(mean(NI)) over 12 quarters | quarterly | + | Y | CORE | NSE Quality uses PAT stability; QMJ safety |
| F31 | PAYOUT | (dividends + buybacks - equity issuance)_TTM / NI_TTM, clipped to [-1, 2] | annual | + | Y | CAND | Jacob et al.: payout drives Indian QMJ |
| F32 | QMJ_LITE | mean of z(profitability: F25, F26, F27, -F34), z(safety: -F11, F29, F30), z(growth: 3y change in GPA and ROE), z(payout: F31, -F35) | - | + | alt (F39) | CORE (as composite) | Asness et al. as adapted by Jacob, Pradeep, Varma 2022 |
| F33 | AG | -(A_t / A_{t-1y} - 1) | half-yearly | + | N | CAND | CMA redundant in India given RMW (Singh et al.) |
| F34 | ACC | (NI - CFO)_TTM / A_avg | half-yearly | - | N | CAND (inside QMJ) | Sloan (not opened) |
| F35 | NET_ISS | log(shares_t / shares_{t-252}) after split/bonus adjustment | daily (PIT shares) | - | Y | CORE | Payout leg of QMJ |
| F36 | PIOTROSKI | 9 binary signals (ROA>0, CFO>0, dROA>0, CFO>NI, dLEV<0, dCurrentRatio>0, no issuance, dGM>0, dAssetTurnover>0) on annual data | annual | + | N | CAND | (not opened) |

### 3.3 Financials (FIN group: banks, NBFCs, HFCs, insurers)

Rationale: interest expense is operating cost, there is no meaningful COGS/EBITDA, leverage is the business model, and CFO is dominated by lending flows. Rules:
- Set F21, F22, F25, F27, F28, F29, F33, F34, F36 to NaN for FIN.
- **F37 FIN_EP** = NI_TTM / mcap.
- **F38 FIN_PB_RESID** = residual of the cross-sectional regression of log(P/B) on ROE_TTM within FIN (and a bank/NBFC dummy). Sign: negative residual = cheap = +.
- **F39 FIN_QUALITY** = mean z of: ROA_TTM (+), ROE (+), -GNPA ratio, -change in GNPA ratio over 4 quarters, provision coverage ratio (+), cost-to-income (-), CASA ratio (banks only; +), -sd of quarterly ROA over 12 quarters, CRAR/Tier-1 (+), loan growth (moderate is best: use -abs(z(loan growth))). Banks and NBFCs are z-scored separately, then pooled. Fields come from quarterly results/investor presentations. Coverage gate 70% within FIN, else drop the field.
- Insurers: only price-based factors plus EP and PB_RESID (OPEN: add embedded value/VNB margin if the vendor provides them).

### 3.4 Earnings, ownership and flow factors

| ID | Name | Formula | Decay | Sign | Status | Basis |
|---|---|---|---|---|---|---|
| F40 | SUE | (EPS_q - EPS_{q-4}) / sd(EPS_j - EPS_{j-4}, last 8 quarters, min 6). Fallback (EPS_q - EPS_{q-4}) / P_{-6} (Harshita et al. scaling). Value held for 63 trading days after the announcement, then NaN | linear decay to 0 at 63d: value x (1 - age/63) | + | CORE | Harshita et al. 2018; Krishnan-Rangan 2016 |
| F41 | EAR | Sum over days -1..+1 of (r_i - r_Nifty500). For filings after hours day 0 is the next session | 63d decay as above | + | CORE | Krishnan-Rangan: UE correlates with announcement return |
| F42 | REV_FY1 | (consensus FY1 EPS_t - FY1 EPS_{t-63}) / P_t, require >= 3 analysts | daily | + | CAND (vendor UNVERIFIED) | No India evidence opened |
| F43 | INSIDER_NET | Sum over 126d of (promoter + designated-person open-market buys - sells, INR) / mcap. Exclude pledge invocations, inter-se transfers, ESOP exercise and gifts | 126d window | + (sells are the stronger signal) | CORE | Krishnan-Rangan 2016 |
| F44 | PROM_DELTA | Promoter holding % at the latest quarter minus 4 quarters earlier | quarterly | + | CAND | UNVERIFIED |
| F45 | PLEDGE | Pledged/encumbered % of promoter holding (level) and the 1-quarter change | quarterly + SAST events | - | Filter + CAND | NSE Mom index excludes pledge > 20%; evidence mixed |
| F46 | FPI_DELTA | FPI holding % change QoQ (shareholding pattern) | quarterly | + | CAND | Anshuman et al. (stock-level daily; quarterly version UNVERIFIED) |
| F47 | MF_DELTA | Change in aggregate MF shares held / shares outstanding (monthly portfolios), plus breadth = change in the number of schemes holding | monthly | + | CAND | UNVERIFIED |
| F48 | IDX_PROB | Model probability of addition (+) or deletion (-) at the next Nifty 50 / Next 50 / Nifty200 Momentum 30 / MSCI India review, from methodology replication | event | +/- | EVENT | Kumar; Business Standard flows |

**Hard filters (not alpha):** pledge > 20% of promoter holding gives AVOID-only (never BUY), mirroring NSE. ASM/GSM stage or circuit-hit ratio >= 20% gives exclusion. Auditor resignation or qualified opinion in the last 2 quarters gives AVOID-only (UNVERIFIED as alpha; governance risk control).

### 3.5 Technical feature block for ML (Alpha158-style)

ML members also receive a Qlib Alpha158-style daily block computed from OHLCV. Examples: KMID = (C-O)/O, KLEN = (H-L)/O, KUP, KLOW; ROC_d = C_{t-d}/C_t; MA_d = mean(C, d)/C; STD_d = sd(C, d)/C; BETA_d = slope of C on time over d / C; RSQR_d; RESI_d; MAX_d, MIN_d; QTLU_d, QTLD_d (80/20 quantiles / C); RSV_d; IMAX_d, IMIN_d (days since max/min); CORR_d (C, log V); CORD_d; CNTP/CNTN/CNTD; SUMP/SUMN/SUMD; VMA_d, VSTD_d, WVMA_d; VSUMP/VSUMN, for d in {5, 10, 20, 30, 60}. Exact definitions should be copied from Qlib `Alpha158` handler source code (not opened in this research; verify). Add India-specific raw features: delivery %, F&O OI change (F&O names), circuit-hit flag, and isna flags. All are rank-gaussed per date. They are not sector-neutralised as inputs; the final prediction is partially neutralised (Section 4.6).

---

## 4. Signal combination pipeline

### 4.1 Theory and planning numbers
- Fundamental law (Grinold-Kahn, generalised by Clarke, de Silva, Thorley 2002): IR = TC x IC x sqrt(BR). TC for constrained managers is typically 0.3-0.8. It falls for long-only portfolios as tracking error rises.
- Breadth is **not** N x 12. Correlated bets and overlapping horizons reduce it. Planning value: effective independent bets per month N_eff ~ 60-100 for a 500-600 name universe after sector/size neutralisation (UNVERIFIED; measure as N_eff = (sum lambda)^2 / sum lambda^2 of the eigenvalues of the residual return correlation matrix).
- Example: IC 0.05, N_eff 80, 12 rebalances, TC 0.45 gives IR = 0.45 x 0.05 x sqrt(960) = 0.70 gross. After costs expect 0.4-0.6 long-only. The engine must print this decomposition in every backtest report.
- Grinold alpha mapping: alpha_i = IC x sigma_resid,i x z_i (Section 6).

### 4.2 Target definition
- y_h(i,t) = residual return from close(t+1) to close(t+1+h), h in {5, 21, 63}. Residual = r_i - beta_i x r_Nifty500 - (r_sector - beta_sector x r_Nifty500), with betas from F11 (no look-ahead). When the risk section's factor model is available, switch to the model's specific return (OPTION, preferred).
- Train on the cross-sectional rank-gauss of y_h (robust to fat tails). Also store raw y_h for calibration and expected-return mapping.
- Overlapping labels: use sample weights of 1/(number of overlapping labels), per Lopez de Prado uniqueness weighting (not opened), or subsample every h days. For h = 21, train on month-end dates plus 3 intra-month offsets, each with weight 1/4.

### 4.3 Stage A - single-factor validation (runs nightly, feeds weights)
For each factor k and horizon h, on the tradable universe:
- Daily Spearman rank IC_k,t between the neutralised factor and y_h. Report mean, sd, ICIR = mean/sd x sqrt(periods per year adjusted for overlap), Newey-West t-stat (lags = h).
- Decile spread returns, equal- and cap-weighted (caps winsorised at the 80th percentile, JKP convention), turnover, and the IC decay curve at lags 1, 5, 21, 63, 126.
- Sub-period stability (2008-12, 2013-17, 2018-22, 2023-now), by size tercile, and by regime (Section 7).
- A factor is "live" if: full-sample NW t >= 3.0 (Harvey-Liu-Zhu hurdle, as cited by Jacob et al.), the post-2018 IC has the same sign with t >= 1.5, and decile monotonicity Spearman >= 0.7.

### 4.4 Stage B - linear baseline (production default)
1. Prior IC by family, monthly horizon (Section 8): momentum 0.03, quality 0.025, low-risk 0.025, value 0.02, SUE/EAR 0.025, insider 0.015, others 0.01.
2. Empirical-Bayes shrinkage (JKP form): IC_post = IC_prior + kappa x (IC_hat - IC_prior), with kappa = 1/(1 + s^2/(T x tau^2)). s^2 = time-series variance of monthly IC. T = months of history. tau^2 = cross-factor variance of mean IC within the family (floor 0.01^2). IC_hat is an EWMA with a 36-month half-life over an expanding window.
3. Weights: w = Sigma_IC^-1 x IC_post (Qian-style max-ICIR). Sigma_IC = Ledoit-Wolf shrunk covariance of monthly factor IC series. Constrain each family to sum to <= 35% of gross weight and each factor to <= 15%. Set negative weights to 0 for CORE factors whose prior sign is strong (momentum, quality, BAB, value, SUE).
4. Composite = sum_k w_k z_k, then re-rank-gauss.
5. Parallel ridge model: pooled cross-sectional regression of rank-gauss y_21 on all neutralised factors, alpha tuned on purged validation (grid 1e-2..1e3). It is a check on step 3; production uses the average of steps 3 and 5.
6. Refit monthly; weight changes are smoothed with w_t = 0.8 w_{t-1} + 0.2 w_new.

### 4.5 Stage C - ML members
Data: (date, stock) panel of the ~48 factors + ~158 technical features + isna flags. About 600 stocks x 18 years x ~250 days, subsampled as in 4.2.

**C1. LightGBM regression** (Qlib Alpha158 benchmark: IC 0.0475 vs linear 0.0393 on CSI300; DoubleEnsemble 0.0544):
- objective = l2 on rank-gauss y_21; num_leaves 31; max_depth 6; learning_rate 0.02; n_estimators <= 3000 with early stopping (200 rounds) on the validation-fold mean daily rank IC (custom eval); min_data_in_leaf 500; feature_fraction 0.6; bagging_fraction 0.7, bagging_freq 1; lambda_l2 10; monotone constraints +1 on MOM_12_1, RESMOM, QMJ_LITE, SUE, -BETA (OPTION; test both ways).
- Training window: expanding, minimum 7 years; validation = the last 24 months before the embargo; retrain monthly.

**C2. LightGBM LambdaRank** (learning-to-rank; Poh et al. 2021 report roughly 3x Sharpe vs sorting regression outputs for cross-sectional momentum, not India):
- query group = date; relevance = quintile of y_21 (0..4); lambdarank_truncation_level = 60 (focus on tails, both via separate long and short models: model L ranks quintile 4 high, model S ranks quintile 0 high); eval = NDCG@50. Same hyperparameter ranges.

**C3. MLP ensemble** (GKX: NNs with 2-3 layers best in the US; Cakici-Zaremba: FFN2/FFN3 best globally):
- architecture 3 layers [64, 32, 16], SiLU, batch-norm, dropout 0.2, L1 1e-5 on the first layer, Adam lr 1e-3, batch = 1 date, IC-based loss (negative Pearson correlation per date) or MSE; early stopping on validation rank IC; 10 seeds averaged.
- Note: on Alpha158/CSI300, MLP and Transformers underperformed GBDT (MLP IC 0.036, Transformer 0.027). Expect the MLP to be a diversifier, not the best member.

**Out of scope for v1:** sequence models (GRU/LSTM/TRA). In Qlib they help mainly on Alpha360 raw sequences (TRA IC 0.050) at much higher complexity. Revisit after v1 has 12 months of live data. "Virtue of complexity" (Kelly, Malamud, Zhou 2024) argues heavily parameterised, ridge-shrunk models can beat simple ones. With ~600 names we only pursue this via random-feature ridge as an experimental member (OPTION C4).

### 4.6 Stage D - ensemble, neutralisation, decay
1. Each member's prediction is rank-gaussed per date.
2. **Member filter:** drop a member for the next month if its trailing 24-month validation rank IC < 50% of the median member's (diversified-ensemble rule from Li 2026: IC filter, equal weights, family diversity matters more than member count; gains flatten around 20-30 members).
3. **Blend:** equal weight across families (linear, GBDT-reg, GBDT-rank, MLP). Within each family, average the seeds/variants.
4. **Partial neutralisation:** p' = p - lambda X (X'X)^-1 X' p, with X = [sector dummies, log mcap, beta, MOM_12_1, VOL_252, BP]. lambda_sector = 1.0, lambda_style = 0.5. Purpose: keep exposure to crowded styles bounded. Re-rank-gauss.
5. **Horizon blend:** score = 0.2 p'_5 + 0.6 p'_21 + 0.2 p'_63 (initial). Re-estimate weights yearly from realised IC at the 21d holding horizon, shrink 50% toward the initial weights.
6. **Signal smoothing:** score_t = EWMA(score, half-life 5 trading days) for the 21d book. This reduces turnover; the cost trade-off is tuned with the portfolio section.
7. **Crowding guard:** compute the overlap of our top-decile with the projected next Nifty200 Momentum 30 basket (F03 replication). In the 15 trading days before an NSE momentum rebalance, cap the contribution of momentum features so that the projected-index names' scores are not above the 90th percentile purely from momentum. Rationale: about INR 16,000 crore of passive trades and 27 names with flow > 1-day ADV at the Dec 2025 rebalance.

### 4.7 What works for a ~500-700 stock universe (guidance)
- Per-date cross-sections are small. Use pooled panels, strong regularisation (min_data_in_leaf >= 500), rank targets and few deep interactions (depth <= 6).
- Prefer composite fundamental features (VALUE_COMP, QMJ_LITE) over dozens of raw ratios. This reduces noise splits.
- Shrink everything toward priors. A 2-3% IC improvement in-sample is noise at this breadth: an IC standard error of about 1/sqrt(N) ≈ 0.04 per date averages to about 0.005 over 60 independent months.
- Expect ML gains of +10-25% in IC over a well-built linear composite (Qlib: 0.039 linear to 0.048-0.054 GBDT; DEE 0.053 to 0.060). Do not expect a doubling.

---

## 5. Calibration and labels

### 5.1 Probabilities
- Classes per date: top/mid/bottom tercile of realised 21d residual return within the tradable universe. Base rate is 1/3 each by construction.
- Calibration map g: score maps to P(top) and P(bottom). Two separate monotone fits (P(top) increasing, P(bottom) decreasing), with P(mid) = 1 - P(top) - P(bottom), floored at 0.05.
- Fit isotonic regression on OOS predictions from the trailing 60 months (about 36,000 independent observations after 21d subsampling). Use Platt (logistic on the score) when the fit has < 5,000 points, e.g. new models or event sleeves (Niculescu-Mizil and Caruana 2005 examine both methods). Refit monthly. Interpolate linearly between isotonic steps, and smooth with a 0.05-wide score kernel to avoid steps.
- **Regime-aware calibration** (OPTION, Section 7 rules apply): fit separate maps per regime only if each regime has >= 15,000 OOS points. Otherwise use a single map.
- Diagnostics: reliability diagram (10 bins), ECE, Brier score and Brier skill vs base rate 1/3, log-loss. Requirements in T16.

### 5.2 Expected-return mapping
- Primary: exp_resid_ret_h(i) = IC_h,post x sigma_resid,i,h x z_i. sigma_resid,i,h = 63d residual vol scaled by sqrt(h). IC_h,post is the shrunk realised IC of the final score at horizon h.
- Cross-check (empirical): bucket OOS scores into 20 quantiles, take the mean realised residual return per bucket, fit isotonic over the bucket means, and shrink toward 0 with kappa from Section 4.4. If the empirical map and the Grinold map differ by > 50% for the top or bottom ventile in 3 consecutive months, raise an alert.
- Cap |exp_resid_ret_21| at 3 x IC x sigma (z capped at +/-3).

### 5.3 BUY/HOLD/AVOID labels (21d horizon)
- **BUY** if P(top) >= 0.42, P(bottom) <= 0.26, exp_resid_ret_21 > round-trip cost estimate (from the cost section) x 1.5, and no hard filter applies.
- **AVOID** if P(bottom) >= 0.42 and P(top) <= 0.26, or a hard filter applies.
- **HOLD** otherwise.
- Thresholds are tuned once on 2010-2018 data so that BUY ≈ 15% and AVOID ≈ 15% of names on average, then frozen. Report the realised hit rate (P(top | BUY)). Realistic target 0.40-0.45 vs base 0.333 (UNVERIFIED for India; to be measured).
- confidence = max(P(top), P(bottom)) - 1/3, displayed as Low (< 0.06) / Med (0.06-0.12) / High (> 0.12).
- The UI must show the base rate next to every probability.

---

## 6. Event-driven alpha sleeve

### 6.1 Methodology (engine: `event_study(events, model, windows)`)
- **Event date** = first session in which the information is tradable (Section 2.3). Day 0 for after-hours filings is the next session.
- **Normal return models:** (a) market model on Nifty 500 TRI, estimation window [-250, -30], minimum 120 valid days; (b) market-adjusted (r_i - r_m); (c) size-sector matched portfolio (default for horizons > 20d). Thin or new stocks fall back to (b).
- **Short-window statistics:** AR_t, CAR[t1,t2]. Tests: Patell standardised-residual test; BMP (Boehmer-Musumeci-Poulsen 1991) standardised cross-sectional test, robust to event-induced variance; Kolari-Pynnonen (2010) adjusted BMP for cross-sectional correlation when events cluster on the same date (results season, index rebalances); Corrado rank test; generalised sign test. Report all; the decision uses adjusted-BMP and rank.
- **Long-horizon statistics:** BHAR vs size/BM/momentum-matched benchmark portfolios, using skewness-adjusted bootstrap t (Lyon-Barber-Tsai; not opened). Also calendar-time portfolio alpha (FF3 + WML, Indian factors) with monthly rebalancing. Use the calendar-time result for go/no-go, because BHAR inference is unreliable under event clustering (illustrated by the buyback study: BHAR, calendar-time and IRATS disagree).
- **Trading translation:** an event alpha becomes a factor with value = signed event strength x decay(age), where decay is the empirical CAR shape (fit as exponential, half-life estimated). It enters Section 4 as a feature (F40, F41, F43, F48). A standalone event book is OPTION v2.

### 6.2 Indian event catalogue

| Event | Evidence | Window | Use |
|---|---|---|---|
| Quarterly results (SUE/EAR) | 4.8%-7.3% top-bottom drift over +2..+64 days (2002-2017; 2008-2014). Decaying after 2008 | +2..+64 | CORE F40/F41 |
| Promoter/insider trades | 12m buy-minus-sell CAR 8.22%. Sells are informative. Insiders trade post-announcement in the direction of the surprise | +5..+252 | CORE F43 |
| Index inclusion/deletion (Nifty 50) | +1.47% on the effective day, -1.53% reversal by ED+9. Deletions mirror. No significant announcement-day effect (1996-2003 sample; needs re-test on 2010+) | AD..ED+10 | EVENT F48: provide liquidity at ED, fade by ED+9. Re-estimate |
| Nifty200 Momentum 30 / factor-index rebalances | Very large passive flows vs ADV. Announced ~3 weeks ahead (11 Dec to 30 Dec 2025). Return pattern UNVERIFIED | AD..ED+20 | EVENT: measure. Also a crowding guard (4.6.7) |
| MSCI/FTSE India reviews | UNVERIFIED (no source opened) | AD..ED+10 | Research |
| F&O inclusion/exclusion | UNVERIFIED | AD..ED+20 | Research |
| Buybacks (open market and tender) | No long-run anomaly after FF adjustment | - | Do not trade |
| Promoter pledge creation/invocation | Mixed reaction; invocation risk UNVERIFIED | -5..+60 | Risk filter |
| Bulk/block deals, QIPs, rating changes, ASM/GSM entry, auditor resignation | UNVERIFIED | various | Research backlog, ranked by data availability |

---

## 7. Macro regime model

### 7.1 Inputs (weekly, Friday close; all PIT, no revisions)
x1 = Nifty 500 TRI 4-week log return; x2 = log 13-week realised vol of Nifty 500; x3 = India VIX level; x4 = 13-week change in the 10y G-sec yield; x5 = 13-week log change in USDINR; x6 = 13-week log change in Brent in INR; x7 = 4-week sum of NSDL FPI net equity flows / Nifty 500 mcap; x8 = % of Nifty 500 above the 200-day MA.

### 7.2 Model
- **HMM:** 3-state Gaussian HMM, full covariance, on [x1, x2, x3] only. Kept small because Indian samples since 2008 contain only ~2-3 genuine bear episodes. Wasim and Bandi (2011) found 2 regimes with an MS(2)-AR(2) model, with bear phases aligned to global crises. Expanding-window fit from 2006, refit quarterly, 20 random restarts, states ordered by mean x2 (calm / normal / stress). Use **filtered** P(state | data to t) only; smoothed probabilities are forbidden in backtests.
- **Rules overlay** (transparent, used if the HMM is unstable):
  - STRESS = VIX > trailing 3y 80th percentile AND Nifty 500 < its 200-day MA.
  - REBOUND = STRESS within the last 8 weeks AND x1 > +5%.
  - RISK_ON = VIX < 3y median AND x8 > 60%.
- **Macro-pressure index** (diagnostic, not a regime): mean of z(x4), z(x5), z(x6), -z(x7) over trailing 5y. Report it; it is not used in signals until tested.

### 7.3 How regimes may be used
1. **Momentum crash guard** (Daniel and Moskowitz: crashes cluster in panic states after market declines with high vol, often at rebounds; a dynamic strategy forecasting momentum mean/variance roughly doubles Sharpe). Momentum family weight multiplier m = min(1, sigma_target / sigma_hat_mom), where sigma_hat_mom = 126d realised vol of our own long-short momentum factor return, and sigma_target = its full-sample median. Additionally, m = m x 0.5 in REBOUND.
2. **Gross exposure guidance** to the portfolio section: P(stress) > 0.6 gives the suggested net beta and gross target (owned there).
3. **Conditioning features in GBDT** (OPTION): P(stress) and the rules flags as features. Accept only if ablation shows an OOS rank-IC improvement with a paired-bootstrap t >= 2.

**Anti-overfitting rules:** at most 3 states; at most 2 regime-dependent parameters per factor family; each regime needs >= 24 months of training history before regime-specific estimates are allowed; all regime choices are fixed on pre-2018 data and evaluated on 2018+; report unconditional vs conditional side by side.

---

## 8. Priors for realistic performance

| Quantity | Prior (planning) | Basis |
|---|---|---|
| Single-factor monthly rank IC, neutralised, liquid India universe | 0.01-0.04 (momentum/low-risk top end) | Global ML and Qlib benchmarks; India factor premia. India IC magnitude UNVERIFIED |
| Composite linear monthly rank IC | 0.04-0.06 | Qlib linear Alpha158 0.039 (daily, CSI300) |
| Best ML/ensemble rank IC | 0.05-0.07 | Qlib LightGBM 0.0485 / DoubleEnsemble 0.052; DEE 0.060 (CSI300) |
| ICIR (annualised, monthly IC) | 1.0-2.0 | Qlib daily ICIR 0.3-0.43 x sqrt(250/21) ≈ 1.0-1.5 |
| Long-only top-quintile active return vs Nifty 500, before costs | 3-7% p.a. | Factor indices: Mom30 +4.1% p.a. since 2005; Alpha Low-Vol 30 +5.8% vs Nifty 100; QMJ long-only 0.69%/m alpha (haircut 1/3-1/2) |
| Long-only active IR after costs | 0.4-0.7 | Fundamental law with TC ~0.45 |
| Long-short (F&O names via stock futures) Sharpe after costs | 0.6-1.2 | Cakici-Zaremba FFN2 Sharpe 1.57 equal-weighted, pre-cost, haircut for value-weighting/costs/decay |
| Worst factor drawdowns to expect | Momentum -40 to -65%, value -50 to -66% (long-short) | IIMA library drawdowns |
| Literature decay haircut | Multiply in-sample alpha by 0.67 (0.5 for momentum) | JKP: 0.45 to 0.31 %/m; crowding evidence |
| SUE drift top-bottom (+2..+64) | 2-4% gross today | 5.7% pre-2008 to 4.2% post-2008, still decaying |

Any backtest beyond the top of these ranges triggers the leakage checklist (T1-T5) before it is shown to anyone.

---

## 9. Acceptance tests (must pass before production)

**Data / PIT**
- T1 Shift test: shifting all fundamental/ownership inputs one extra day later changes the composite IC by < 10% relative. A larger drop implies leakage around filing time.
- T2 Future-date audit: no feature row uses a record with `as_of_ts` > feature timestamp. A unit test over the full history must find zero violations.
- T3 Survivorship: delisted names exist in history. The universe count by year matches PIT Nifty 500 membership (+/- 2%).
- T4 Corporate actions: no |daily return| > 50% without a matching corporate action or a flagged genuine move. Bonus and split events are reproduced from at least 20 hand-checked cases.
- T5 Label skip: setting features to the label (as a deliberately leaky debug feature) gives IC ≈ 1. Removing the skip day measurably raises IC on STR features. This confirms the skip logic is active.

**Replication**
- T6 Rebuild SMB/HML/WML per the IIMA methodology (September formation, top 10% = Big, 30/40/30 B/M, 12-1 momentum, monthly; value-weighted). Monthly correlation with the IIMA library series 1994-2023 >= 0.85 for HML/WML and >= 0.80 for SMB.
- T7 NSE momentum replication: at each semi-annual rebalance since 2016, F03 top-30 (with NSE eligibility filters) overlaps >= 80% with actual Nifty200 Momentum 30 constituents. Failure blocks F48 and the crowding guard, not the core alpha.
- T8 BAB: Indian BAB 1998-2013 shows a positive 4-factor alpha with t >= 2 (AJVV reported 1.08%/m).
- T9 PEAD: the SUE top-minus-bottom decile excess BHAR over +2..+64 is positive with t >= 2 for 2008-2017 (Harshita et al.: 4.2%).
- T10 QMJ_LITE long-short has a positive 4-factor alpha with t >= 2 over the full sample.

**Signal quality**
- T11 Each CORE factor meets the "live" criteria in 4.3, or is demoted with a logged reason.
- T12 Composite (linear) rank IC at 21d: full-sample mean >= 0.035 with NW t >= 4; post-2018 mean >= 0.025.
- T13 Monotonicity: decile mean residual returns have Spearman >= 0.8 vs decile rank; top-minus-bottom > 0 in >= 60% of months.
- T14 ML promotion: an ML member enters the blend only if its OOS net-of-cost IR (simulated through the portfolio section's optimiser) beats the linear baseline by >= 0.1 over 2018+ with a paired-bootstrap p < 0.1, and CSCV PBO < 0.2 across the hyperparameter grid.
- T15 Deflated Sharpe ratio > 0.95 given the logged number of trials (all configurations tried must be logged in the experiment registry).
- T16 Calibration: OOS ECE <= 0.03 for P(top) and P(bottom). Brier skill vs base rate > 0. BUY hit rate > 0.38 over 2018+.
- T17 Turnover/costs: the 21d book's monthly one-way turnover is reported. The net IC (IC minus the cost drag in IC units) stays positive.
- T18 Regime: conditional variants must beat unconditional OOS (t >= 2) or be disabled. Filtered vs smoothed: the backtest uses filtered only, and a unit test asserts this.
- T19 Stability: no single year contributes > 35% of cumulative composite long-short P&L. Results hold in each size tercile with the same sign.
- T20 Live monitor: rolling 12-month live rank IC < 0 for 6 consecutive months, or < 50% of backtest IC for 12 months, triggers review. Factor-level IC dashboards update daily.

---

## 10. Open questions

1. **Data vendor coverage and PIT quality** (CMIE Prowess vs others) for quarterly consolidated data, shareholding, pledges and timestamps. Determines whether F22/F25/F27 are quarterly or half-yearly.
2. **Analyst consensus history:** is a PIT I/B/E/S-like India feed affordable? If not, drop F42.
3. **Stock-level daily FII trade data** (as used by Anshuman et al.) does not appear to be public. Confirm; otherwise F46 stays quarterly.
4. **Delivery %:** does it add incremental IC beyond turnover/reversal? Needs our own study. No credible Indian paper was found.
5. **Shorting:** the long-short sleeve is limited to ~200 F&O stocks via single-stock futures (SLB is illiquid). This changes which factors are monetisable: the short legs of low-vol and quality may sit outside F&O. Coordinate with the portfolio section.
6. **Residual momentum India test:** the factor regression needs SMB/HML. Use in-house factors (T6), or the IIMA monthly series with their lag.
7. **Momentum crowding quantification:** total AUM tracking the Indian momentum indices is not known from the sources opened. Obtain it from AMFI/AMC factsheets to size the crowding guard.
8. **SME/IPO names:** recent IPOs (< 1 year of listing) are excluded from momentum by D1. Decide whether an IPO-specific sleeve is in scope (not researched here).
9. **India-specific ML evidence:** an SSRN paper "Empirical Asset Pricing via Machine Learning: Evidence from Indian Equity Markets" (Sharma) appeared in search, but the page failed to load. Its results are UNVERIFIED. Obtain and review before finalising Section 8 priors.
10. **Exact NSE NMS formula** and current Nifty200 Momentum 30 eligibility rules: confirm against the official methodology document (the 2026 whitepaper does not give the formula).

---

## Sources (pages actually opened)

- Agarwalla, Jacob, Varma (2013), "Four factor model in Indian equities market", IIMA WP: https://web.iima.ac.in/~iffm/legacy/four-factors-India-90s-onwards-IIM-WP-Version-original-Sep13.pdf
- IIMA Indian Fama-French-Momentum data library: https://web.iima.ac.in/~iffm/Indian-Fama-French-Momentum/
- IIMA library drawdowns page: https://web.iima.ac.in/~iffm/Indian-Fama-French-Momentum/drawdown.php
- Agarwalla, Jacob, Varma, Vasudevan (2014), "Betting Against Beta in the Indian Market", IIMA WP: https://iima.ac.in/sites/default/files/rnpfiles/5848695332014-07-01.pdf
- Jacob, Pradeep, Varma (2022), "Performance of quality factor in Indian Equity Market", IIMA WP (abstract): https://ideas.repec.org/p/iim/iimawp/14687.html
- Agarwalla, Jacob, Vasudevan, "Market overreaction to poor long-run performance? A case of repurchase firms in India", IIMA: https://iima.ac.in/sites/default/files/rnpfiles/19823076152015-02-01.pdf
- NSE Indices, Momentum strategy whitepaper 2026: https://www.niftyindices.com/docs/default-source/indices/nifty200-momentum-30/momentum-strategy-whitepaper_2026.pdf
- NSE Indices, Index Dashboard Oct 2026: https://niftyindices.com/Index_Dashboard/Index_Dashboard_OCT2026.pdf
- NSE, NIFTY Multi-Factor Indices whitepaper: https://archives.nseindia.com/content/indices/NIFTY_Multi-Factor_Indices_whitepaper.pdf
- NSE Indices, Nifty Alpha Low-Volatility 30 whitepaper 2020: https://www.niftyindices.com/docs/default-source/indices/nifty-alpha-low-volatility-30/nifty-alpha-low-volatility-30-whitepaper_2020.pdf
- Business Standard (Dec 2025), Nifty200 Momentum30 rebalance flows: https://www.business-standard.com/amp/markets/news/nifty200-momentum30-a-flip-of-index-switch-jolts-16k-cr-across-the-grid-125121400388_1.html
- Value Research, momentum index changes: https://www.valueresearchonline.com/stories/225617/two-thirds-momentum-index-changes-just-one-day/
- HDFC MF, Nifty200 Momentum 30 June 2026 review: https://www.hdfcfund.com/learn/macros-markets-more/index-insider/nifty200-momentum-30-index-june-2026-portfolio-review-capitalizing-ongoing-market-trends
- Outlook Money, factor investing in 2025: https://www.outlookmoney.com/invest/factor-investing-fell-short-in-2025-can-2026-turn-the-tide
- Factor Investor, Factor Year Report 2025 (summary page; not India-specific): https://factorinvestor.substack.com/p/factor-year-report-2025
- Krishnan and Rangan, insider trading and earnings announcements in India, NSE-IGIDR WP: https://nsearchives.nseindia.com/research/content/NSE-IGIDR-WP4-14-15.pdf and https://nsearchives.nseindia.com/research/content/4.pdf
- Harshita, Singh, Yadav (2018), PEAD in India, Theoretical Economics Letters: https://file.scirp.org/Html/20-1501629_88060.htm
- Harshita, Singh, Yadav (2018), Calendar anomaly in India, JAMR (abstract): https://ideas.repec.org/a/eme/jamrpp/jamr-11-2016-0096.html
- Joshipura and Joshipura (2017), Beta anomaly, NMIMS Management Review: https://management-review.nmims.edu/wp-content/uploads/2017/january/beta-anomaly-and-comparative-analysis-of-beta-arbitrage-strategies-nehal-joshipura-mayank-joshipura.pdf
- Tulsyan (2026), profitability-adjusted volatility in India (record page): https://zenodo.org/records/18154703
- Singh, Singh, Prakash (2022), Testing factor models in India, IJMF (abstract): https://ideas.repec.org/a/eme/ijmfpp/ijmf-05-2021-0245.html
- Chui, Ranganathan, Rohit, Veeraraghavan (2023), Momentum, reversals and liquidity: Indian evidence, PBFJ (abstract): https://ideas.repec.org/a/eee/pacfin/v82y2023ics0927538x23002640.html
- Tripurana and Devulapally (2023), Physical momentum in the Indian stock market, arXiv: https://www.arxiv.org/pdf/2302.13245
- IIMB Management Review, momentum and idiosyncratic volatility (Mar 2022 issue page): https://www.iimb.ac.in/imr/previous-issues/momentum-march-2022.php
- Kumar, Price and volume effects of S&P CNX Nifty index reorganizations, NSE research paper: https://nsearchives.nseindia.com/content/research/comppaper90.pdf
- Ahluwalia, Mishra, Tripathy (2020), index rebalancing in India, JMFM (abstract): https://ideas.repec.org/a/eee/mulfin/v55y2020ics1042444x20300049.html
- Foreign fund flows and stock returns: Evidence from India, Ideas for India: https://www.ideasforindia.in/topics/money-finance/foreign-fund-flows-and-stock-returns-evidence-from-india
- Asija, Marisetty, Rangan, pledging and earnings management, NSE White Paper 3: https://nsearchives.nseindia.com/research/content/nse_nyu/NSE_White_Paper_3.pdf
- Bang, Sonti, Thirumalai, Market reaction to share pledges (ISB research directory): https://www.isb.edu/faculty-and-research/research-directory/market-reaction-to-share-pledges-evidence-from-india
- Wasim and Bandi (2011), Regime shifts in Indian stock market, MPRA (abstract): https://ideas.repec.org/p/pra/mprapa/37174.html
- Gu, Kelly, Xiu, Empirical Asset Pricing via Machine Learning, NBER w25398 (abstract): https://nber.org/papers/w25398
- Cakici and Zaremba (2021), Empirical Asset Pricing via Machine Learning: The Global Edition: https://www.iimb.ac.in/sites/default/files/inline-files/Empirical%20Asset-Pricing-Machine-Learning.pdf
- Kelly, Malamud, Zhou (2024), The Virtue of Complexity in Return Prediction, JF (abstract): https://econpapers.repec.org/RePEc:bla:jfinan:v:79:y:2024:i:1:p:459-503
- Jensen, Kelly, Pedersen, Is There a Replication Crisis in Finance?, NBER w28432: https://nber.org/system/files/working_papers/w28432/w28432.pdf
- Alpha Architect summary of JKP: https://alphaarchitect.com/2024/11/factors-are-global-respectable-and-repeatable/
- Microsoft Qlib benchmarks README (mirror of commit 8676675): https://gh.hhj520.top/microsoft/qlib/blob/867667531dcf7d1f49cb98972ae2256abe790ddf/examples/benchmarks/README.md
- Li (2026), Diversification Across Predictors: Heterogeneous Ensemble Learning, arXiv 2611.12389: https://arxiv.org/pdf/2611.12389
- Du, Walter, Ulrich (2026), Cross-Market Alpha (Alpha191 on S&P 500), arXiv 2601.06499: https://arxiv.org/html/2601.06499
- Poh, Lim, Zohren, Roberts, Building Cross-Sectional Systematic Strategies by Learning to Rank, arXiv 2012.07149: https://arxiv.org/abs/2012.07149
- Blitz, Huij, Martens (2011), Residual momentum (abstract): https://ideas.repec.org/a/eee/empfin/v18y2011i3p506-521.html and full text: https://core.ac.uk/download/18511704.pdf
- George and Hwang (2004) summary, Alpha Architect: https://alphaarchitect.com/?p=13613
- Daniel and Moskowitz, Momentum Crashes, NBER w20439 (abstract): https://www.nber.org/papers/w20439
- Clarke, de Silva, Thorley (2002), Portfolio constraints and the fundamental law (abstract): https://ideas.repec.org/a/taf/ufajxx/v58y2002i5p48-66.html
- Kolari and Pynnonen (2010), Event study testing with cross-sectional correlation (abstract): https://ideas.repec.org/a/oup/rfinst/v23y2010i11p3996-4025.html
- Niculescu-Mizil and Caruana (2005), Predicting good probabilities (abstract): https://mlanthology.org/icml/2005/niculescumizil2005icml-predicting

Referenced but NOT opened (treat specifics as UNVERIFIED): Novy-Marx gross profitability; Asness-Frazzini-Pedersen QMJ original; Frazzini-Pedersen BAB original; Heston-Sadka seasonality; Da-Gurun-Warachka FIP; Bali-Cakici-Whitelaw MAX; Sloan accruals; Piotroski F-score; Moskowitz-Grinblatt industry momentum; Lyon-Barber-Tsai BHAR tests; Patell (1976); Boehmer-Musumeci-Poulsen (1991) original; Lopez de Prado purged CV/uniqueness weights/PBO; Qian IC-covariance weighting; Qlib Alpha158 handler source; SEBI LODR/PIT/SAST regulation texts; Sharma (SSRN 7339440) India ML paper (page failed to load).
