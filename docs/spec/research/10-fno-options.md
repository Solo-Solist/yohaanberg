# 10 - F&O Analytics and Derivatives Strategies (BharatTerminal master spec section)

Status: research draft, 2026-12-08. Owner: fno-options research agent.
Conventions: "VERIFIED" = confirmed on a page opened during this research (see Sources). "SECONDARY" = confirmed only on a broker/news page, not the SEBI/NSE circular. "UNVERIFIED" = from background knowledge or not confirmable; the implementer must check it before relying on it. All money in INR; "Cr" = crore (1e7), "lakh" = 1e5.

---

## 0. Decisions (read this first)

D1. Pricing model. Index options (Nifty, Bank Nifty, FinNifty, Midcap Select, Next 50, Sensex, Bankex) are European and cash-settled. Price them with **Black-76 on the forward F(T) for that expiry**, not Black-Scholes on spot. F(T) is **implied from put-call parity** at the 3-5 strikes nearest ATM (median), because weekly expiries have no listed future and spot plus a dividend estimate is noisier. The listed future is used only as a sanity check for monthly expiries. Stock options are European and physically settled; also price with Black-76 on the parity-implied forward (this absorbs dividends and borrow).

D2. Rates. Discount with the FBIL/NSE MIBOR or 91-day T-bill curve, interpolated to expiry (UNVERIFIED: choose one and freeze it in config; India VIX uses NSE MIBOR of matching tenor - VERIFIED). With a parity-implied forward, the rate affects only discounting, so a 50 bp error changes prices by less than 0.05% for expiries under 3 months.

D3. Time. Use **calendar minutes to 15:30 IST on expiry day / 525,600** (India VIX convention, VERIFIED) as the base clock. For 0-5 DTE, also keep a "variance clock" in which weekends and holidays count as w_hol (estimated from data, start at 0.15 of a trading day; UNVERIFIED parameter). Report both IVs; risk uses the variance clock.

D4. Surface. Per expiry: raw SVI fit with Durrleman butterfly check. Across expiries: SSVI (Gatheral-Jacquier) with power-law phi, calibrated on total variance against log-forward-moneyness. Slices with DTE <= 2 are fit per-slice only (SSVI fits them badly) and excluded from the global SSVI calibration.

D5. Strategy priority (build order): (1) cost-aware cash-futures arbitrage / treasury engine, (2) defined-risk short-premium on Nifty weekly and monthly with VRP and event filters, (3) monthly delta-hedged short straddle on Nifty, (4) equity-book hedging overlay (index futures beta hedge + put spreads/collars), (5) covered calls on held large-cap stocks, (6) research-only: dispersion, 0DTE, OI/PCR/GEX signals. **No naked short options in live trading** until a 3-month paper run plus a stress-test review; every short option position must have a defined max loss or a pre-placed hedge.

D6. Positioning data (PCR, max pain, participant OI, GEX) are **features, not strategies**. Each must beat a null model out of sample before it can gate a trade.

D7. Regulatory parameters (lot sizes, expiry weekdays, limits, STT, margins) are **data, not code**: a versioned `regulatory_calendar` table with effective dates. Backtests read the parameter in force on each date. Never hardcode a lot size or expiry weekday.

D8. Settlement-price logic for expiry day is a pluggable module because SEBI changed it in late 2026 and the final method is not fully verified (see 1.4 and Open Questions).

---

## 1. Indian derivatives market structure (as of 2026-12-08)

### 1.1 Products, lots, expiries

| Item | Value | Effective | Status |
|---|---|---|---|
| NSE weekly index options | Nifty 50 only (one benchmark per exchange) | Weekly limited from 2024-11-20; Bank Nifty, FinNifty, Midcap Select, Next 50 weeklies discontinued | VERIFIED (Zerodha on SEBI Oct-2024 circular) |
| BSE weekly index options | Sensex only; Bankex and Sensex 50 weeklies discontinued | 2024-11-20 | VERIFIED |
| NSE expiry day | Tuesday (weekly Nifty; all NSE monthly = last Tuesday of month), index and stock F&O | Contracts expiring on/after 2025-09-01 (SEBI circular SEBI/HO/MRD/TPD-1/P/CIR/2025/76, 26-May-2025) | VERIFIED |
| BSE expiry day | Thursday (weekly Sensex; monthly = last Thursday) | 2025-09-01 | VERIFIED |
| Holiday rule | If expiry day is a holiday, expiry moves to the previous trading day | long-standing | UNVERIFIED in this pass |
| Nifty 50 lot | 65 (was 75) | First weekly with 65: 2026-01-06; first monthly: 2026-01-27; quarterly/half-yearly revised at EOD 2025-12-30 (NSE/FAOP/70616, 03-Oct-2025) | VERIFIED |
| Bank Nifty lot | 30 (was 35) | monthly from 2026-01-27 | VERIFIED |
| FinNifty lot | 60 (was 65) | monthly from 2026-01-27 | VERIFIED |
| Midcap Select lot | 120 (was 140) | monthly from 2026-01-27 | VERIFIED |
| Nifty Next 50 lot | 25 | unchanged | SECONDARY |
| Sensex lot | 20 | since late 2024 | SECONDARY |
| Bankex, Sensex 50 lots | - | - | UNVERIFIED - load from BSE contract master |
| Any mid-2026 lot revision | none found | lot sizes are reviewed every 6 months | UNVERIFIED - check NSE circulars Jun/Dec 2026 |
| Earlier Nifty lot change | 25 -> 75 for new contracts | 2024-11-21 (Nifty quarterly/half-yearly revised 2024-12-26) | VERIFIED |
| Index contract value | Rs 15-20 lakh at review (min Rs 15 lakh at introduction); lot multiple of 5, min 10; reviewed every 6 months | 2024-11-20/21 | VERIFIED (SEBI Oct-2024 via Zerodha; SEBI May-2026 draft master circular) |
| Stock contract value | Rs 5-10 lakh at review; lot multiple of 25 (min 50, exceptions to 10) | per SEBI draft master circular May-2026 | VERIFIED (draft) |
| Tenor | Max 12 months; Nifty and Sensex options up to 5 years; stock contracts 1/2/3-month | - | VERIFIED (draft) |
| Bank Nifty composition | >= 14 constituents, top weight <= 20%, top-3 <= 45%; four monthly tranches ending by 2026-03-31 (FinNifty, Bankex by 2025-12-31) | NSE rejig from 2025-12-31 | VERIFIED |
| Stock F&O settlement | Physical delivery for all stock futures and ITM stock options | since 2018-19 | UNVERIFIED date; physical settlement itself is standard |
| Index F&O settlement | Cash | - | standard |

Historical facts the backtester needs (UNVERIFIED unless marked): Nifty weekly expired Thursday until Aug-2025; Bank Nifty weekly moved Thursday -> Wednesday (VERIFIED, Chhimwal et al. 2025) and was discontinued 2024-11-20 (VERIFIED); FinNifty weekly Tuesday and Midcap Select weekly Monday until 2024-11-20; Sensex weekly Friday then Tuesday then Thursday from 2025-09-01. Build the expiry calendar from **actual expiry dates in bhavcopy**, not from rules.

### 1.2 SEBI Oct-2024 package (circular SEBI/HO/MRD/TPD/P/CIR/2024/132, 01-Oct-2024)

| Measure | Effective | Status |
|---|---|---|
| Upfront collection of option premium from buyers | 2025-02-01 | VERIFIED (date: SECONDARY) |
| Contract size Rs 15 lakh+ | 2024-11-20 (new contracts) | VERIFIED |
| One weekly benchmark per exchange | 2024-11-20 | VERIFIED |
| Extra 2% ELM on short options on expiry day (2% x underlying x lot) | 2024-11-20 | VERIFIED |
| No calendar spread margin benefit on expiry day for contracts expiring that day | 2025-02-10 | VERIFIED |
| Intraday monitoring of position limits (multiple times per day) | 2025-04-01 | VERIFIED |
| Strike rationalisation at introduction | - | UNVERIFIED details |

### 1.3 Delta-based OI, position limits, MWPL, ban (2025-2026)

| Rule | Value | Effective | Status |
|---|---|---|---|
| FutEq OI | OI measured as portfolio net delta (futures delta 1; long call 0..+1, long put 0..-1; short signs reversed), netted per UCC and summed | circular 29-May-2025, phased Jul-Dec 2025 | VERIFIED |
| Index options EOD entity limit | Net FutEq Rs 1,500 Cr; gross (long or short) Rs 10,000 Cr, per index | 2025 (glide path to 2025-12-06) | VERIFIED |
| Index options intraday entity limit | Net Rs 5,000 Cr, gross Rs 10,000 Cr FutEq; >= 4 random snapshots/day, one in last 45 min; intraday breach not penalised except on expiry day | Monitoring 2025-10-01; expiry-day penalties 2025-12-06 (circular SEBI/HO/MRD/TPD/CIR/P/2025/122, 01-Sep-2025) | VERIFIED |
| Index futures limit (FPI Cat I / MF / prop) | higher of Rs 500 Cr or 15% of futures OI (5% for FPI individuals/family offices/corporates) | 2025 | VERIFIED |
| TM (prop+clients) index limit | higher of Rs 7,500 Cr or 15% of OI (notional); Dec-2025 consultation proposed FutEq basis with slab limits Rs 2,000-12,000 Cr | consultation 04-Dec-2025 | VERIFIED (proposal); final status UNVERIFIED |
| Single-stock MWPL | min(15% of free float, 65 x ADDV), floor 10% of free float, recomputed quarterly | 2025 | VERIFIED |
| Ban | Market FutEq OI >= 95% MWPL at EOD -> only position-reducing trades; exit when <= 80%; new/rolled positions allowed if net FutEq reduces | 2025 | VERIFIED |
| Single-stock entity limits (% of MWPL) | client/NRI 10%; TM prop 20%; TM prop+clients, FPI Cat I, MF 30%; FPI Cat II 20%; FPI Cat II individuals/FO/corporates 10% | 2025 | VERIFIED |
| Pre-open session in F&O | Current-month futures; next-month added in last 5 trading days of current month | 2025 | VERIFIED |
| Stock F&O eligibility | top 500, MQSOS >= Rs 75 lakh, MWPL >= Rs 1,500 Cr, ADDV >= Rs 35 Cr, 6-month rolling | SEBI draft master circular May-2026 | VERIFIED (draft) |

### 1.4 Taxes, settlement and other 2026 changes

| Item | Value | Effective | Status |
|---|---|---|---|
| STT futures (sell) | 0.05% (was 0.02%; 0.0125% before Oct-2024) | 2026-04-01 (Budget 2026-27) | VERIFIED (0.0125% UNVERIFIED) |
| STT options premium (sell) | 0.15% (was 0.10%; 0.0625% before Oct-2024) | 2026-04-01 | VERIFIED (0.0625% UNVERIFIED) |
| STT on exercised options | 0.15% of intrinsic (was 0.125%) | 2026-04-01 | VERIFIED (ICICIdirect shows 0.13%->0.15%) |
| Exchange txn charges, stamp duty, SEBI fee, GST | e.g. NSE options approx 0.035% of premium; stamp 0.003% options buy, 0.002% futures buy; GST 18% on brokerage+exchange | - | UNVERIFIED - pull from broker contract notes |
| Expiry settlement price | Cash market got a Closing Auction Session (CAS). SEBI proposed (Sep-2026) a blended price (last-30-min trades + 10-min auction); comments closed 2026-10-03; target end-Nov 2026. One secondary source reports a 15-Oct-2026 circular: from **2026-12-07** expiring contracts settle on 30-min VWAP of continuous trading, index contracts stop at 15:30 on expiry day, CAS 15:30-15:40, stock derivatives trade until 15:45 | 2026-12-07 | SECONDARY / UNVERIFIED |
| Retail algo framework (API orders via registered algos, static IP whitelisting) | - | 2026-04-01 | SECONDARY |
| Market hours | 09:15-15:30 IST continuous | - | standard |

### 1.5 Margins (NSE Clearing)

- Initial margin: SPAN, portfolio-based, 99% one-day VaR (two-day where MTM cannot be collected before next day). VERIFIED.
- Extreme loss margin (ELM): 2% of notional for index derivatives, 3.5% for stock derivatives; short deep-OTM index options 3%; short index options with residual maturity > 9 months 5%; short deep-OTM stock options 5.25%. VERIFIED.
- Calendar spread: futures ELM charged on one-third of far-month value until near expiry; no benefit for index futures on expiry day; options get no calendar offset in ELM. VERIFIED.
- Expiry day: +2% ELM on short options; no calendar benefit; premium collected upfront; crystallised obligations (premium, futures MTM) margined intraday. VERIFIED.
- Short option minimum charge, price scan range, volatility scan range: published in the daily SPAN risk-parameter file. UNVERIFIED values; implementation must parse the file.

---

## 2. Options analytics - formulas and algorithms

### 2.1 Black-76

For forward F, strike K, time T, discount D = exp(-rT), vol s:
- d1 = [ln(F/K) + 0.5 s^2 T] / (s sqrt T), d2 = d1 - s sqrt T
- Call = D [F N(d1) - K N(d2)], Put = D [K N(-d2) - F N(-d1)]
- Forward delta (used for skew buckets and FutEq): call N(d1), put N(d1) - 1. Premium-inclusive spot delta is not used.
- Gamma (per unit F) = D n(d1) / (F s sqrt T); Vega (per 1.00 vol) = D F n(d1) sqrt T; Theta from the model, reported per calendar day and per variance-clock day.
- Parity-implied forward per expiry: for strikes K_j nearest ATM with valid two-sided quotes, F_j = K_j + (C_j - P_j)/D. F = median(F_j). Reject if dispersion of F_j > 0.05% of F; then fall back to listed future (monthly) or previous minute's F carried forward with spot change.
- Implied dividend/carry (for basis analytics): q_impl = r - ln(F/S)/T.

### 2.2 Robust IV computation

1. Quote filter: two-sided quote, bid > 0, relative spread (ask-bid)/mid <= 30% (India VIX rule, VERIFIED); drop stale quotes (last update > 60 s).
2. Use OTM options only (puts for K < F, calls for K > F); at K nearest F average both.
3. Arbitrage pre-check: price within [D max(F-K,0), D F] for calls; enforce monotone and convex in K across the chain (drop violators).
4. Solver: Jaeckel "Let's Be Rational" (preferred) or Brent on [0.005, 5.0] with tolerance 1e-8 in price; Newton only as polish when vega > 1e-6.
5. Store IV_bid, IV_mid, IV_ask; weights for fitting = 1 / (IV_ask - IV_bid)^2, capped.
6. For 0DTE after 14:00, IV is reported but excluded from surface and VRP calculations (microstructure dominates).

### 2.3 Surface fitting (arbitrage-free)

Coordinates: k = ln(K/F), total variance w = IV^2 T.

Per slice, raw SVI: w(k) = a + b [ rho (k - m) + sqrt((k - m)^2 + sigma^2) ], constraints b >= 0, |rho| < 1, sigma > 0, a + b sigma sqrt(1 - rho^2) >= 0. Fit by weighted least squares on w (weights from 2.2), multi-start (Zeliade quasi-explicit reduction recommended). After fit, check Durrleman condition on a k-grid [-1.5, 1.5] step 0.01:
g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2 >= 0. If violated, refit with penalty.

Global SSVI (Gatheral and Jacquier, arXiv 1204.0646):
w(k, theta_t) = (theta_t / 2) [ 1 + rho phi(theta_t) k + sqrt( (phi(theta_t) k + rho)^2 + 1 - rho^2 ) ], theta_t = ATM total variance.
phi(theta) = eta / ( theta^gamma (1 + theta)^(1 - gamma) ), 0 < gamma <= 0.5.
No-arbitrage constraints (enforce in optimiser): theta_t non-decreasing in t (calendar); theta phi(theta)(1 + |rho|) < 4 and theta phi(theta)^2 (1 + |rho|) <= 4 (butterfly); with power-law, eta (1 + |rho|) <= 2 is sufficient. Implementation: fit theta_t from ATM (interpolated) per expiry, isotonic-regress theta_t, then fit (rho, eta, gamma) globally. Optional eSSVI (rho depending on theta) if residuals show term-dependent skew.
Acceptance: RMSE in IV <= 0.5 vol pt for slices with DTE >= 5 and liquid strikes (|forward delta| between 0.05 and 0.95); no Durrleman or calendar violations on the grid.

Constant-maturity points: interpolate total variance linearly in T at fixed k between bracketing slices (preserves no-calendar-arbitrage). Publish ATM IV at 7, 30, 60, 90 calendar days.

### 2.4 Derived volatility metrics

- Term structure slope = IV_30 - IV_7 and IV_90 - IV_30 (constant maturity, vol pts). Backwardation flag when IV_7 > IV_30 + 1.
- 25-delta risk reversal RR25 = IV(call, delta 0.25) - IV(put, delta -0.25), forward deltas from the fitted slice. Nifty RR25 is typically negative.
- 25-delta butterfly BF25 = 0.5 [IV(25C) + IV(25P)] - IV_ATM. Also 10-delta versions.
- IV rank = (IV_30 - min_252) / (max_252 - min_252); IV percentile = share of the last 252 sessions with IV_30 below today. Always on constant-maturity IV_30, never on the raw front contract.

### 2.5 Realised volatility estimators (daily OHLC; annualise x252)

With o = ln(O_t/C_{t-1}), u = ln(H/O), d = ln(L/O), c = ln(C/O), n days:
- Close-close: s^2 = (1/(n-1)) sum (r_t - rbar)^2, r_t = ln(C_t/C_{t-1}).
- Parkinson: s^2 = (1/(4 n ln 2)) sum (u - d)^2.
- Garman-Klass: s^2 = (1/n) sum [0.5 (u - d)^2 - (2 ln 2 - 1) c^2].
- Rogers-Satchell: s^2_RS = (1/n) sum [u (u - c) + d (d - c)].
- Yang-Zhang: s^2 = s^2_o + k s^2_c + (1 - k) s^2_RS, k = 0.34 / (1.34 + (n+1)/(n-1)), s^2_o = variance of o, s^2_c = variance of c.
- Intraday realised variance: RV_t = sum of squared 5-min log returns 09:20-15:30 plus overnight squared return; default forecasting model HAR-RV: RV_{t+1} = b0 + b1 RV_t + b2 RV_t^(5) + b3 RV_t^(22). Forecast horizon 30 calendar days for VRP.
Default for strategy filters: Yang-Zhang 20d and HAR-RV forecast; others kept for diagnostics.

### 2.6 Variance risk premium

- Ex-ante VRP_t = IV_30,t^2 - E_t[RV_{t,t+30}] (annualised variance; also report sqrt-difference in vol pts).
- Ex-post VRP_t = IV_30,t^2 - RV realised over the next 30 calendar days.
- Evidence anchor: Hora (2025) on Apr-2021 to Jul-2025 daily data finds mean daily implied variance 1.016e-4 vs realised 7.67e-5 (t = 18.3), i.e. about 16.0% vs 13.9% annualised vol - a positive, significant premium that turns negative in stress. (Derived annualisation is ours.) The paper does not backtest strategies.

### 2.7 India VIX (replication spec)

From the NSE white paper (VERIFIED): CBOE-style variance from near and next expiry Nifty options using best bid/ask mids; sigma_j^2 = (2/T_j) sum_i (dK_i / K_i^2) e^{R_j T_j} Q(K_i) - (1/T_j)(F_j/K0 - 1)^2; F_j = latest traded price of Nifty futures for that expiry (not parity); K0 = strike just below F; OTM puts below K0, OTM calls above, average at K0; spread > 30% rejected; missing mids filled by natural cubic spline (>= 3 knots per side needed); R = NSE MIBOR of matching tenor; T in minutes / 525,600; roll to next pair when 3 trading days remain; blend to 30 days:
VIX = 100 sqrt( [T1 s1^2 (N_T2 - N30)/(N_T2 - N_T1) + T2 s2^2 (N30 - N_T1)/(N_T2 - N_T1)] x N365/N30 ), N30 = 43,200, N365 = 525,600.
UNVERIFIED: whether NSE now uses weekly Nifty expiries as "near" in the current methodology; the replication must test both and pick the one matching published values.

### 2.8 Greeks aggregation (book level)

Per position i (qty in lots q_i, lot L_i, forward F_i):
- Rupee delta = Delta_i q_i L_i F_i; Nifty-beta-adjusted delta = sum beta_u x rupee delta (beta vs Nifty, 1y daily).
- Rupee gamma per 1% move = 0.5 Gamma_i q_i L_i F_i^2 (0.01)^2 (P&L for a 1% move from gamma); also report the full-revaluation P&L.
- Vega per 1 vol pt = Vega_i q_i L_i / 100; weighted vega = vega x sqrt(30 / DTE) for cross-expiry netting.
- Theta per day (calendar and variance clock).
- FutEq (regulatory) = sum Delta_i q_i L_i x underlying price, per index, net and gross long/short, recomputed at each snapshot.

### 2.9 Positioning and flow analytics

- OI change by strike: dOI_{K,t} for calls and puts; classify with price change (long build-up, short build-up, short covering, long unwinding). Display only.
- PCR: OI PCR = put OI / call OI, volume PCR, both per expiry and all-expiry; plus delta-weighted PCR (FutEq put OI / FutEq call OI). Evidence of predictive power in India is weak (the opened NSE working paper covers single-stock options in 2002-03 only, with mixed signs); treat as a feature.
- Max pain: K* = argmin_K sum_j [ C_OI_j max(K - K_j, 0) + P_OI_j max(K_j - K, 0) ] L. Display only; expiry-day manipulation precedent (SEBI vs Jane Street interim order, 03-Jul-2025: Rs 4,843.57 Cr impounded for alleged Bank Nifty expiry-day index manipulation over 18 expiry days Jan-2023 to Mar-2025) means pinning behaviour is regime-dependent and under regulatory scrutiny.
- Futures basis: basis = F_mkt - S; annualised carry = ln(F/S) x 365/days; fair-value deviation = F_mkt - S e^{(r - q)T} with q from parity of the same expiry.
- Rollover % (last 3 days of series) = next+far OI / (near+next+far OI); rollover cost = annualised basis of next month vs near.
- Participant-wise OI (NSE daily file; categories Client, DII, FII, Pro; long and short contracts for index futures, index calls, index puts, stock futures/options; contract counts, aggregated across underlyings and expiries - VERIFIED via tapetide description). Features: FII index-futures long share = L/(L+S); Client net index-option position = (call long - call short) and (put long - put short); Pro net short options. Caveats: counts not rupees; FII shorts are often hedges of cash holdings; roll noise at month-end.
- GEX / "street gamma". The US convention (customers long puts and short calls, dealers opposite) does not transfer. In India, individuals are concentrated buyers of short-dated OTM index options (Agarwal, Ghosh, Prabhala, Zhao 2025), prop traders hold 48.3% and individuals 39.2% of equity options premium turnover (NSE Market Pulse, FY27TD to Aug-2026), and 99% of prop/FPI F&O profit came from algorithmic entities (SEBI FY25-26 study). Spec: define the liquidity-provider book as Pro + FII; estimate its option gamma as -(Client + DII) net option position, allocated to strikes pro-rata to strike OI (strong assumption - participant data has no strike or expiry split). GEX_t = sum_K Gamma_K x OI_LP,K x L x F^2 x 0.01. Mark EXPERIMENTAL; validate against next-day realised range (Spearman, out of sample) before any use.

---

## 3. Strategy cards

Common to all cards: costs modelled per trade with the 2026 STT schedule, exchange/stamp/GST from broker notes, and slippage = max(half spread, 0.5 tick) for liquid strikes, full spread for wings; event blackout calendar (Section 4.5); all P&L reported net. Expected returns below are priors to be replaced by our own backtest; where literature is thin this says so.

### S1. Defined-risk short premium on Nifty (weekly iron condor / iron fly) - core VRP harvest

- Rationale: positive implied-minus-realised spread (Section 2.6); structural demand for short-dated OTM options from individuals who lose 87.7-91% of the time (SEBI FY25-26: 90.9% FY25, 87.7% FY26 loss-makers; options = 92% of individual losses).
- Universe: Nifty weekly (Tuesday) and Sensex weekly (Thursday, smaller size until liquidity verified).
- Entry: Wednesday-Friday for the following Tuesday (3-5 DTE) at 10:00-14:00 IST. Short strikes at |forward delta| 0.15-0.20 (or 1.0x expected move = F IV sqrt T), long wings at |delta| 0.03-0.05 or fixed width 300-500 Nifty points.
- Filters (all must pass): ex-ante VRP (IV_7 vs HAR-RV forecast) > 2 vol pts; IV_30 percentile between 20 and 90 (avoid crushed vol and panic regimes); no Tier-1 event (4.5) before expiry; RR25 not in the most negative 5% of its 1y history (tail-fear regime).
- Sizing: max loss per expiry (width x lots - credit) <= 0.75% NAV per underlying, <= 1.25% NAV total across all short-premium cards; vega <= 0.05% NAV per vol pt per expiry.
- Management: take profit at 50-60% of credit; stop when position loss = 1.5-2.0x credit or a short strike's |delta| > 0.35; roll untested side only once. Close everything by 14:45 on expiry day (avoid settlement-price mechanics, D8, and the +2% ELM is already charged from day start).
- Evidence: VRP sign (Hora 2025); SEBI shows profits accrue to prop/FPI algos. Strategy-level Indian backtests found (Pillai; Angarkhe; Agarwal Y., SSRN 2025-26) could not be opened - titles suggest the VRP is "smaller than it looks" and "priced in the wings" (UNVERIFIED). Prior: net Sharpe 0.3-0.8, worst-month -3 to -5% NAV at the sizing above; treat as UNVERIFIED until our backtest.
- Failure modes: overnight gaps (2024-06-04: Nifty -8.52% intraday, -5.93% close; 2020-03-24: India VIX 86.63; 2025-04-07: VIX +66% to 22.8, Nifty -3.24%); vol-spike margin increase forcing exits; wing illiquidity; cost drag (STT 0.15% of premium on sales); crowding with prop algos compressing premium.

### S2. Monthly delta-hedged short straddle / strangle on Nifty

- Entry: 25-35 DTE monthly (last Tuesday), sell ATM straddle (or 0.30-delta strangle) plus buy 0.05-delta wings as catastrophe cover.
- Hedge: Nifty futures (monthly) when |book delta| > 0.10 x straddle vega-equivalent notional, or at fixed times 11:00 and 15:00; hedge band widened when realised vol is high to cut costs (Whalley-Wilmott style band, parameter fit in backtest).
- Filters: ex-ante VRP (IV_30 vs HAR 30d) > 2 vol pts; IV_30 percentile < 90; skip if Tier-1 event within tenor unless position sized to 50%.
- Sizing: vega <= 0.10% NAV per vol pt; stressed loss at (spot -10%, vol +100%) <= 3% NAV.
- Exit: 5 DTE (before weekly-gamma regime) or loss = 2x initial credit or IV_30 percentile > 95.
- Evidence: same VRP evidence; delta hedging isolates variance P&L ~ sum 0.5 Gamma F^2 (IV^2 - RV_daily^2). Returns UNVERIFIED.
- Failure: trend + vol-up (Mar-2020), hedging cost from STT 0.05% on futures sales, jump between hedges.

### S3. Cash-futures arbitrage / treasury (stocks and index)

- Trade: long stock (delivery) + short same-month stock future when annualised net basis > overnight rate (TREPS/MIBOR) + 150 bp after full round-trip costs; reverse arb (short future side not possible without stock borrow - only for owned inventory: sell stock, buy future when basis < rate - 150 bp).
- Cost model must include: equity delivery STT both sides (UNVERIFIED rate 0.1%), futures STT 0.05% on sale, stamp duty, exchange charges, physical-settlement mechanics (hold to expiry and let futures settle physically, or unwind in last 30 min if settlement-price risk is measurable).
- Universe: stocks not in ban and with MWPL utilisation < 70%; skip names with ex-dates within tenor unless dividend is in the model; Nifty futures vs Nifty ETF basket as index version.
- Sizing: capped by margin (futures SPAN + ELM 3.5%), single-name <= 5% of arb book, sector <= 25%.
- Evidence: Nifty 50 Arbitrage Index (65% cash-futures arb, 30% MIBOR, 5% cash): 1y 7.32%, 5y CAGR 6.76%, since 2010 CAGR 6.32%, annualised vol about 1.3-1.6% (factsheet columns garbled). Arbitrage funds 7.37% over the year to May-2024 vs 6.7-7.1% for liquid funds (PrimeInvestor). Spreads widen in bullish/levered markets and with higher rates; can be negative over short windows.
- Failure modes: basis compression (more arb capital), the 2026 STT hike (0.05% on each monthly futures sale is about 0.6% a year in total, up from about 0.24% at 0.02% - our arithmetic, verify), ban-period lockups, corporate actions.

### S4. Equity-book hedging overlay

- Beta hedge: short Nifty (or Bank Nifty for financials sleeve) futures sized to target net beta; cheapest hedge, but costs STT 0.05% on every sale and roll.
- Tail hedge: buy 60-90 DTE Nifty put spreads (long 5-8% OTM, short 15-20% OTM) or zero-cost collars (sell 0.15-0.20 delta calls). Budget <= 1.5% NAV per year. Buy more when IV_30 percentile < 30 and RR25 is flat (cheap protection), less when IV percentile > 80.
- Trigger rules: always-on minimum 25% of equity notional covered; scale to 75% when (equity drawdown > 7%) or (risk model regime = stress) - regime defined in the risk section of the master spec.
- Evidence: puts are negatively priced on average (VRP), so the hedge is an insurance cost, not alpha; its value is drawdown truncation. Quantify with backtest: max drawdown and CVaR(95) of hedged vs unhedged book, cost per 1% DD reduction.

### S5. Covered calls on held large-cap stocks

- Rules: on stock holdings with liquid options (top ~50 by option OI), sell 1-month calls at 0.20-0.25 delta or 5-8% OTM; skip if earnings/ex-date inside tenor or IV percentile < 20; roll up and out if delta > 0.60 with > 5 DTE.
- Physical settlement: ITM calls at expiry deliver the shares (desired only if the PM agrees); buy back ITM calls by expiry morning otherwise; account for STT on exercise 0.15% of intrinsic.
- Sizing: <= 50% of each holding overwritten; total short-call notional <= 30% of equity book.
- Evidence: global buy-write literature suggests similar returns with lower volatility; Indian stock-level evidence not found - UNVERIFIED. Failure: capped upside in rallies, illiquid strikes, MWPL ban on the stock.

### S6. Research-only cards (no capital until promoted)

- 0DTE Nifty (expiry-day) short straddles/iron flies: high crowding, SEBI focus (intraday limits, expiry-day penalties since 2025-12-06, Jane Street case), and the Dec-2026 settlement change. Literature lead: Mathurawale and Sharma, "Variance time and the 0-DTE straddle" (SSRN, not opened).
- Dispersion: short Nifty/Bank Nifty straddle vs long constituent straddles; implied correlation rho_impl = (s_I^2 - sum w_i^2 s_i^2) / (sum_{i != j} w_i w_j s_i s_j). Constraints: stock options monthly only, physically settled, wide spreads; Bank Nifty now 14 names with caps (better for dispersion).
- Positioning signals: PCR, participant OI, GEX, max-pain distance, rollover, basis - test as predictors of next-day/next-week return and realised vol with walk-forward, Newey-West t-stats, and a deflated Sharpe hurdle. Calendar effects around expiry: Chhimwal et al. (2025) find expiry-day volume and volatility rose after Bank Nifty's expiry move; test Nifty Tuesday-expiry effects on intraday vol for sizing, not direction.

---

## 4. Risk management for the options book

### 4.1 Margin

- Replicate SPAN from the daily NSE Clearing risk-parameter file + ELM (Section 1.5) + expiry-day add-ons; reconcile against broker margin daily (tolerance 5%).
- Margin utilisation (SPAN + ELM + premium) <= 50% of allocated capital; hard stop at 65%. Reason: SPAN scan ranges expand in vol spikes (VIX 66% jump on 2025-04-07).
- Pre-trade check: projected margin under the stress scenario (spot -8%, vol +100%) must stay <= 80% of capital.

### 4.2 Scenario grid (computed every 5 minutes intraday and EOD)

Full revaluation with the fitted surface (sticky-moneyness and sticky-strike both reported):
- Spot shocks: -15, -10, -8, -5, -3, -2, -1, 0, +1, +2, +3, +5, +8, +10%.
- Vol shocks (ATM, with skew steepening rule: put wing shock x1.5 for down moves): -30%, 0, +25%, +50%, +100%, +200% relative.
- Time: now, +1 trading day, expiry.
- Historical replays: 2020-03-23/24, 2024-06-04, 2025-04-07, and the worst 10 Nifty days in the data set.

### 4.3 Limits (initial values; risk committee may tighten)

| Limit | Value |
|---|---|
| Max loss per expiry (defined-risk structures, sum of max losses) | 1.25% NAV |
| Worst grid cell (spot -10%, vol +100%) for the whole options book | <= 4% NAV |
| Worst historical replay | <= 5% NAV |
| Net vega (all expiries) | |vega| <= 0.15% NAV per vol pt; front-week vega <= 0.05% |
| Gamma | P&L from gamma for a 2% move <= 0.75% NAV |
| Net rupee delta (options book, beta-adjusted) | <= 10% NAV unless intended hedge |
| Liquidity | position per strike <= 5% of that strike's OI; wing strikes need two-sided quotes > 5 lots |
| Regulatory | Own FutEq net/gross per index <= 10% of the SEBI entity limit; stock positions <= 50% of our category limit; no new positions in banned stocks |
| Daily loss stop (options book) | -1.0% NAV -> flatten to defined-risk only; -2.0% NAV -> flatten all and review |

### 4.4 Gap risk

Overnight loss for short-premium positions must assume a 6% index gap (2024-06-04 closed -5.93%) with vol +100% and no ability to trade until 09:15+; sizing in S1/S2 is set by this cell, not by VaR.

### 4.5 Event calendar (stored table with tier and blackout window)

- Tier 1 (no new short premium spanning the event; hedge existing): Union Budget (normally Feb-1), general election result days, RBI MPC decision days (6 per year), unscheduled national events, US FOMC for overnight gaps, India CPI (12th of month) - FOMC/CPI as Tier 2 if empirical move < 1 sd.
- Tier 2 (size 50%): index heavyweight results (Reliance, HDFC Bank, ICICI Bank, Infosys, TCS), MSCI/FTSE rebalance dates, index reconstitutions, Bank Nifty weight-cap tranches.
- Stock level: earnings, ex-dividend, AGM/board meetings, F&O inclusion/exclusion, ban-list entry.
- Market structure: expiry days, lot-size change dates, settlement-method change dates (2026-12-07), exchange holidays.

---

## 5. Data needs

| Data | Source | Granularity / depth | Cost | Status |
|---|---|---|---|---|
| F&O bhavcopy (all contracts: OHLC, settle, OI, volume, lot) | NSE archives (UDiFF format since 2024; legacy before) | daily, ~2000- | free | UDiFF switch date UNVERIFIED |
| Participant-wise OI and volume | NSE daily file (Client/DII/FII/Pro) | daily | free | VERIFIED existence |
| Contract master / lot sizes / expiry calendar | NSE, BSE, broker instrument files | daily | free | - |
| MWPL, ban list, FutEq OI | NSE daily reports (6:30/7:00/7:15 pm) | daily | free | VERIFIED (draft circular) |
| India VIX history | NSE | daily and intraday | free | - |
| Expired option intraday (index + stock) | Dhan "rolling/expired options" API: 1/5/15/25/60-min, last 5 years, ATM+-10 strikes for index near expiry, ATM+-3 otherwise, fields OHLC, volume, OI, IV, spot; <= 31 days per request; strikes are moneyness-relative (ATM drifts) | 1-min, 5y | free with Dhan account (UNVERIFIED terms) | VERIFIED (rubydoc + Dhan support) |
| NSE official historical F&O | NSE Data & Analytics, domestic pricing (Mar-2026): historical trade data Rs 1.10 lakh/yr/site; historical order+trade Rs 12.5 lakh (single) / Rs 31.3 lakh (global); EOD Rs 1 lakh/yr; snapshot 1-min Rs 16 lakh, 5-min Rs 4.2 lakh, 1-min delayed Rs 1.2 lakh per medium | tick | as listed, ex-tax | VERIFIED |
| Vendor history (TrueData, Global Datafeeds) | authorised vendors; quotes needed | tick/1-min | TrueData live plugin Rs 1,699-3,299/month; historical pricing not published | UNVERIFIED |
| Live chain + own capture | broker websocket (Dhan/Kite/others) -> own tick store | tick | broker fees | - |
| Rates | FBIL MIBOR, RBI T-bill auctions | daily | free | UNVERIFIED access paths |
| Corporate actions, dividends | NSE/BSE announcements | event | free | - |
| SPAN risk-parameter files | NSE Clearing | daily | free | UNVERIFIED path |

Minimum viable data plan: NSE bhavcopy (2010-) + participant OI + VIX + Dhan 1-min expired options (5y) + live capture from day one. Buy NSE historical trade data (Rs 1.1 lakh/yr) only if Dhan's moneyness-relative strikes prove insufficient for wing and surface research.

Storage schema essentials: `option_quotes(ts, underlying, expiry, strike, cp, bid, ask, bid_qty, ask_qty, ltp, volume, oi)`, `surface_params(ts, underlying, expiry, model, params_json, rmse, arb_flags)`, `regulatory_calendar(param, scope, value, effective_from, effective_to, source_url, status)`.

---

## 6. Acceptance tests

1. Black-76: F=100, K=100, T=1, r=0, s=0.20 -> call = put = 7.9656 (+-1e-4); put-call parity residual < 1e-10 on 10k random inputs.
2. IV round-trip: price -> IV -> price error < 1e-8 for s in [0.03, 3], T in [1 min, 5y], |k| <= 1.5; solver never returns NaN for prices inside no-arb bounds.
3. Parity forward: on 20 historical monthly expiries, parity F vs listed future at 15:00 differ by < 0.03% median.
4. SVI/SSVI: zero Durrleman/calendar violations on grid for 1 year of daily surfaces; RMSE criteria per 2.3; synthetic test recovers known SSVI parameters within 2%.
5. RV estimators: on simulated GBM with known s (n=10,000 days, with and without opening jumps) each estimator within 2% of truth (YZ unbiased with jumps).
6. India VIX replication: within 0.5 vol pt of published India VIX on >= 95% of minutes for a 60-day sample including an expiry roll.
7. Margin engine: within 5% of broker margin on 50 test portfolios (incl. expiry-day short options, calendar spreads, deep OTM shorts).
8. Regulatory calendar: backtester uses lot 25 for Nifty contracts listed before 2024-11-20 and 75 after; 65 for contracts expiring from 2026-01-06; Thursday expiries before 2025-09-01 and Tuesday after; no Bank Nifty weekly after 2024-11-20.
9. FutEq: own-book FutEq equals sum(delta x qty x lot x price) and matches a hand calculation for a 6-leg portfolio.
10. Cost engine: STT switches to 0.05%/0.15%/0.15% for trades dated >= 2026-04-01; reproduces a broker contract note within Rs 1 per order.
11. Strategy backtests: deterministic replay (same seed/data -> identical P&L); no look-ahead (surface at t uses quotes <= t); results reported with and without costs, per-year, with max drawdown, CVaR(95), and the 2020-03, 2024-06-04, 2025-04-07 windows broken out.
12. Settlement module: expiry P&L computed under (a) 30-min VWAP, (b) CAS price, (c) blended rule, selectable by date.

---

## 7. Open questions

1. Exact expiry-day settlement-price method from 2026-12-07 and new trading hours on expiry day (only a secondary source; confirm with the SEBI 15-Oct-2026 circular and NSE implementation circular).
2. Status of SEBI May-2026 draft master circular on exchange-traded derivatives (final or draft?) and the Dec-2025 TM-limit consultation outcome.
3. Lot sizes after the Jun-2026 and Dec-2026 semi-annual reviews; Bankex and Sensex 50 lots.
4. Whether India VIX now uses weekly Nifty options as the near term.
5. Current exchange transaction charges, stamp duty and delivery STT (verify from contract notes).
6. Sensex weekly liquidity vs Nifty for S1 (spreads, wing depth) - measure from captured data.
7. Content of the Indian VRP/backtest papers on SSRN (could not be opened) - obtain PDFs manually.
8. Dhan expired-options licence terms for internal research use.
9. Our legal entity category (prop TM, FPI, client) - drives which position limits apply.

---

## Sources (pages actually opened)

- SEBI circular page, Oct-2024 measures (title, number only): https://www.sebi.gov.in/legal/circulars/oct-2024/measures-to-strengthen-equity-index-derivatives-framework-for-increased-investor-protection-and-market-stability_87208.html
- Zerodha, "SEBI's new rules for index derivatives": https://zerodha.com/z-connect/business-updates/sebis-new-rules-for-index-derivatives-heres-whats-changing
- Zerodha, short brief on 2025 SEBI F&O measures: https://zerodha.com/z-connect/kite/a-short-brief-on-the-new-sebi-measures-for-the-fo-space
- Business Standard, SEBI F&O revamp (May-2025): https://www.business-standard.com/amp/markets/news/sebi-fo-revamp-new-oi-metric-position-limits-july-december-rollout-125052901798_1.html
- Moneylife, NSE Tuesday / BSE Thursday expiry: https://www.moneylife.in/article/nse-equity-fo-contracts-to-expire-on-tuesdays-bse-on-thursdays-from-1st-september/77434.html
- Taxmann, intraday position limits circular: https://www.taxmann.com/post/blog/sebi-sets-intraday-position-limits-for-equity-index-derivatives
- Moneylife, intraday limits for index options: https://www.moneylife.in/article/sebi-restores-higher-intraday-limits-for-index-options-with-tighter-oversight/78154.html
- Business Standard, Bank Nifty/FinNifty/Bankex alignment: https://www.business-standard.com/amp/markets/capital-market-news/exchanges-get-time-till-fy26-to-align-banknifty-finnifty-and-bankex-with-sebi-rules-125103100382_1.html
- SEBI consultation paper on TM position limits (Dec-2025): https://www.sebi.gov.in/sebi_data/attachdocs/dec-2025/1764859538149.pdf
- SEBI draft circular on exchange-traded derivatives (May-2026, Annexure A): https://www.sebi.gov.in/sebi_data/commondocs/may-2026/Annexure-%20A_p.pdf
- Zerodha bulletin, lot size revision Dec-2025: https://zerodha.com/marketintel/bulletin/429705/revision-in-lot-size-of-index-derivative-contracts-from-december-30-2025
- Sahi, lot sizes 2026: https://www.sahi.com/blogs/nifty-lot-size-2026-bank-nifty-sensex
- TradePulse, lot sizes: https://www.trade-pulse.in/glossary/lot-size
- Univest, F&O rules 2026: https://univest.in/blogs/sebi-fo-rules-2026-lot-size-weekly-expiry-margin-stt-changes
- fiianddiidata, SEBI new F&O rules 2026 (secondary, settlement change): https://fiianddiidata.com/sebi-new-fo-rules-2026/
- Angel One, STT hike from 1-Apr-2026: https://www.angelone.in/news/market-updates/stt-hike-on-f-o-trade-effective-today-april-1-check-revised-stt-on-nifty-50-lot
- ICICIdirect, STT changes Budget 2026: https://www.icicidirect.com/ilearn/futures-and-options/articles/stt-changes-in-budget-2026-what-f-o-traders-should-know
- NSE equity derivatives margins page: https://www.nseindia.in/static/products-services/equity-derivatives-margins
- IANS, SEBI reviewing expiry settlement after CAS: https://ianslive.in/sebi-reviewing-derivatives-expiry-settlement-framework-after-cas-rollout-chairman-pandey--20261003150621
- NewsBytes, closing auction rules for derivatives: https://www.newsbytesapp.com/news/business/sebis-tuhin-kanta-pandey-announces-closing-auction-rules-for-derivatives/tldr
- CNBC-TV18 via TradingView, settlement guidelines timing: https://www.tradingview.com/news/cnbctv:3d840c215094b:0/
- SEBI press release, FY22-24 F&O study: https://www.sebi.gov.in/media-and-notifications/press-releases/sep-2024/updated-sebi-study-reveals-93-of-individual-traders-incurred-losses-in-equity-fando-between-fy22-and-fy24-aggregate-losses-exceed-1-8-lakh-crores-over-three-years_86906.html
- SEBI study, profitability of individual traders FY25-FY26 (Aug-2026): https://www.sebi.gov.in/sebi_data/attachdocs/aug-2026/1787233506209.pdf
- NSE Market Pulse Sep-2026: https://nsearchives.nseindia.com//web/mediaattachment/2026-09/Market_Pulse_September_2026_Final.pdf
- NSE India VIX white paper (copy): https://kite.trade/forum/uploads/editor/70/vxgewoop7qn5.pdf
- Hora (2025), VRP from Nifty options, Economic Sciences: https://economic-sciences.com/index.php/journal/article/download/356/299/644
- Gatheral and Jacquier, Arbitrage-free SVI volatility surfaces (abstract): https://arxiv.org/abs/1204.0646
- Goodreturns, 4-Jun-2024 Nifty fall: https://www.goodreturns.in/news/black-tuesday-the-real-reason-why-sensex-fell-6-230-points-nifty-dropped-1-983-pts-on-june-4-1350209.html
- Business Standard, India VIX 86.63 (24-Mar-2020): https://www.business-standard.com/amp/article/markets/covid-19-impact-india-vix-touches-86-63-level-breaches-2008-peaks-120032400788_1.html
- Business Standard, India VIX biggest one-day jump (7-Apr-2025): https://www.business-standard.com/markets/news/india-vix-logs-biggest-single-day-jump-signals-rocky-road-ahead-125040701001_1.html
- Oxford Business Law Blog, Jane Street expiry-day case: https://blogs.law.ox.ac.uk/oblb/blog-post/2025/07/jane-street-and-expiry-day-trap-unpacking-sebis-crackdown-algorithmic
- NSE working paper on OI/volume in stock options: https://nsearchives.nseindia.com/content/research/Paper81.pdf
- Agarwal, Ghosh, Prabhala, Zhao, "Animal Spirits on Steroids" (AEA 2026 programme): https://www.aeaweb.org/conference/2026/program/paper/StD8aadb
- Chhimwal, Pandey, Pandey (2025), multiple index expiry effects, RePEc: https://ideas.repec.org/a/kap/revdev/v28y2025i3d10.1007_s11147-025-09221-8.html
- Gavhale (2025), F&O expiry vs first-day SIPs: https://arxiv.org/html/2507.04859v2
- Nifty 50 Arbitrage Index factsheet: https://archives.nseindia.com/content/indices/Factsheet_Nifty_50_Arbitrage_Index.pdf
- PrimeInvestor, how arbitrage funds deliver returns: https://primeinvestor.in/reports/how-do-arbitrage-funds-deliver-returns/
- Tapetide, participant-wise OI: https://tapetide.com/insight/participant-wise-open-interest
- DhanHQ Ruby gem docs, ExpiredOptionsData: https://www.rubydoc.info/gems/DhanHQ/DhanHQ/Models/ExpiredOptionsData
- Dhan support, expired options data / rolling option API: https://dhan.co/support/platforms/dhanhq-api/do-dhan-provides-expired-options-data-via-the-api-s/ and https://dhan.co/support/platforms/dhanhq-api/can-i-fetch-ohlc-data-for-a-fixed-option-strike-throughout-the-entire-trading-session-using-the-rolling-option-data-api/
- NSE data pricing, domestic (Mar-2026): https://nsearchives.nseindia.com//web/mediaattachment/2026-03/NSE_Pricing_file_-_Domestic_clients_20260309171343.pdf
- NSE data pricing, international (Mar-2026): https://nsearchives.nseindia.com//web/mediaattachment/2026-03/NSE_Pricing_file_-_International_clients_20260309171502.pdf
- TrueData market data API page: https://www.truedata.in/products/marketdataapi
- Kite forum, historical index options data vendors: https://kite.trade/forum/discussion/14807/historical-data-of-index-options-data

Identified but NOT opened (blocked; contents unverified): SSRN 7733420 (Angarkhe, VRP in Nifty options), SSRN 6876580 (Pillai, VRP backtest with frictions), SSRN 6747280 (Pillai, delta-neutral strategies 2019-2024), SSRN 6530119 (Agarwal Y., VRP anatomy), SSRN 7722539 (Mathurawale and Sharma, 0DTE straddle), ScienceDirect S1059056020301222 ("Dynamics of variance risk premium: Evidence from India").
