# 07 - Portfolio Construction, Sizing, Risk Model, Limits, Execution and TCA

Spec section for BharatTerminal. Status: research draft, 2026-12-08. Author: research agent "portfolio-risk".
Conventions: all weights are fractions of book NAV (INR). "bps" = 1e-4. "ADV" = 20-day median traded value in INR unless stated. Times are IST. Items marked UNVERIFIED were not confirmed from a page opened during this research and must be checked before go-live. Market-structure facts below were checked against pages dated up to 2026-12-07; the closing auction regime changed on 2026-12-07 (yesterday), so re-check NSE circulars at build time.

---

## 1. Decisions (read first)

| ID | Decision | Rationale |
|---|---|---|
| D1 | Primary book = long/short equity, market- and sector-neutral. Longs held in the cash market (delivery). Shorts expressed only through single-stock futures (SSF) on F&O-eligible names, plus NIFTY/BANKNIFTY index futures as a residual beta hedge. A long-only variant (cash longs + optional index-futures overlay) runs on the same optimiser with the short leg switched off. | Stock borrowing (SLB) is too thin for systematic shorting (UNVERIFIED liquidity, treat SLB as out of scope v1). Longs via futures pay roll STT every month (see 4.3), so cash is cheaper for longs and futures are the only practical short. |
| D2 | Optimiser = single-period convex optimisation (SPO) solved daily with cvxpy, following Boyd et al. (2017) structure: alpha minus risk minus transaction cost minus holding cost, with hard constraints. Alpha is pre-processed into a Garleanu-Pedersen "aim" (decay-weighted) forecast so SPO approximates multi-period behaviour. Multi-period (MPO, H=2-5) is a v2 option behind a flag. | SPO with a well-calibrated cost term captures most of the value; Boyd et al. report that the trade-cost multiplier is the critical knob and that MPO with H=2 is not expected to add much. |
| D3 | Risk model = in-house Barra-style fundamental factor model "BT-IND1" (daily, ~700-stock coverage, ~500-stock estimation universe) with USE4S-style half-lives, eigenfactor and volatility-regime adjustments, Bayesian-shrunk specific risk. A 20-factor PCA statistical model runs alongside as a challenger and missing-factor alarm. | Fundamental models give interpretable neutrality constraints (sector, beta, size, PSU, FX/oil sensitivity); PCA catches what they miss. |
| D4 | Sizing = volatility targeting at the book level (target 8% annualised ex-ante for the neutral book, 15% tracking error cap for the long-only variant) with a fractional-Kelly ceiling of 0.30 x Kelly. Never full Kelly. | Kelly is extremely sensitive to mean estimation errors (MacLean-Thorp-Ziemba: ~20:2:1 importance of mean vs variance vs covariance errors). |
| D5 | Drawdown control = Grossman-Zhou style exposure multiplier with floor at 80% of the high-water mark, plus hard kill thresholds (Section 8). No per-name automatic stop-losses in the systematic factor book. | GZ is the optimal CRRA policy under a max-drawdown constraint; stop-losses on individual names fight the alpha model. |
| D6 | Rebalance daily, execution window 14:30-15:30 continuous session (VWAP/POV) for v1. v1.1 adds participation in the NSE Closing Auction Session (CAS, 15:30-15:40, live since 2026-12-07) for the cash leg of F&O-eligible names, with the futures hedge executed 15:40-15:45 after the CAS print. | The official close of F&O-eligible stocks is now the CAS equilibrium price, which is the natural benchmark for a daily book. CAS liquidity is new and unproven; gate behind TCA evidence. |
| D7 | Never send unprotected market orders. Every child order is a limit order with an explicit price, including "marketable limits" capped by an MPP-style band. | Brokers convert API market orders to Market Price Protection orders anyway (Fyers, Zerodha); CAS forbids SL/IOC; F&O pre-open converts market orders to limits. |
| D8 | Transaction cost model = explicit fee table (statutory) + half-spread + power-law impact (exponent 0.5 prior, 0.6 alternative) calibrated monthly from own fills. The same function is used in the optimiser, backtester, pre-trade estimate and TCA. | One cost model, one source of truth; feedback loop in Section 7. |
| D9 | All exchange parameters that change (tick sizes, lot sizes, freeze quantities, price bands, MWPL/ban list, margins) are loaded daily from exchange files, never hard-coded. | Freeze limits for index derivatives changed at least on 2026-03-02, 2026-04-01, 2026-07-01, 2026-09-01, 2026-10-05, 2026-11-02 and 2026-12-01. |

---

## 2. Cost model (shared by optimiser, backtest, pre-trade, TCA)

### 2.1 Explicit costs (statutory, per side, as fraction of traded value)

Source: Zerodha charges page (retrieved 2026-12-07) and Budget 2026 STT change effective 2026-04-01. Brokerage for an institutional account is negotiated; use a config value.

| Component | Equity delivery | Stock/index futures | Options (premium) |
|---|---|---|---|
| STT | 0.10% buy and sell | 0.05% sell side only (was 0.02% before 2026-04-01) | 0.15% sell side on premium; 0.15% of intrinsic on exercise |
| NSE transaction charge | 0.00307% | 0.00183% | 0.03553% of premium |
| SEBI fee | INR 10 per crore (0.0001%) | same | same |
| Stamp duty | 0.015% buy side | 0.002% buy side | 0.003% buy side |
| GST | 18% on (brokerage + transaction charge + SEBI fee) | same | same |
| Brokerage | config `brokerage_bps[segment]` | config | config (per order) |

Derived round trips (ex-brokerage): cash delivery ~ 20 + 1.5 + 0.61 + 0.02 + GST(0.11) ~ 22.2 bps. Futures ~ 5 + 0.2 + 0.37 + GST(0.07) ~ 5.6 bps. A monthly roll of a futures position = one buy + one sell = one futures round trip, so holding any futures position costs ~ 12 x 5.6 = ~67 bps/yr in explicit cost before spreads (this is the "roll tax").

Implementation: `explicit_cost(segment, side, notional)` returns INR; a pure function with a versioned fee table `fees_YYYYMMDD.yaml` and an effective-date lookup so backtests before 2026-04-01 use STT 0.02%/0.10% (futures/options) and earlier eras use their own tables (historical fee table is an open item: Q3).

### 2.2 Implicit costs

Per name i, trade of signed weight z_i (fraction of NAV), NAV = A (INR), daily vol sigma_i, ADV_i (INR):

```
cost_i(z_i) = (e_i + s_i/2) * |z_i|  +  Y_i * sigma_i * sqrt(A / ADV_i) * |z_i|^(3/2)
```

- e_i = explicit cost fraction for that segment and side (2.1), s_i = quoted spread fraction (time-weighted, 20-day median of 1-minute snapshots in the execution window).
- The second term is the square-root law, I = Y sigma sqrt(Q/V), written in NAV units: Q/V = |z_i| A / ADV_i, cost in NAV = |z_i| * Y sigma sqrt(|z_i| A/ADV_i). This is exactly the Boyd et al. / cvxportfolio form b sigma |x|^(3/2) V^(-1/2) with b = Y.
- Prior: Y = 0.8 for NIFTY 100 names, 1.0 for the rest; exponent 3/2 (square root). Literature spread of the participation exponent is 0.4-0.6 (Bouchaud et al. review table: 0.6 Almgren et al. 2005, 0.5-0.6 Toth 2011, 0.53 Bacry 2015, 0.5 Bucci 2018). Almgren, Thum, Hauptmann, Li (2005) reject 0.5 in favour of 0.6 for temporary impact (eta = 0.142, permanent gamma = 0.314 on US data). Keep exponent as a config `impact_exponent` in {1.5, 1.6} (cost exponent = 1 + participation exponent) and select by TCA.
- No Indian metaorder study of the square-root law was found in the sources opened (UNVERIFIED for India); the prior must be replaced by own-fill calibration after 3 months (Section 7.3). Cross-check: NSE uses impact cost <= 0.50% for 90% of observations for a INR 10 crore basket as a NIFTY 50 eligibility test, so for NIFTY 50 names a INR 10 crore order should cost < 50 bps one-way at the touch; use NSE published impact cost per stock as a sanity bound on s_i.
- Residual impact: ~2/3 of peak impact persists to end of day (Bouchaud et al. Table 4: 0.5-0.7 single-day). Backtester applies 2/3 of impact as a permanent price shift for the next day's mark when simulating our own trading (capacity runs only).

---

## 3. Optimiser formulation (cvxpy-ready)

### 3.1 Notation

- n names in the tradable universe U (cash-tradable, ~700). F subset of U = F&O-eligible names (SSF available, roughly 200-220 in 2026, UNVERIFIED count - load from contract master).
- Current holdings: c0 (cash-equity weights, c0 >= 0), f0 (SSF weights, signed; f0_i = 0 for i not in F), h0 (index future weights, vector over {NIFTY, BANKNIFTY}).
- Decision variables: c (n), f (n, masked to F), h (2). Trades: dc = c - c0, df = f - f0, dh = h - h0.
- Net single-name exposure x = c + f. Index futures enter the factor exposure via their constituent loadings: X_idx (n x 2) = index constituent weights.
- Total exposure vector for risk: x_tot = x + X_idx h.
- Risk model: Sigma = B F B' + D, B (n x K) exposures, F (K x K), D = diag(d_i^2).
- alpha (n): aim-adjusted expected residual return over the next day (3.3).

### 3.2 Problem

```
maximize   alpha' x
           - gamma_risk  * ( || L_F' B' x_tot ||^2 + || D^(1/2) x_tot ||^2 )         # F = L_F L_F'
           - gamma_trade * sum_i [ k1c_i |dc_i| + k2c_i |dc_i|^1.5 ]                 # cash leg costs
           - gamma_trade * sum_i [ k1f_i |df_i| + k2f_i |df_i|^1.5 ]                 # SSF costs
           - gamma_trade * sum_j [ k1h_j |dh_j| ]                                    # index futures (linear only)
           - gamma_hold  * ( sum_i r_i |f_i| + sum_j r_j |h_j| )                     # roll tax + basis drag
subject to
  c >= 0                                       (no cash shorting)
  f_i = 0                for i not in F
  f_i <= 0               if config.shorts_only_via_futures (default: f allowed both signs but
                                               longs-via-futures penalised by r_i)
  |f_i| <= |f0_i|        for i in ban list or FutEq OI/MWPL >= 0.85 (can only reduce)
  sum(x_tot)  in [-net_max, net_max]           (net exposure)
  beta' x_tot in [-beta_max, beta_max]          (predicted beta, from B column "Beta" or regression beta)
  ||x||_1 + ||h||_1 <= gross_max
  |x_i| <= pos_max_i = min(pos_cap, liq_cap * ADV_i / A)
  |dc_i| + |df_i| <= part_max * ADV_i / A      (daily participation cap)
  for each sector s: |sum_{i in s} x_tot_i| <= sector_net_max ; sum_{i in s} |x_i| <= sector_gross_max
  for each style factor k: |B_k' x_tot| <= style_max_k
  x_tot' Sigma x_tot <= (1.2 * sigma_target_daily)^2     (hard risk cap; soft target via gamma_risk)
  margin(f, h) + sum(c) <= 1 - cash_buffer      (capital/margin constraint, see 3.5)
  turnover: ||dc||_1 + ||df||_1 <= turnover_max_daily
```

cvxpy notes:
- Use `cp.power(cp.abs(z), 1.5)` (DCP-convex, power cone). Solver order: CLARABEL -> ECOS -> SCS (fallback, eps 1e-6). MOSEK if licensed.
- Factor risk as `cp.sum_squares(LF.T @ (B.T @ x_tot))` with precomputed Cholesky of F; never form the dense n x n Sigma.
- Coefficients (NAV units): k1c_i = e_cash_i + s_i/2, k2c_i = Y_i sigma_i sqrt(A/ADV_i); same for futures with futures spread/ADV. r_i = annual roll cost (2 x futures one-side explicit + 2 x half calendar-spread + expected basis cost) / 252, ~ 0.3-0.4 bps/day.
- Make `alpha`, `k1*`, `k2*`, `r`, bounds `cp.Parameter`s so the problem is compiled once and re-solved daily (DPP-compliant).
- Infeasibility handling: if infeasible, relax in this order and log each step: (1) turnover_max_daily x2, (2) style_max x1.5, (3) sector_net_max x1.5, (4) solve "reduce-risk-only" problem: minimise risk + costs subject to only position and ban constraints. Never relax ban, position, participation or margin constraints.

### 3.3 Alpha-to-weights mapping

1. Signal s_ik (raw) per alpha k -> cross-sectional z-score within estimation universe, winsorised at +-3, neutralised to industry and the risk model's style factors that the alpha is not meant to bet on.
2. Grinold scaling: alpha_ik = IC_k * omega_i * z_ik, where omega_i = residual (specific) daily vol from BT-IND1 and IC_k = out-of-sample rank IC at the alpha's native horizon, shrunk 50% toward zero for the first 12 months of live trading.
3. Horizon conversion: if alpha k predicts h_k days ahead with exponential decay rate phi_k per day (phi_k = ln2 / half-life_k), the one-day aim-adjusted alpha is alpha_ik * 1/(1 + phi_k * a/gamma) per Garleanu-Pedersen eq. 15 (slow-decaying signals keep more weight when trading is costly). Practical v1: a/gamma estimated from the realised partial-adjustment rate of the live book; initial value 0.2.
4. Combine: alpha_i = sum_k w_k alpha_ik, weights w_k from out-of-sample IR, capped at 40% per alpha family.
5. Transfer coefficient monitoring: TC = corr(optimal unconstrained active weights Sigma^-1 alpha, realised weights), computed daily; alert if 20-day mean TC < 0.3 (constraints are eating the alpha; Clarke, de Silva, Thorley 2002).

### 3.4 Default parameters (neutral book, v1)

| Parameter | Value | Note |
|---|---|---|
| gamma_risk | calibrate so ex-ante vol ~ target; start at 5 (in daily-return units scaled to NAV) | sweep log-grid 0.1-1000 like Boyd et al. |
| gamma_trade | 6 (sweep 1-12) | Boyd et al. best ~5-6 on their data; critical knob |
| gamma_hold | 1 (sweep 0.1-100) | Boyd et al. found large hold multipliers regularise shorts |
| net_max | 0.05 | |
| beta_max | 0.05 | |
| gross_max | 1.6 (80/80) | capital and margin bound, see 3.5 |
| pos_cap | 0.03 long, 0.02 short | short smaller because of squeeze/gap risk |
| liq_cap | 0.30 x ADV (i.e. 3 days at 10% participation) | |
| part_max | 0.10 x ADV per day | |
| sector_net_max | 0.04 | NSE sector level |
| sector_gross_max | 0.30 | |
| style_max | 0.15 (in factor-std units) for Size, Beta, Momentum, Value, Liquidity, Residual Vol; 0.10 for PSU, FX, Oil | |
| turnover_max_daily | 0.20 one-way | expected realised 0.05-0.10 |
| cash_buffer | 0.10 of NAV | margin shocks (H4) |

Long-only variant: c >= 0, f = 0 except optional h <= 0 overlay; replace net/beta constraints with active constraints vs NIFTY 500 benchmark weights w_b: risk term on (x - w_b), active position |x_i - w_b_i| <= 0.02, tracking error cap 15% annual hard / 4-8% target.

### 3.5 Margin and capital constraint

- Cash longs consume capital 1:1. SSF and index futures consume initial margin m_i * |f_i| where m_i = (SPAN + exposure margin) / notional from the daily NSE Clearing SPAN risk parameter file (typical 15-40% of notional, UNVERIFIED range).
- Pledged long holdings can count as collateral after haircut; the share of cash vs non-cash collateral rules (50:50) are UNVERIFIED for 2026 - model as config `collateral_haircut_i` and `min_cash_collateral_frac` (default 0.5).
- Constraint (linearised): sum(c) + sum_i m_i |f_i| + sum_j m_j |h_j| - sum_i haircut_adj_i * c_i * pledge_flag <= 1 - cash_buffer.
- Futures carry: short SSF positions earn the futures premium (approximately funding rate minus dividend yield over the contract) as the contract converges to spot; long cash ties up capital. Backtester must model futures P&L on futures prices (not spot) so basis convergence is captured.

### 3.6 Post-processing (discrete lots and shares)

1. Cash: round shares to integers; drop trades below max(INR 25,000, 0.5 bps NAV).
2. SSF: round to lot multiples using a greedy tracking-error minimiser: start with floor/ceil candidates per name, choose the combination minimising (x_round - x*)' Sigma (x_round - x*) via coordinate descent over at most 3 passes. Lots sizes from daily contract master.
3. Re-check all hard constraints after rounding; if violated, re-solve with rounded futures fixed as parameters.

### 3.7 Rebalancing frequency and no-trade region

- Daily solve at 14:15 using data to 14:10 plus alpha computed overnight; trade list released 14:25.
- The L1 cost term creates a no-trade region automatically; do not add a separate band rule other than the dust filter in 3.6. Expect most names to sit inside the region on any day (target realised one-way turnover 5-10%/day for fast alphas, 1-3%/day for slow).
- Event overrides: corporate action days (splits, bonus, demerger) freeze trading in that name unless the data layer has produced adjusted prices and the futures contract has been adjusted (F&O pre-open also excludes futures with corporate actions that day).

---

## 4. Sizing rules

### 4.1 Volatility targeting
- sigma_hat = max(sigma_model, 0.5*sigma_model + 0.5*sigma_realised_63d) for the current book (de-risk on whichever is higher).
- Exposure scale s_t = clip(sigma_target / sigma_hat, 0.25, 1.5), smoothed: s_t = 0.8 s_{t-1} + 0.2 s_t_raw. Implemented by scaling gross_max and the risk cap, not by post-hoc scaling weights (keeps costs consistent).

### 4.2 Fractional Kelly ceiling
- Kelly weights f* = Sigma^-1 mu (log-optimal for lognormal approximation). Ceiling: book exposure <= 0.30 * f* in risk terms, i.e. ex-ante Sharpe-implied Kelly vol = SR_hat; target vol must satisfy sigma_target <= 0.30 * SR_hat (annualised). With SR_hat = 1.5 (net, shrunk), the cap is 45% vol, so the 8% target is far inside it; the rule matters only for concentrated sleeves (event/options).
- Rationale (MacLean, Thorp, Ziemba): half Kelly has 0.89 probability of doubling before halving vs 0.67 for full Kelly in their blackjack example; Kelly bets are very sensitive to errors in means. Fraction alpha of Kelly corresponds to power utility with delta = 1 - 1/alpha (half Kelly = delta -1).

### 4.3 Long-short instrument choice (India)
- Longs: cash (no roll cost, 22 bps round trip explicit). Longs via SSF only when the name is F&O and the expected holding period < 10 trading days, because then the 5.6 bps futures round trip beats 22 bps cash despite the roll tax. Encoded automatically through k1 and r in the objective if f is allowed both signs.
- Shorts: SSF only. Roll window: from T-5 to T-2 trading days before expiry, roll when next-month volume > current-month volume or at T-2 at latest; use calendar spread orders where the broker supports them, else leg in with the far leg first. No SSF position may be held into the final 60 minutes of expiry day (stock derivatives are physically settled; UNVERIFIED that this remains universal in 2026 - treat as true).
- Expiry day: verify monthly expiry weekday from contract master (UNVERIFIED in sources opened). On expiry day, expiring stock derivatives trade to 15:45; expiring index derivatives stop at 15:30 (from 2026-12-07).
- Ban period: MWPL = min(15% of free float, 65 x average daily delivery value in share terms), with a floor; ban when delta-based FutEq OI >= 95% of MWPL, exit below 80%; checked at least four times intraday at random times. During ban only position-reducing trades. Model: P(ban within 5 days) = logistic(FutEq/MWPL, 5-day trend); if > 0.3, cap |f_i| at current level.

### 4.4 Drawdown control (Grossman-Zhou)
- Peak M_t = running max of NAV; floor = alpha_dd * M_t with alpha_dd = 0.80.
- Exposure multiplier m_t = clip( (W_t - alpha_dd M_t) / ((1 - alpha_dd) M_t), 0.25, 1.0 ). At 5% drawdown m = 0.75; at 10% m = 0.50; at 15% m = 0.25 (floor; the kill rule in 8 flattens at 15%).
- Book exposure = s_t (vol target) * m_t. Re-risking is automatic as W rises toward M (GZ property: risky holding proportional to the cushion W - alpha M).
- Strategy-sleeve level: same rule with alpha_dd = 0.85 on each sleeve's notional P&L track (sleeve capital allocation shrinks, not the sleeve's internal weights).

### 4.5 Risk budgeting across sleeves
- Sleeve risk budget b_k (fractions summing to 1). Allocation solves equal-risk-contribution with tilts: RC_k = w_k (Sigma_sleeve w)_k / (w' Sigma_sleeve w) = b_k, where Sigma_sleeve is the 252-day EWMA (half-life 126d) covariance of sleeve returns, Ledoit-Wolf shrunk to constant correlation. Re-solve monthly; max sleeve weight change 25% per month.

---

## 5. Risk model build (BT-IND1)

### 5.1 Universes
- Coverage universe: all NSE-listed stocks with >= 120 trading days of history, price >= INR 10, ADV >= INR 50 lakh (~700-900 names).
- Estimation universe (ESTU): top 500 by free-float market cap among names traded on >= 90% of days over 6 months (mirrors NIFTY 500 style screens), excluding names in ASM/GSM surveillance stage >= 2 (UNVERIFIED stage naming; load surveillance lists). Free float = shares x price x IWF following NSE index methodology (promoter, strategic, government-strategic, locked-in holdings excluded).

### 5.2 Factors
1. Country (market) factor: intercept, cap-weighted.
2. Industry factors: NSE industry classification (NSE "Sector" level, ~22 sectors; UNVERIFIED exact count) with merge rule: any industry with fewer than 8 ESTU names or effective count (1/sum w^2 of sqrt-cap weights) < 5 is merged into its parent macro-sector. AMFI classification used as fallback mapping for missing names. Multi-segment firms: single classification v1.
3. Style factors (descriptor -> factor; all descriptors standardised then combined, then factor re-standardised):

| Factor | Descriptors (our spec) |
|---|---|
| Beta | 252-day regression of excess return on cap-weighted ESTU return, half-life 63d |
| Size | ln(free-float market cap) |
| Nonlinear size | cube of Size, orthogonalised to Size (cap-weighted WLS), winsorised |
| Momentum | sum of log excess returns over t-252..t-21, exponential weights half-life 126d |
| Short-term reversal | sum of log returns t-21..t-1 (risk factor only, not neutralised by default) |
| Residual volatility | 0.74 DASTD (252d, half-life 42d) + 0.16 CMRA (12-month cumulative range) + 0.10 HSIGMA (residual vol of beta regression); weights as commonly documented for USE4 (UNVERIFIED), orthogonalised to Beta and Size |
| Liquidity | 0.35 STOM + 0.35 STOQ + 0.30 STOA (log of share turnover over 21/63/252 days, scaled per month); orthogonalised to Size |
| Value | book-to-price (latest consolidated, 45-day reporting lag) |
| Earnings yield | 0.5 trailing E/P + 0.5 cash-earnings/P (forecast E/P if broker consensus available) |
| Growth | 5y sales growth and 5y EPS growth (regression slope / mean) |
| Leverage | 0.4 market leverage + 0.4 book leverage + 0.2 debt/assets (exclude banks/NBFCs: set to 0 and rely on industry factor) |
| Quality/profitability | ROE (TTM), gross profitability, accruals (negative), 50/30/20 |
| Dividend yield | trailing 12m dividend / price |
| PSU (state ownership) | government holding fraction (0-1) from shareholding pattern |
| Promoter pledge | pledged shares / promoter holding |
| FII ownership | FPI holding fraction, and its 1-quarter change (two descriptors combined 50/50) - candidate |
| INR sensitivity | 252-day beta to USDINR daily change, orthogonalised to market - candidate |
| Crude sensitivity | 252-day beta to Brent (INR terms) daily change, orthogonalised - candidate |

Candidate factors (FII, INR, Crude) are retained only if, over the trailing 5 years, mean |t-stat| of daily factor return > 1.5 and factor exposure stability (month-on-month cross-sectional correlation of exposures) > 0.80 (USE4 note: stability > 0.90 desirable, < 0.80 too unstable). The March 2026 episode (Brent up ~60% Feb-28 to Mar-30, INR record low ~94.83, banks -16% to -20% in a month) is the motivating case for INR and Crude factors.

### 5.3 Standardisation and regression (daily)
- Descriptor standardisation: cap-weighted mean 0, equal-weighted std 1 over ESTU; winsorise to +-3 std; descriptors beyond +-10 std treated as data errors and set to missing (UNVERIFIED threshold; USE4 removes "more extreme" values without stating the number in the excerpt read).
- Missing descriptors: impute from industry-size cross-sectional regression on non-missing names.
- Cross-sectional WLS: r_it = f_country + sum_j X_ij f_j(industry) + sum_k X_ik f_k(style) + u_it, weights w_i = sqrt(free-float cap_i) (specific variance assumed inversely proportional to sqrt cap), constraint sum_j capw_j f_j(industry) = 0. Solve with constrained least squares (KKT or reparameterisation). Returns: total returns adjusted for corporate actions, excess of 91-day T-bill.
- Outlier returns: winsorise r_it at +-5 robust std for estimation only (store raw).
- Output per day: factor returns f_t (K), specific returns u_it.

### 5.4 Factor covariance
- EWMA of daily factor returns: volatility half-life 84 trading days, correlation half-life 504 days, Newey-West lags 5 (vol) and 2 (corr) - USE4S parameters. Long-horizon variant (USE4L-like: vol 252d, VRA 168d) kept for capacity and stress use.
- Eigenfactor risk adjustment: simulate M = 1000 factor return histories from the estimated F, re-estimate, measure bias of each eigenfactor's predicted variance, scale eigenvalues by gamma(k) = a*(v(k)-1)+1 with a = 1.4 (USE4 scaled variant); production applies the simulated adjustment.
- Volatility regime adjustment (VRA): cross-sectional bias statistic B_t^F = sqrt( (1/K) sum_k (f_kt / sigma_kt)^2 ); lambda_F = sqrt( EWMA_{half-life 42d}( (B_t^F)^2 ) ); F_adj = lambda_F^2 F.

### 5.5 Specific risk
- Time-series: EWMA of u_it^2, half-life 84d, Newey-West lags 5 with autocorrelation half-life 252d.
- Structural model for names with < 252 days of history or poor fit: ln(sigma_i) regressed cross-sectionally on industry and style exposures (incl. Size, Liquidity, Residual vol) over names with good history; blend weight gamma_i = min(1, max(0, (h_i - 60)/120)) * min(1, exp(1 - robust_ratio_i)) (UNVERIFIED exact USE4 form; use as our spec).
- Bayesian shrinkage toward size-decile mean (10 deciles, UNVERIFIED decile count): sigma_SH_i = v_i sigma_bar(s_i) + (1 - v_i) sigma_i, v_i = q |sigma_i - sigma_bar(s_i)| / ( Delta_sigma(s_i) + q |sigma_i - sigma_bar(s_i)| ), q = 0.1, Delta_sigma(s) = cross-sectional std of sigma within decile s. sigma_bar is cap-weighted.
- Specific VRA: same as 5.4 with specific returns standardised by predicted specific vol, cap-weighted, half-life 42d.
- Event floor: on known event days (results, index rebalance, F&O ban entry, block deal) floor d_i at 1.5x its normal value for that day.

### 5.6 Statistical challenger model (PCA)
- Daily: EWMA (half-life 126d) correlation matrix of 504 days of residualised returns (after removing country factor) for ESTU; K_pca = 20 (or chosen by eigenvalue-ratio test, capped 30). Specific variance = residual variance, Bayesian-shrunk as in 5.5.
- Alarms: (a) portfolio ex-ante vol (PCA) / ex-ante vol (BT-IND1) > 1.25 for 3 consecutive days; (b) any PCA eigenfactor with portfolio exposure contributing > 20% of PCA risk and correlation < 0.5 to every fundamental factor return -> "missing factor" ticket.

### 5.7 Shrinkage estimators (where used)
- Small covariance matrices (sleeves, index futures hedging, sector baskets): Ledoit-Wolf linear shrinkage to constant correlation (delta* = kappa/T, kappa = (pi - rho)/gamma, clipped to [0,1]).
- Validation benchmark for full-stock covariance: Ledoit-Wolf analytical nonlinear shrinkage (kernel estimate of spectral density + Hilbert transform, bandwidth h = n^-1/3; PRIAL ~97% vs 50% for linear in their p=200, n=600 simulation; ~1000x faster than QuEST). Run monthly; compare minimum-variance portfolio realised vol vs BT-IND1.

### 5.8 Risk model validation (monthly report, acceptance gates)
- Bias statistic per test portfolio: b = std( r_t / sigma_t ) over rolling 12 months (T ~ 252); pass band [1 - sqrt(2/T), 1 + sqrt(2/T)] ~ [0.91, 1.09]. Test portfolios: 100 random long-short, each factor-mimicking portfolio, minimum-variance, the live book, the optimiser's unconstrained portfolio.
- Q-statistic (mean of log-likelihood loss) BT-IND1 vs PCA vs nonlinear-shrinkage sample covariance; BT-IND1 must not be worst on the live book over 6 months.
- Factor stability > 0.80 monthly for all styles; VIF < 5 among styles.

---

## 6. Risk limits and scenario analysis

### 6.1 Limits table (neutral book; long-only variant in brackets)

| Limit | Soft (alert, optimiser constraint) | Hard (block / auto-reduce) |
|---|---|---|
| Ex-ante vol (annual) | 8% target | 10% (TE: 6% target, 8% hard) |
| Net exposure | +-5% | +-8% (n/a) |
| Predicted beta | +-0.05 | +-0.10 (active beta +-0.10) |
| Gross | 160% | 180% (100% + 20% overlay) |
| Single name long | 3% | 4% (active +-2% / 3%) |
| Single name short | 2% | 3% |
| Top-10 names gross | 25% | 30% |
| Sector net | +-4% | +-6% |
| Sector gross | 30% | 35% |
| Style factor exposure | +-0.15 std | +-0.25 std |
| Business group exposure (Adani, Tata, etc. by promoter group) | net +-5%, gross 12% | net +-7%, gross 15% |
| Days to liquidate (at 10% ADV) | name <= 3d; book 90% <= 2d | name <= 5d |
| Non-F&O (circuit-band) names gross | 25% | 35% |
| 1-day 99% FHS VaR | 1.3% NAV | 1.6% NAV |
| 1-day 97.5% FHS CVaR (ES) | 1.6% NAV | 2.0% NAV |
| Worst historical stress (6.3) | 6% NAV | 8% NAV |
| Worst hypothetical stress (6.4) | 8% NAV | 10% NAV |
| Margin utilisation (IM / available collateral) | 60% | 75% |
| SSF in names with FutEq OI/MWPL > 85% | no increase | force reduce if banned and squeeze model > 0.5 |
| Option sleeve (if any) net vega / gamma | config | config |

### 6.2 VaR / CVaR
- Method: filtered historical simulation (FHS) on factor + specific returns. For each factor k: standardise historical f_kt by its EWMA vol (lambda = 0.94, i.e. half-life ~11d) to get z_kt; scenario = z_kt * sigma_k,today. Specific: standardise u_it by its EWMA vol, rescale by today's d_i, bootstrap specific shocks in blocks of 5 days by date (keep cross-sectional dependence).
- Window: 1,000 trading days (~4 years) + a fixed stressed window set {2008-01-01..2009-03-31, 2013-05-15..2013-09-15, 2020-02-15..2020-05-15, 2026-02-20..2026-04-15} always appended.
- Horizons: 1-day and 5-day (5-day by overlapping 5-day sums, not sqrt scaling).
- Plain historical simulation (no filtering) and parametric (factor model, Cornish-Fisher) run in parallel for reporting.
- Liquidity-adjusted VaR (LVaR): add per name the cost of exiting in days-to-liquidate under stressed spread (3x) and half ADV; for non-F&O names add lock-limit gap: position x band x P(locked) where P(locked) is the empirical frequency of closing at band in the name over 2 years.
- Backtesting: Kupiec POF and Christoffersen independence on 250-day window; > 4 exceptions at 99% = amber, > 9 = red -> recalibrate.

### 6.3 Historical stress scenarios (replay factor and specific returns over window; report P&L, worst day, peak-to-trough)

| ID | Episode | Window (inclusive) | Key facts / source status |
|---|---|---|---|
| S1 | GFC phase 1 (Jan 2008 crash) | 2008-01-08 .. 2008-01-25 | UNVERIFIED (not re-fetched); use data layer |
| S2 | GFC phase 2 (Lehman) | 2008-09-12 .. 2008-11-28 | UNVERIFIED |
| S3 | Taper tantrum / INR crisis | 2013-05-22 .. 2013-09-04 | UNVERIFIED (Bernanke testimony 2013-05-22; INR record low late Aug 2013) |
| S4 | Demonetisation | 2016-11-08 (announcement, evening) .. 2016-12-26 | UNVERIFIED; stress consumption/real-estate/NBFC names |
| S5 | IL&FS / NBFC liquidity shock | 2018-09-14 .. 2018-10-26 | UNVERIFIED; credit-sensitive financials |
| S6 | COVID crash | 2020-02-20 .. 2020-03-24 | UNVERIFIED; market-wide index circuit halts in March 2020 |
| S7 | Adani-Hindenburg | 2023-01-24 .. 2023-02-03 | Verified: 9 group cos lost INR 8.65 trn (45%) in 6 sessions; Adani Ent -35% in 2 days, FPO cancelled 2023-02-01; several group stocks locked at 5% and 10% lower circuits; F&O stocks have no fixed circuit |
| S8 | Small-cap froth correction | 2024-02-08 .. 2024-03-13 | Verified: NIFTY Smallcap 100 -10.1% from 16,692 (2024-02-08) to 15,011 intraday (2024-03-12); SEBI chair "pockets of froth" 2024-03-11 |
| S9 | Election result day | 2024-06-04 (1 day) | UNVERIFIED magnitude; PSU/infra crash day |
| S10 | FPI-exit correction | 2024-09-27 .. 2025-03-04 | Partly verified: mid/small cap indices 20%+ below Sep-2024 highs (BSE SmallCap 250 ~-22% INR); NIFTY fall ~16% (headline only) |
| S11 | US tariff shock | 2025-04-02 .. 2025-04-09 | UNVERIFIED |
| S12 | US-Iran war oil shock | 2026-02-27 .. 2026-03-30 | Verified: NIFTY -11% in March 2026 to 22,331.40 (lowest close in 11+ months); Brent ~+60%; INR record ~94.83; India VIX 13.70 -> 27.89; PSU Bank/Bank/Realty/Pvt Bank/FinServ/Auto -16% to -20%; worst day 2026-03-19 NIFTY -3.26% with HDFC Bank ~-8% on chairman resignation; RBI capped banks' net open USDINR positions at USD 100m (directive 2026-03-27) |
| S13 | RBI hike + oil spike | 2026-10-07 .. 2026-10-08 | Verified: repo +25 bp to 5.50%; Brent ~USD 104; NIFTY -1.64% to 22,231.80 (lowest close since Apr 2025); Midcap 100 -2.53%, Smallcap 100 -2.34%; A/D 660:2950; INR ~96.78 near record 96.96 (May 2026) |

Stress P&L for episodes before a name's listing: use factor-only P&L plus specific shock drawn from the name's industry-size bucket at the 99th percentile.

### 6.4 Hypothetical scenarios (instantaneous, applied to current book)

| ID | Scenario | Shock specification |
|---|---|---|
| H1 | Gap-down open | NIFTY -10% at open; F&O names move beta x -10% + 2 x specific vol; non-F&O names hit lower band and stay locked 3 sessions (cannot exit); index-level circuit breaker halts (10/15/20% thresholds, UNVERIFIED current rules) |
| H2 | Short squeeze | Top 5 short positions +20% in one day (F&O dynamic band allows up to 30% intraday after flexes), FutEq OI > 95% MWPL -> ban, cannot add hedge in same name |
| H3 | Factor crash | Momentum -5 sigma_daily, Short-term reversal +5 sigma, Residual vol +4 sigma in 1 day (Aug-2007-style quant unwind) |
| H4 | Margin shock | Exchange adds 15% additional margin on 20 largest SSF positions (NSE has imposed a 15% margin hike on 18 F&O stocks in the past) and SPAN scan range x1.5; check margin utilisation < 100% with cash_buffer |
| H5 | Liquidity drought | ADV x 0.5, spreads x 3 for 10 days; recompute days to liquidate and LVaR |
| H6 | Macro: INR and crude | USDINR +5%, Brent +30%, 10y G-sec +50 bp, FII-ownership factor -3 sigma |
| H7 | Single-name blow-up | Largest long -40% in one day (governance/fraud), largest short +25% (takeover) |
| H8 | Closing auction dislocation | CAS price of every held F&O name at +-3% band edge against us vs futures close (VWAP 15:15-15:45); measures mark-to-market basis between cash leg (CAS close) and futures leg |
| H9 | Business group contagion | All names of the largest-exposure promoter group -25%, -10% for listed affiliates, as in S7 |

### 6.5 F&O-specific risk
- Daily recompute of exchange margin from the NSE SPAN risk parameter files (replicate the 16-scenario SPAN array per underlying; compare with broker margin; mismatch > 5% -> alert).
- Intraday: re-evaluate margin every 5 minutes on live prices; projected end-of-day margin with H4 shock must stay < 100% of collateral.
- Physical settlement guard: no stock F&O position open after 14:45 on expiry day unless flagged deliverable.
- Expiry day volatility: index derivatives expiring that day stop at 15:30, settlement uses index VWAP 15:00-15:30; stock derivatives settle on VWAP 15:00-15:30 across exchanges (from 2026-12-07). Avoid holding index futures hedges into expiry settlement; roll T-1.

### 6.6 Circuit and gap risk
- F&O stocks: no fixed circuit; dynamic band +-10% initially, flexes of 5%, 5%, 3%, 3%, then 2% steps up to +-30%, cooling-off 15/30/60 minutes (5 minutes if hit in the last 30 minutes), flex needs 50 trades by 10 accounts and 3 members at the band; futures bands flex if either the current-month future or the underlying hits its band.
- Non-F&O stocks: fixed price bands (2/5/10/20% by surveillance category; UNVERIFIED current mapping - load from exchange daily). Positions in names with band <= 5% count double in the non-F&O gross limit.
- CAS band: +-3% around the 15:15-15:30 VWAP reference for eligible stocks; futures get the same +-3% band 15:30-15:45 with no flexing.

### 6.7 Stop-loss and bracket orders - evidence and policy
- Theory: Grossman-Zhou says to scale risk with the cushion, not to exit at fixed per-position levels. Literature on stop-loss rules (Kaminski and Lo, "When do stop-loss rules stop losses?") finds they help only when returns show momentum/regime persistence and hurt under mean reversion (UNVERIFIED - paper not opened in this session).
- Policy: systematic factor/stat-arb book: no automatic per-name stops; instead a "residual shock review" when a name's specific return < -4 x d_i in a day (check news, data error, corporate action) and optional manual exit. Intraday or event sleeves may use stop-limit (SL) orders with limit offset <= 1% (equity) and are covered by their own sleeve drawdown rule. SL orders are not allowed in CAS and are not carried into CAS.

---

## 7. Execution

### 7.1 Market structure facts (verified unless marked)

| Item | Fact (as of 2026-12-08) |
|---|---|
| Cash pre-open (since 2026-09-07) | 09:00-09:05 limit + market order entry; 09:05-09:10 limit only, market orders cannot be modified/cancelled, random close between 09:08 and 09:10; 09:10-09:12 matching; 09:12-09:15 transition to continuous |
| F&O pre-open (since 2025-12-08) | 09:00-09:15 for current-month index and stock futures (plus next-month in last 5 trading days before expiry); no options; skipped for stock futures on corporate-action days; single equilibrium price maximising matched volume, ties by least imbalance then closest to previous close; unmatched limits carry to normal session; market orders become limits at the discovered price; AMO for F&O until 08:58 |
| Continuous session | 09:15-15:30 cash; derivatives 09:15-15:45 (expiring index contracts end 15:30 on expiry day; expiring stock contracts trade to 15:45) |
| Closing Auction Session (from 2026-12-07; earlier version 2026-08-03 .. 2026-12-04 ran 15:15-15:35) | Eligible: securities with derivatives on at least one exchange. 15:30-15:31 reference price (VWAP 15:15-15:30; else LTP; else previous close) and transition; 15:31-15:36 market + limit entry/modify/cancel; 15:36-15:40 limit only, market orders frozen, random close 15:38-15:40; 15:40-15:45 matching. Close = equilibrium price maximising volume; if none, reference price. Band +-3% of reference. Only market and limit orders; no SL, IOC, disclosed-quantity; new icebergs not allowed. Order-level margin applies. From 2027-02-08: unexecuted limit orders within band carry into CAS with original time priority (icebergs carry as fully disclosed unless opted out) |
| Post-close session | 15:50-16:00 cash trades at the closing price |
| Non-F&O closing price | Last-30-minute VWAP retained (UNVERIFIED for post-2026-12-07; CAS applies only to derivative-eligible securities) |
| Derivatives daily close / settlement | Daily closing price = futures VWAP 15:15-15:45. Expiry settlement: index = index computed from constituent VWAPs 15:00-15:30; stock = underlying VWAP 15:00-15:30 across exchanges |
| Futures price band 15:30-15:45 | +-3% around futures reference (VWAP 15:15-15:30), no flexing |
| Tick size, cash and stock futures | < 250: 0.01; 250-1,000: 0.05; >1,000-5,000: 0.10; >5,000-10,000: 0.50; >10,000-20,000: 1.00; >20,000: 5.00. Periodically revised by price; load from security file |
| Index freeze quantities (from 2026-12-01) | NIFTY 1,755 (27 lots); BANKNIFTY 600 (20); FINNIFTY 1,200 (20); MIDCPNIFTY 2,760 (23); NIFTYNXT50 600 (24). Implied lots: 65/30/60/120/25. Revised monthly in 2026 - load daily |
| Stock derivative freeze quantities | Per-underlying from NSE contract file (methodology in NSE/FAOP/73928 chapter 1.9; not read) |
| Market orders via API | Converted to Market Price Protection (MPP) orders by brokers under the retail algo framework (fully applicable 2026-04-01). Zerodha MPP defaults (% of LTP): EQ/FUT < 100: 2%, 100-500: 1%, > 500: 0.5%; OPT < 10: 5%, 10-100: 3%, 100-500: 2%, > 500: 1%. Unfilled remainder rests as a limit at the protection price |
| Order rate | Retail API threshold 10 orders/second per broker framework (Fyers); static IP whitelisting, daily 2FA. Institutional/prop limits depend on broker/exchange membership (UNVERIFIED) |
| Algo controls (SEBI 2012 norms) | Broker-side price-band check, max quantity per order check, exchange kill switch on broker terminals, servers in India |

### 7.2 Order handling rules
1. All child orders are limit orders. Passive: at own-side touch. Marketable: opposite touch + k ticks, k <= min(5 ticks, MPP band). Price always rounded to the instrument tick (buy rounds down, sell rounds up for passive; reverse for marketable within band).
2. F&O slicing: child quantity <= floor(freeze_qty / lot) * lot; also <= 5% of the visible top-5 depth on that side for marketable children. Never rely on broker auto-slice for risk accounting; OMS slices and tags parent ID.
3. Rate limiter: token bucket at 8 orders/s per broker session (80% of the 10 OPS limit), 2 modifications per order per 10 s max; global order-to-trade ratio target < 20 (UNVERIFIED exchange OTR penalty thresholds; SEBI eased OTR norms for options algos in Feb 2026).
4. Pre-trade checks (OMS, before broker): price within exchange band and within 3% of last trade (cash) / 2% (futures); quantity <= freeze and <= 2 x planned child; notional per order <= INR 5 crore; cumulative day notional per name <= planned + 10%; name not in ban for increasing trades; segment open; no duplicate client order ID.
5. Pre-open participation: v1 does not trade the pre-open except to unwind risk (kill/stress) at the open, using limit orders at previous close +- 2% (cash) or within the F&O pre-open.

### 7.3 Schedules

Inputs per parent: Q (shares), ADV-share profile, intraday volume curve u(t) (20-day median per 5-min bucket, separate expiry-day curve), sigma, spread, alpha half-life.

- VWAP (default for v1, alpha half-life >= 3 days): target cumulative fraction = U(t)/U(T) over [14:30, 15:30) using u(t); POV cap 10% of realised bucket volume; catch-up if behind by > 10% of parent; finish with marketable limits by 15:28.
- POV: participate at rho = min(0.10, Q/(remaining forecast volume)) with child refresh every 30-60 s randomised; used for large parents (Q > 5% ADV).
- TWAP: only for illiquid non-F&O names with unreliable volume curves; equal slices every 2-5 minutes, passive first.
- Almgren-Chriss (implementation-shortfall algo, alpha half-life < 1 day or risk-reduction trades): linear impact model with temporary eta and permanent gamma (calibrated from 2.2 by local linearisation at the planned rate). Optimal holdings x_j = X sinh(kappa (T - t_j)) / sinh(kappa T), kappa^2 ~ lambda sigma^2 / eta_tilde, eta_tilde = eta - gamma tau / 2; expected cost E = 0.5 gamma X^2 + eps sum|n_k| + (eta_tilde / tau) sum n_k^2, variance V = sigma^2 tau sum x_k^2; minimise E + lambda V. (Formulas from the original Almgren-Chriss 2001 paper as standard; the Wikipedia page opened confirms structure, sinh trajectory, lambda = 0 -> TWAP, but its math did not render - re-check constants against the paper.) Choose lambda so that kappa T ~ 2 for urgent trades (front-loaded) and ~0.5 for normal.
- Closing auction (v1.1, F&O-eligible cash leg): submit limit orders at reference +- 2.5% (inside the +-3% band) between 15:31 and 15:35 for up to min(25% of parent, 10% of 20-day median CAS matched volume); remainder executed in continuous session before 15:30. Do not place market orders in CAS (market orders get priority but give up price control). After CAS print (~15:40-15:45), execute the matching futures hedge 15:40-15:45 with marketable limits inside the futures +-3% band; if hedge remains unfilled at 15:44:30, hedge residual delta with index futures and flag. CAS participation is limited by early evidence of muted day-1 participation (news reports), so the 10% cap is a placeholder pending TCA.
- Futures roll: calendar spread order if supported; else far leg passive for 10 minutes, then near leg marketable; window 10:00-14:30 to avoid the open/close.

### 7.4 Kyle lambda / liquidity monitor
- Intraday per name: regress 5-minute mid-price change on signed volume (Lee-Ready sign, trades vs mid) over trailing 20 days -> lambda_i (INR price per INR traded). Use as a regime monitor: lambda_i today > 2 x 20-day median -> halve POV cap and widen marketable offsets to 1 tick.
- Note: Kyle's linear impact contradicts the empirical concave (square-root) law for metaorders; use lambda only as a monitor, not for sizing.

---

## 8. Kill switches and operational limits

| Level | Trigger | Action |
|---|---|---|
| K0 (order) | Reject rate > 5 in 60 s; price deviates > 3% from reference; order notional > cap; duplicate/stale signal (age > 15 min) | Block order, alert |
| K1 (strategy, intraday) | Sleeve intraday P&L < -2.5 x sleeve daily sigma budget; fill rate < 30% of plan by 15:15 with alpha urgency high; position mismatch OMS vs broker != 0 for > 60 s; market data stale > 5 s for > 10% of held names | Cancel sleeve's open orders, stop new parents, page on-call |
| K2 (book, intraday) | Book intraday loss > 1.5% NAV or > 2.5 x ex-ante daily vol; India VIX +40% intraday; index circuit breaker hit | Cancel all opening orders; allow risk-reducing only; trader approval to resume |
| K3 (book, drawdown) | Drawdown from HWM > 10% | Gross to 50% (on top of GZ multiplier), CRO review within 24 h |
| K4 (book, drawdown) | Drawdown from HWM > 15%, or VaR model red + loss > 3% in a day | Flatten to hedged minimum (index-hedged longs only), full investment committee review |
| K5 (manual "big red button") | Human | Cancel all open orders across brokers (API cancel-all, then per-order cancel sweep, then broker dealer phone line), block OMS sends; exchange-level kill via broker as last resort |

Kill-switch implementation requirements: independent process from the strategy engine; heartbeat every 1 s; if heartbeat lost for 10 s, cancel all open orders automatically; drill monthly in UAT and quarterly in production with a 1-lot order.

---

## 9. Transaction cost analysis (TCA)

### 9.1 Prices recorded per parent order
- P_d decision price: mid at signal timestamp (for the daily book, 14:10 snapshot mid).
- P_0 arrival price: mid at parent release to the market.
- Fills (x_j, p_j), timestamps, venue (NSE/BSE), liquidity flag (passive/aggressive), CAS vs continuous.
- P_N: mid at end of horizon (15:30 for continuous; official close for CAS).
- Benchmarks: interval VWAP over our trading window, full-day VWAP, official close (CAS price for eligible names), futures daily close (VWAP 15:15-15:45).
- Markouts: mid at +1 min, +5 min, +30 min, close, next open, +1 day, +5 days after each fill.

### 9.2 Implementation shortfall decomposition (Perold; Wagner-Glass expansion)
For a buy of intended size X (sign flips for sells), executed sum x_j:
```
IS_total     = sum_j x_j p_j - X P_d + (X - sum x_j)(P_N - P_d) + fees
delay        = sum_j x_j (P_0 - P_d)
execution    = sum_j x_j (p_j - P_0)
   of which spread      = sum_j x_j * (+-half-spread at fill)
   of which impact      = execution - spread
opportunity  = (X - sum_j x_j)(P_N - P_d)
fees         = explicit_cost() from the fee table, reconciled to contract notes
```
Report in bps of X P_d and INR. Execution further attributed to: schedule choice (VWAP vs AC vs CAS), passive fill share, timing within window, venue.

### 9.3 Feedback loop (cost model recalibration)
1. Daily: predicted cost (2.2) stored with each parent before release.
2. Monthly: robust regression (Huber) over parents with participation >= 0.5% ADV: ln(max(execution - spread_component, 0.1 bp)) = ln Y + beta_q ln(Q/ADV) + beta_s ln(sigma) + liquidity-bucket dummies. Report Y, beta_q with SEs per bucket (NIFTY 50 / NEXT 50 / MIDCAP / SMALL / non-F&O / SSF).
3. Update rule: update Y_bucket if |mean(realised - predicted)| > 2 SE for two consecutive months or 3 months of data accumulated; Bayesian update with prior weight equal to 500 parent orders. Exponent changes require a 6-month sample and backtest re-run.
4. Spread model: refit monthly from quote snapshots; separate CAS cost model: deviation of CAS price vs reference and vs our limit, fill ratio.
5. Gate: after any coefficient change, re-run the last 2 years' backtest; if net Sharpe changes by > 20%, freeze and escalate (cost model error is a strategy risk).
6. Alpha capture: realised gross alpha of traded names vs forecast, by fill timing, to estimate the alpha decay used in 3.3 step 3.

### 9.4 TCA KPIs and alerts
- Mean IS vs predicted (target ratio 0.8-1.2); 95th percentile IS; fill rate vs plan; passive share; markout +5 min (adverse selection; alert if passive fills' +5 min markout < -0.5 x half-spread consistently); opportunity cost share; CAS slippage vs reference.

---

## 10. Capacity estimation

Three methods, report all three; capacity = minimum.

1. Analytical. For a given strategy with annual gross alpha g (fraction), linear cost per year c_lin (spread + fees x annual turnover) and impact coefficient c_imp such that annual impact cost = c_imp sqrt(A):
   - c_imp = sum over days and names of Y_i sigma_i |z_i|^1.5 / sqrt(ADV_i) (computed from backtest trade list at small A).
   - Net return r(A) = g - c_lin - c_imp sqrt(A). Zero-net capacity A0 = ((g - c_lin)/c_imp)^2. Profit-maximising AUM A* = (2(g - c_lin)/(3 c_imp))^2 = (4/9) A0.
   - Operating capacity = AUM at which net IR falls to 70% of the small-AUM net IR.
2. Simulation. Re-run the full backtest with impact feedback (2/3 permanent impact on own marks) and participation caps for A in {INR 25, 50, 100, 250, 500, 1,000, 2,500, 5,000} crore. Re-optimise at each AUM (costs change the solution). Report net Sharpe, turnover, % days with binding participation constraint, average days-to-liquidate. Capacity = largest A with net Sharpe >= 70% of the INR 25 crore Sharpe and binding participation < 20% of name-days.
3. Liquidity footprint. For each A: share of names where position > 1 day of ADV; aggregate SSF position vs MWPL (our FutEq OI must stay < 5% of any name's MWPL); share of CAS volume. Cap A where any of these exceed limits for > 10% of the universe.

Capacity is re-estimated quarterly and after any cost-model recalibration.

---

## 11. Acceptance tests (must pass before paper trading; re-run in CI)

Optimiser
- T1: On a synthetic 50-asset problem with known closed form (no costs, only risk + linear alpha, no constraints) the solution equals (2 gamma_risk Sigma)^-1 alpha within 1e-6.
- T2: All hard constraints satisfied within 1e-6 after solve and after lot rounding, on 1,000 randomised daily problems built from historical data.
- T3: With gamma_trade -> infinity the trade vector is 0; with alpha = 0 and current book over risk cap the solver only reduces risk.
- T4: Names in ban list never increase |f_i| (property test over 10,000 random states).
- T5: Solve time p99 < 10 s for n = 700, K = 45 on production hardware; fallback solver path exercised in test.
- T6: Infeasibility relaxation ladder logs each step and never relaxes ban/position/participation/margin.

Cost model
- T7: explicit_cost reproduces a broker contract note for 20 sample trades (cash buy/sell, futures buy/sell, option sell) within INR 1.
- T8: Fee table effective-date switch: futures STT 0.02% for trades on 2026-03-31 and 0.05% on 2026-04-01.
- T9: Impact function matches hand calculation: A = 100 crore, z = 1%, sigma = 2%, ADV = 50 crore, Y = 1 -> impact = 1 x 0.02 x sqrt(100/50) x 0.01^1.5 = 2.83e-5 NAV (0.283 bps of NAV, i.e. 28.3 bps of traded value).

Risk model
- T10: Industry constraint: cap-weighted sum of industry factor returns = 0 within 1e-10 daily.
- T11: Bias statistic of 100 random portfolios within [0.91, 1.09] for >= 80% of portfolios over the last 3 years out of sample.
- T12: Bayesian shrinkage: a name with sigma_i equal to its decile mean is unchanged; v_i in [0,1] always.
- T13: Re-running the model for a past date from raw point-in-time data reproduces stored exposures bit-for-bit (no look-ahead; 45-day fundamental lag enforced).

Risk/limits/stress
- T14: Stress engine reproduces S7 (Adani) group-loss shape on a test book holding the 9 group names at equal weight: simulated cumulative return within 2% of realised.
- T15: VaR backtest on 3 years: Kupiec test not rejected at 5% for 99% VaR on the paper book.
- T16: Each limit in 6.1 has a unit test that a breach produces the documented action.

Execution/market structure
- T17: Tick rounding for prices 249.99, 250.00, 1,000.05, 5,000.00, 20,000.00 matches the tick table.
- T18: Slicer never emits a child above freeze quantity or a non-lot multiple for every index and stock in the day's contract file.
- T19: CAS simulator: orders outside +-3% of reference rejected; SL/IOC/disclosed rejected; market orders between 15:36 and close cannot be modified; random close uniformly in [15:38, 15:40]; closing price falls back to reference when no equilibrium.
- T20: Rate limiter never exceeds 8 orders/s in a 1-hour replay at 5x message load.
- T21: Kill switch drill: from K5 trigger to all open orders cancelled < 3 s in UAT with 500 open orders; heartbeat loss auto-cancel fires at 10 s.

TCA
- T22: IS decomposition terms sum to total IS exactly for 1,000 synthetic parents with partial fills.
- T23: Fees in TCA reconcile to contract notes daily (difference < 0.1%).

---

## 12. Open questions

- Q1: Exact SSF universe and monthly expiry weekday in 2026 (contract master) and whether all stock derivatives remain physically settled.
- Q2: Institutional broker API constraints (order rate, MPP behaviour for institutional/prop accounts, CAS order support, calendar spread orders) - get written confirmation from chosen broker(s).
- Q3: Historical fee tables (STT, stamp duty, exchange charges by era back to 2008) for backtests - needs a dated table from official notifications.
- Q4: Collateral rules (cash vs non-cash 50:50, pledge haircuts) and peak-margin rules as of 2026.
- Q5: Non-F&O closing price method after 2026-12-07 (confirm 30-minute VWAP) and whether CAS eligibility list will expand.
- Q6: CAS depth: matched volume as % of daily volume for eligible stocks after the 2026-12-07 redesign; decide v1.1 participation cap from first 2 months of data.
- Q7: Is SLB usable for hard-to-borrow shorts in non-F&O names (would extend short universe)? Default no.
- Q8: Need broker consensus estimates for forecast E/P and growth descriptors, or rely on trailing only?
- Q9: Whether FII-ownership, INR and Crude factors pass the retention tests (5.2) on 2016-2026 data.
- Q10: Index circuit breaker thresholds and halt durations as of 2026 for H1.
- Q11: Stock derivative freeze-quantity methodology (NSE/FAOP/73928 ch. 1.9) - read and encode for simulation of historical periods.
- Q12: Verify historical stress windows S1-S6, S9-S11 against the data layer and add realised index moves.

---

## Sources (pages actually opened in this session)

Market structure, India
- SEBI circular page, CAS and pre-open modifications, 2026-01-16: https://www.sebi.gov.in/legal/circulars/jan-2026/introduction-of-closing-auction-session-cas-in-the-equity-cash-segment-and-certain-modifications-in-the-pre-open-auction-session_99122.html (title only; details from secondary sources below)
- Mondaq summary of Jan 2026 CAS circular: https://www.mondaq.com/india/securities/1746562/sebi-introduces-closing-auction-session-in-the-equity-cash-segment-and-certain-modifications-in-the-pre-open-auction-session
- Zerodha bulletin, CAS and pre-open changes: https://zerodha.com/marketintel/bulletin/439989/introduction-of-closing-auction-session-cas-in-the-equity-cash-segment-and-certain-modifications-in-the-pre-open-auction-session
- Business Today explainer, new market timings 2026-08-03: https://www.businesstoday.in/amp/markets/story/bt-explainer-sebis-new-market-timings-kick-in-what-has-changed-and-why-it-matters-546903-2026-08-03
- TaxGuru, SEBI revision of CAS 2026-10-15: https://taxguru.in/sebi/sebi-revises-closing-auction-timings-derivatives-settlement-rules-december-2026.html
- News On AIR, revised CAS framework: https://newsonair.gov.in/sebi-revises-timings-and-operational-framework-of-closing-auction-session/
- Kotak Neo, NSE CAS and F&O rules from 7 December: https://www.kotakneo.com/news/regulations/nse-new-closing-auction-and-f-and-o-trading-rules-from-7-december/
- Zerodha, F&O pre-open session: https://zerodha.com/z-connect/updates/nse-introduces-pre-open-session-for-index-and-stock-futures
- Zerodha bulletin, index freeze limits from 2026-12-01: https://zerodha.com/marketintel/bulletin/464015/quantity-freeze-limits-for-indices-from-december-01-2026
- NSE circular FAOP76693 (index freeze limits from 2026-10-05): https://nsearchives.nseindia.com/content/circulars/FAOP76693.pdf
- NSE tick size table, CM and stock futures: https://nsearchives.nseindia.com/web/sites/default/files/inline-files/Tick%20size%20of%20securities%20in%20the%20Capital%20Market%20Segment%20and%20Stock%20Futures.pdf
- NSE circular CMTR76441 (block window tick sizes, 2026-10-12): https://nsearchives.nseindia.com/content/circulars/CMTR76441.pdf
- Zerodha, Market Price Protection: https://support.zerodha.com/category/trading-and-markets/charts-and-orders/order/articles/market-price-protection-on-the-order-window
- Kite forum, market protection in API: https://kite.trade/forum/discussion/16015/market-protection-problems
- Fyers, SEBI retail algo rules from 2026-04-01: https://support.fyers.in/portal/en/kb/articles/what-are-the-new-sebi-rules-for-retail-algo-trading-from-april-01-2026
- SEBI circular, retail algo timeline extension (Sep 2025): https://www.sebi.gov.in/sebi_data/attachdocs/sep-2025/1759232056254.pdf
- Moneylife, SEBI algo risk controls (2012): https://www.moneylife.in/article/sebi-unveils-norms-to-check-systemic-risk-of-algo-trading/24656.html
- Zerodha, dynamic price bands for F&O stocks: https://zerodha.com/z-connect/business-updates/explainer-on-new-price-band-rules-for-stocks-trading-in-the-fo-segment
- Kotak Neo, delta-based OI and new MWPL: https://www.kotakneo.com/bulletins/sebi-new-f-o-rules-explained-delta-based-oi-new-mwpl-what-it-means-for-your-trading/
- Zerodha charges page: https://www.zerodha.com/charges
- Business Today, STT hike from 2026-04-01: https://businesstoday.in/markets/story/bt-explainer-how-stt-charges-hike-from-april-1-will-impact-investors-fo-traders-old-vs-new-tax-522755-2026-03-27
- NIFTY broad market indices methodology (impact cost, free float): https://nsearchives.nseindia.com/content/indices/Nifty_Broad_Market_Indices_Methodology.pdf
- IIMA Indian Fama-French-Momentum data library: https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/

Stress episodes
- Business Standard, Adani group losses (2023-02-02): https://www.business-standard.com/amp/article/markets/adani-group-shares-extend-fall-adani-enterprises-tanks-35-in-2-days-123020200265_1.html
- Business Standard, small-cap correction (2024-03-12): https://www.business-standard.com/markets/news/smallcaps-slip-into-correction-territory-index-down-10-from-feb-high-124031200848_1.html
- 5paisa, mid/small caps 20%+ below Sep-2024 highs: https://www.5paisa.com/news/mid-and-small-cap-indices-slide-over-20-from-september-2024-highs
- Goodreturns, 2026 market shock tracker: https://www.goodreturns.in/common/static_html/nifty-sensex-2026-worst-crashes-1783505015.html
- Informist, NIFTY -11% in March 2026: https://informistmedia.com/EquityWire/47564/India-Stocks-Review-Nifty-50-down-11-37-Mar-worst-monthly-fall-in-six-years
- 5paisa, market update 2026-10-08: https://www.5paisa.com/index.php/blog/post-market-update-sensex-sinks-1045-points-nifty-18-month-low-october-08-2026

Portfolio construction, risk, execution theory
- Boyd et al., Multi-Period Trading via Convex Optimization: https://arxiv.org/pdf/1705.00109
- cvxportfolio cost models documentation: https://www.cvxportfolio.com/en/stable/costs.html
- Garleanu and Pedersen, Dynamic Trading with Predictable Returns and Transaction Costs (NBER w15205): https://www.nber.org/system/files/working_papers/w15205/w15205.pdf
- MacLean, Thorp, Ziemba, Good and bad properties of the Kelly criterion: https://www.stat.berkeley.edu/~aldous/157/Papers/Good_Bad_Kelly.pdf
- Grossman and Zhou (1993) abstract, IDEAS: https://ideas.repec.org/a/bla/mathfi/v3y1993i3p241-276.html
- Chekhlov, Uryasev, Zabarankin, drawdown constraints (opened; did not contain GZ formula): https://www.cis.upenn.edu/~mkearns/finread/drawdown.pdf
- USE4 Methodology Notes (Aug 2011): https://www.top1000funds.com/wp-content/uploads/2011/09/USE4_Methodology_Notes_August_2011.pdf
- MSCI Barra US Equity Model USE4 factsheet: https://www.msci.com/documents/10199/242721/Barra_US_Equity_Model_USE4.pdf
- Ledoit and Wolf, Honey I Shrunk the Sample Covariance Matrix: https://econ-papers.upf.edu/papers/691.pdf
- Ledoit and Wolf, Analytical nonlinear shrinkage (Annals of Statistics 2020): https://www.econ.uzh.ch/dam/jcr:87976d27-67fa-442b-bceb-8af7a0681ba2/annals_2020.pdf
- Bouchaud et al., Market Impact: Empirical Evidence, Theory and Practice: https://arxiv.org/pdf/2205.07385
- Almgren, Thum, Hauptmann, Li, Direct Estimation of Equity Market Impact: https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf
- Almgren-Chriss model (Wikipedia; formulas not rendered): https://en.wikipedia.org/wiki/Almgren%E2%80%93Chriss_model
- Effective Trade Execution (Perold IS and decomposition): https://arxiv.org/pdf/1206.5324
- CFA Institute refresher, Analysis of Active Portfolio Management (fundamental law, words only): https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/analysis-active-portfolio-management

Not opened (cited from search titles or background, treat as UNVERIFIED): Clarke, de Silva, Thorley (2002) transfer coefficient; Kaminski and Lo stop-loss paper; NSE margin hike on 18 F&O stocks (Angel One headline); muted day-1 CAS participation (Tribune/Asianet headlines); Almgren-Chriss (2001) original paper.
