# ADR 0036: P2 research core implementation choices (metrics library)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-06 (`bt/eval/metrics.py`). Continues ADR 0035. Spec: 08 s6 (every row of the table) and s5.1 (PSR, DSR, MinTRL, MinBTL), test A8.

## Decisions

1. **One module of pure functions on numpy arrays.** No pandas, no scipy; the normal CDF and quantile come from `statistics.NormalDist`. A function takes arrays and returns a float, a tuple or a small frozen dataclass. Nothing reads data or knows about dates.
2. **A Sharpe ratio is per period unless the name says annualised.** `sharpe_ratio` is per period; `sharpe_annualised`, `sortino_annualised`, `information_ratio`, `tracking_error` take `periods` (default 252). PSR, DSR and MinTRL take per-period Sharpe ratios and a number of observations, as spec 08 s5.1 writes them.
3. **Standard deviations in ratios use `ddof=1`; skewness and kurtosis are population moments; kurtosis is raw** (normal = 3). This is the convention of the PSR denominator.
4. **A NAV series starts with the value before the first return.** `nav_from_returns` prepends it. CAGR, drawdown and Calmar take that series, so `T` is the number of returns.
5. **Drawdown reports depth, time to trough and duration.** Duration is the longest stretch from a peak to its recovery in periods; a fall not recovered by the end counts to the end of the sample.
6. **VaR and CVaR are historical**, on the linearly interpolated quantile; CVaR is the mean of the returns at or below it. Both are returned as positive losses.
7. **Missing values are an error, not a guess.** NaN or infinity in a return series raises. The cross-sectional signal metrics (`information_coefficient`, `rank_ic`, `quantile_returns`) are the exception: they use the pairs where both values exist, because a signal does not cover every security. Fewer than three pairs or a constant side gives NaN, not zero.
8. **IC winsorises signal and return at the 1st and 99th percentile of that date only** (spec row "IC_t"). Rank IC does not winsorise. Ties get the average rank.
9. **The Newey-West lag is a parameter.** `newey_west_lag(T, h)` gives the spec's rule `max(h - 1, floor(4 (T/100)^(2/9)))` as the default; the caller can pass another. Bartlett weights `1 - j/(m+1)`; autocovariances divide by `T`.
10. **Three standard errors of the Sharpe ratio**: IID (`sharpe_se_iid`), non-normal (`sharpe_se_nonnormal`, the PSR denominator, divides by `T - 1`), and autocorrelation-robust (`sharpe_se_hac`: delta method on the Newey-West covariance of the mean and the second moment).
11. **Expected maximum Sharpe ratio** `sqrt(V) ((1 - g) Z(1 - 1/N) + g Z(1 - 1/(N e)))` with `g` the Euler-Mascheroni constant. One trial gives 0. `deflated_sharpe_ratio` is PSR against that benchmark; the number of trials and the variance of the trial Sharpe ratios are arguments (the trial registry of P2-08 supplies them).
12. **Calibration returns the bin table, not a plot**: confidence, accuracy and count of each non-empty bin, with ECE and MCE, for equal-width or equal-count bins. A reliability diagram is drawn from it by the report layer.
13. **Factor attribution is `ols_newey_west(y, regressors, lags)`**: coefficients (intercept first), Newey-West standard errors, t-statistics, R squared. The factor returns are data that does not exist yet (P1-16).
14. **Capacity and IC decay are the last step only.** `capacity(aum, net_sharpe)` picks `capacity_70` from Sharpe ratios the caller got by rerunning the engine per AUM; `half_life(ic_by_lag)` picks the first lag at or below half of IC(0). The loops over AUM and over lags belong to the report code that has the data.
15. **Turnover is one-sided**: `0.5 sum |w - w~|` (spec 08 s6). The vectorised engine reports value bought plus sold over NAV, which is twice this (ADR 0034).

## Formulas checked against a source

| Item | Status | Source |
|---|---|---|
| Expected maximum Sharpe ratio (decision 11) | VERIFIED: equation 1 of the paper; its example of 1,000 trials gives 3.26, reproduced in a test | Bailey and Lopez de Prado, "The False Strategy Theorem", https://escholarship.org/content/qt95t7k79q/qt95t7k79q.pdf |
| PSR `Z((SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + ((g4 - 1)/4) SR^2))` | SECONDARY: two sources agree with spec 08 s5.1; the original paper (Bailey and Lopez de Prado, "The Sharpe Ratio Efficient Frontier", Journal of Risk 15(2)) was not opened | https://arxiv.org/pdf/2101.07217 (equations 2 and 3); https://endgame-ml.readthedocs.io/en/latest/_modules/endgame/utils/sharpe.html |
| MinTRL `1 + (1 - g3 SR + ((g4 - 1)/4) SR^2) (Z_alpha / (SR - SR*))^2` | SECONDARY: same two sources | same |
| MinBTL `2 ln(N) / E[max SR]^2` years | Spec 08 s5.1 only; its two reference values (45 trials: about 5 years, 7 trials: about 2 years) are reproduced in a test | not checked against the paper |
| Newey-West lag rule (decision 9) | UNVERIFIED attribution, as the spec says; kept as a default the caller can replace | none |
| Lo (2002) `eta(q)` and the IID standard error | Spec 08 s6 only | not checked against the paper |

## Evidence

Every test in `tests/unit/eval/test_metrics.py` states the hand calculation it checks.

| Item | Finding |
|---|---|
| Moments, Sharpe, Sortino | Five returns by hand: skew -0.39587, Sharpe 0.41590 per period |
| NAV, CAGR, drawdown, Calmar | NAV 100, 110, 99, 104.5, 121, 108.9, 115: depth 10%, one period to the trough, duration three periods, second fall unrecovered |
| VaR, CVaR | Ten returns at 20%: quantile -0.014, tail mean -0.04 |
| Lo adjustment | Series 1..5: first autocorrelation 0.4, `eta(2) = 2 / sqrt(2.8)` |
| Standard errors | IID and non-normal by hand; with no lags the robust one equals the non-normal formula on the sample's moments; on smoothed (autocorrelated) returns eight lags widen it by more than half |
| PSR, DSR, MinTRL | SR 0.1, 101 observations: z = 0.99751 (normal), 0.94809 (skew -1, kurtosis 6); DSR with 10 trials: z = 0.683378; MinTRL 272.907 and 301.992 periods, and PSR at that length is 95% |
| Expected maximum | 1.57 for 10 trials (spec A8), 3.26 for 1,000 (paper) |
| Rank IC, IC | Spearman 0.8 by hand; one return of 500 on the lowest signal turns the raw correlation negative, the winsorised IC stays within 0.1 of the true 0.447 |
| Newey-West | Series 1..5: S(1) = 2.8 by hand; lags 4, 5 and 20 from the rule |
| Brier, ECE | 0.2875 against climatology 0.25; ECE 0.30 and MCE 0.45 over four bins by hand |
| Regression | Slope, intercept and R squared equal the closed form; with no lags the standard error is White's, computed by hand |
| Coverage of the module | 100% of lines and branches |

## Not done

- Trade-level hit rate (needs round trips from the event engine's fills).
- Cap-weighted quantile buckets and the net-of-cost spread per bucket.
- The loops that produce a report: IC by lag, the capacity grid, trailing 36-month Calmar, the reliability plot. They come with the report code (P2-07 onward).
- Factor returns for the attribution regression (P1-16) and the benchmark choice for beta (spec marks Nifty 500 TR as UNVERIFIED).
- GMM standard error with prewhitening or an automatic bandwidth.
