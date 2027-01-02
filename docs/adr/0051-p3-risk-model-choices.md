# ADR 0051: P3 risk choices (risk model BT-IND1)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-08: `bt/risk/{exposures,factor_returns,covariance,model,validation,model_config}.py`, `config/risk_model.yaml`.

## Decisions

1. **Timing.** Exposures of row t use data up to its close and explain the return of row t + 1. The spec counts its windows from the day of the return, so its "t-21..t-1" is the 21 sessions ending on row t.
2. **Styles built: the seven that need prices, volume and market cap only** (Beta, Size, Nonlinear size, Momentum, Short-term reversal, Residual volatility, Liquidity). The other eleven are in the config as `pending` with their descriptors; each joins by passing its descriptor panels in `RiskInputs.extra` and removing the flag.
3. **Industries.** A sector under 8 estimation names, or with an effective number under 5, joins its macro-sector on that date. So that the possible loss of a book and past crises have full histories (ADR 0056), a merged sector is given the return of the group it was in, and a macro-sector that was not a factor the cap-weighted mean of its sectors. Names without a sector form a sector of their own. The covariance does not use these (since 2027-01-02, ADR 0094, decision 12): there an industry counts by the days on which it was a factor of its own. Its volatility is that of these days, or the middle one of the other industries while it has fewer than 20; in its correlations the other days count as unrelated; and the regime adjustment leaves it out on such a day.
4. **Regression.** The constraint on the industry returns is built in by writing the largest industry through the others, so it holds to rounding (T10). Specific returns come from the raw returns, the fit from returns winsorised at 5 robust standard deviations.
5. **Covariance.** Volatilities (half-life 84, 5 lags) and correlations (504, 2 lags) are estimated apart. Eigenfactor bias is simulated with the same half-lives; production applies the simulated adjustment (`scale: 1.0`; 1.4 is the scaled variant). No eigenfactor counts for less than a ten-thousandth of the largest variance (since 2027-01-02, ADR 0094, decision 12). Then the volatility regime adjustment (42). The long variant (252 / 168) is `horizon="long"`.
6. **Specific risk.** Time series with a serial correction, blended with a structural model, shrunk towards the size decile (T12), regime-adjusted. `Snapshot.with_events` puts names with a known event at 1.5 times their normal specific volatility.

## Findings

- **T11 holds on simulated returns, the rolling version does not when volatility swings.** 760 sessions out of sample, 200 names, fat-tailed returns; the band is 0.91 to 1.09:

| Log volatility swing | Random books in band, whole span | Same, rolling 12 months | Factor returns, whole span | Same, rolling |
|---|---|---|---|---|
| none | 100% | 95% | 100% | 93% |
| +/- 0.15 | 100% | 87% | 100% | 83% |
| +/- 0.35 (doubles and halves in about 13 months) | 99% | 55% | 100% | 62% |

  With half-lives of 84 and 42 sessions a forecast trails a fast change. Spec 07 s5.8 asks for the band over rolling 12 months; expect breaches on real data in years like 2020. Nothing was tuned to hide this.
- **The full forecast overstates the risk of factor-mimicking portfolios by about 12%** (mean bias 0.89). The variance of an estimated factor return already contains the specific noise of its portfolio, and the forecast adds that noise again. Judged against the factor volatilities alone, the factor returns are in the band. A correction (taking the noise out of the factor covariance) would depart from the spec and is not made.

## Readings and assumptions (not confirmed by the user)

- **The spec's "robust_ratio"** is read as the plain over the robust standard deviation (interquartile range / 1.349) of a name's specific returns. The USE4 notes describe the same conditions without a formula in the text that could be read.
- Descriptor windows need 40% of their sessions; estimates look back at most 1008 sessions; the first covariance needs 252 factor returns; the regime adjustment starts after 42 days; the eigenfactor bias is recomputed every 21 sessions or when the industries change.
- Orthogonalisation is cap-weighted for every style. Winsorising afterwards leaves a small trace of the removed factor.
- Share turnover is traded value over free-float market cap.
- Imputation regressions use root-cap weights.

## Checked

- USE4 Methodology Notes (August 2011), read as extracted text in which several formulas were garbled: half-lives 84 / 504 / 42 and 168, 5 specific lags with an autocorrelation half-life of 252, q = 0.1, a = 1.4 for the scaled variant and that production uses the simulated one: SECONDARY. The exact forms of the shrinkage intensity and the simulated bias are the spec's and are not confirmed.

## Not met

- **No real data**: no real market caps, sectors, surveillance lists or fundamentals exist. T11 on three real years has not been run.
- **The error threshold of 10 standard deviations cannot fire with fewer than 102 names** (one value of n cannot be further out than sqrt(n - 1)), and several errors at once can hide each other. Fine for 500 names, not for a small test universe.
- Business groups are not a factor (the spec has limits for them, not a factor).
- The nonlinear-shrinkage benchmark and the comparison with the PCA model belong to P3-09. No job stores the daily snapshots.

## Evidence

- `tests/unit/risk/test_risk_model.py`: 27 tests. The regression equals the Lagrange solution; mimicking portfolios have unit exposure; every price descriptor equals its definition written out; Newey-West equals a loop; the eigenfactor adjustment at least halves the bias of the smallest eigenfactors on fresh samples from a known covariance; T10, T11, T12; T13 as a cut-off test (exposures, factor returns and forecasts of a past date are the same bit for bit when later data is removed).
