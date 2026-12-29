# ADR 0040: P2 research core implementation choices (factor preprocessing)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-10: `bt/factors/preprocess.py`, `config/factors.yaml`, and `audit_cross_sectional` in `bt/eval/pitfalls.py`.

## Decisions

1. **One date at a time.** Every function takes the values of one date and a `CrossSection` (tradable flag, sector, macro-sector, log free-float market cap, beta, FIN flag) of that date. Nothing is estimated across dates, so pitfall P20 cannot occur inside the pipeline; `preprocess_panel` is a loop over dates.
2. **The numbers of spec 04 s2.4 are config** (`config/factors.yaml`): coverage 70%, robust z 5, fallback percentiles 1 and 99, sector merge below 8 names, missing share 40%.
3. **Coverage** is the share of the tradable names *the factor applies to* that have a value. A factor defined for non-financials only is measured against the non-financials; otherwise such a factor could never reach 70% of a universe with many financials.
4. **Winsorise**: median +/- 5 x 1.4826 x MAD; the percentile fallback is used when the MAD is zero (more than half the values equal).
5. **Rank-gauss**: ties share the average rank.
6. **Neutralise**: OLS without a separate intercept on one dummy per sector, log market cap and beta. A sector with fewer than 8 *valid* names takes the dummy of its macro-sector; the count is made per factor and date, after missing values are dropped. A name without market cap or beta gets no residual and is flagged missing (counted in `notes["no_regressors"]`); it is not imputed. Industry momentum (`sector_neutral=False`) is regressed on an intercept, log market cap and beta.
7. **Standardise** with the population standard deviation. Values that do not vary become missing.
8. **Missing**: 0 with an `isna` flag. The version without neutralisation (`z_plain`) keeps NaN and is for diagnostics only.
9. **Who is scored**: a tradable stock that misses at most 40% of the factors of its group. A FIN stock is not judged on factors defined for non-financials only, and the other way round. A factor closed by the coverage gate counts as missing for every stock: with too many factors closed nobody is scored on that date, which is the literal reading of the spec and the cautious one.
10. **FIN split**: an accounting factor that applies to all names runs steps 2 to 6 inside FIN and inside non-FIN, each group to mean 0 and sd 1, and the results are put together. Price factors run on the whole universe. A factor limited to one group must be an accounting factor.
11. **ASSUMPTION `min_group_names = 20`** (not in the spec): a group with fewer valid names is not transformed and its names are flagged missing. Ranks and a regression with a sector dummy on a handful of names carry no information.
12. **Fitted through time**: anything estimated over dates carries a `FitRecord` (first date, last date, rows) and `check_fit(record, train_end=...)` raises `LeakageError` when the fit reaches past the training data. `TimeSeriesScaler` (median and MAD per feature) is the first such object and refuses to transform without being told the training end.
13. **`audit_cross_sectional`** tests any panel transform from the outside: for sampled dates all other rows are replaced by noise and the sampled row of the output must come out identical.

## Effect on the pitfall catalogue

P20 (normalisation leakage) and P24 (outliers) move to enforced: 17 enforced, 7 partial (P6, P9, P10, P13, P14, P15, P26), 3 waiting (P7, P8, P22).

## Limits, stated

- No real sector classification, market cap or beta exists yet: the inputs of `CrossSection` come with the factor tickets (P2-11 computes beta; market cap and the NSE classification need data that is not ingested). Every test is synthetic.
- The spec's NSE industry level names are UNVERIFIED (04 s2.1); the pipeline takes whatever two levels it is given.
- Spec 07 s3 uses a different transform for the risk model (z-score, winsorised at 3). It is not this pipeline and is not built here.

## Evidence

- `tests/unit/factors/test_preprocess.py`: 29 tests: each step by hand; a planted cross-section where the output is uncorrelated with size and beta, has zero mean in every sector and keeps a correlation above 0.6 with the planted idiosyncratic part; FIN and non-FIN; the scoring rule.
- P20: the pipeline passes `audit_cross_sectional` on 12 dates; a z-score and a winsoriser with thresholds pooled over dates are both found; a scaler fitted on the whole sample is refused.
