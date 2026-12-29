# ADR 0037: P2 research core implementation choices (validation library)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-07 (`bt/eval/validation/`: `cv.py`, `overfit.py`, `spa.py`, `gates.py`). Continues ADR 0036. Spec: 08 s5.1, s5.3 (G1 to G6), pitfall P21, tests A6, A7, A9, A10, A11.

## Decisions

1. **New dependencies: `arch` and `scipy`.** The spec names `arch.bootstrap.SPA` and `StepM` for G6. `arch` brings pandas, scipy and statsmodels into the image. `scipy` is declared on its own because the Ward linkage of the effective-trial count imports it directly. The engines and the metrics library still use numpy and Arrow only.
2. **A sample is a row with a label interval `[t0, t1]` in session numbers.** Folds are cut by distinct `t0`, never by row, so all securities of a session are in the same fold.
3. **Purge and embargo per test span, as spec 08 s5.1 writes them.** A span is (first `t0`, last `t1`) of a block of test time. Training loses every row whose interval overlaps the span and every row that starts within the embargo after it. Adjacent test groups of a combinatorial split are one span (one embargo); separate groups are separate spans.
4. **Default embargo `max(label_horizon, ceil(0.01 T))`**, `T` in sessions, as a helper; the splitters take the number.
5. **Combinatorial CV returns the path table.** Path `p` takes each group from the `p`-th split that tests it. `assemble(outputs)` turns one output array per split into one series per path.
6. **Walk-forward splits** (anchored and rolling) are in the same module: a training label must end before the test block starts, with the embargo between them.
7. **`check_no_leak` is the P21 assertion**; it raises `CVLeakError`. The failing fixture is a plain k-fold split.
8. **PBO by CSCV works on block sums**, so 12,870 combinations of 16 blocks take well under a second. Rows that do not divide into the blocks are dropped from the start of the sample. Above `max_combinations` (default 20,000; 24 blocks give 2.7 million) combinations are drawn at random with a seed. Fewer than ten trials raise `TooFewTrials`: PBO is not computed, as the spec says.
9. **Rank and ties in PBO.** `omega = rank / (N + 1)` with the average rank for ties; a logit of exactly zero counts as overfitted. Ten identical trials therefore give PBO = 1.
10. **Effective number of trials: Ward linkage on z-scored returns** (their Euclidean distance is the spec's `sqrt(0.5 (1 - rho))` up to a constant, so Ward is valid), number of clusters by the highest mean silhouette, `V` from the cluster-average series.
11. **A weak clustering never lowers the bar (ASSUMPTION).** If the best mean silhouette is below `min_silhouette` (default 0.25, a setting), the family is taken to have no cluster structure and `K_eff = N_raw`. Without this guard 50 unrelated trials were counted as far fewer, which makes the deflated Sharpe ratio easier to pass. The value 0.25 is a common reading of "no substantial structure" and was not checked against a source. The spec marks the clustering procedure itself as UNVERIFIED.
12. **Silhouette cannot return one cluster.** A family of near-copies of one bet gets two or more clusters, or `N_raw` under the guard. Both are stricter than the truth, never looser.
13. **SPA and StepM are thin wrappers.** Returns go in, "higher is better"; the wrapper passes negative returns as losses. A benchmark of `None` is zero (long-short book). Stationary bootstrap, block `max(5, label_horizon)`, 10,000 replications by default, a seed always.
14. **Gates are functions of statistics already computed** and return the numbers behind the verdict. G3 always reports the deflated Sharpe ratio with `N_raw` next to the one with `K_eff`.
15. **Thresholds can only be tightened.** `GateThresholds` holds the spec's values and refuses, at construction, any value looser than the spec (`GateRelaxedError`). A test pins the values to spec 08 s5.3.
16. **G7 to G11 are not here**: they need engine reruns, factor data, the vault and probability models.

## Findings the user should know

1. **G1's t-statistic is too generous for slow signals on overlapping returns.** With a signal whose noise is an AR(1) at 0.95 and 21-day forward returns, the Newey-West interval at the spec's 20 lags covered a true IC of 0.03 in 85% to 88% of panels, not 95%, and the t-statistic of a skill-less signal had a spread of 1.1 to 1.3 instead of 1. A bar of 3.0 then behaves like roughly 2.3 to 2.8. No skill-less panel passed G1 in 140 tries. More lags (40, 63) did not repair it. Not changed: the gate is the spec's. Options for the user: raise the bar for horizons above 5 days, or use non-overlapping dates for G1.
2. **G4 rejects some real signals.** Of 20 synthetic families whose best variant has a true Sharpe ratio of about 1.9 a year over six years, 18 passed G2 to G6; two failed G4 with PBO 0.13 and 0.14. PBO rises when several variants are nearly as good as the best one, because the in-sample winner among near-equals is arbitrary. An earlier version of the test family, whose better half was a flat plateau, gave PBO of 0.01 to 0.44 over five seeds with the same real skill. G7(c) asks for exactly such plateaus, so G4 and G7(c) pull against each other. Not changed.
3. **A8/A10/A7 read "PBO about 0.5" and "PBO >= 0.4" for one noise family.** One family alone is not that tight: the same rows are reused by every combination, and single noise families gave PBO from 0.16 to 0.89. The average over 150 families is 0.5 within 0.05, which is what the test checks. For A7 the test asserts what must hold for one family: PBO above the gate limit and G4 failing.
4. **A11 is trivially true for a wrapper.** The test checks equality with `arch` on negated returns and, separately, the sign convention and the size of the test on noise families.

## Evidence

| Item | Finding | Where |
|---|---|---|
| Purged k-fold | Fold 2 of 5 by hand: training loses rows 235 to 239 (purge), 360 to 364 (overlap after), 365 to 370 (embargo 6); every split equals a row-by-row brute force of the rule | `tests/unit/eval/validation/test_cv.py` |
| A9 | 6 groups, 2 tested: 15 splits, 5 paths, each path takes every group once and every (split, group) pair is used once; default 10 and 2: 45 splits, 9 paths | same |
| P21 | A plain k-fold split raises `CVLeakError`; a purged split without embargo raises when an embargo is required | same |
| A10 | 12,870 combinations; a column that wins every block: PBO 0, logit ln 12; noise: mean PBO over 150 families within 0.05 of 0.5; two-block case by hand: PBO 1 | `test_overfit.py` |
| Effective trials | 40 trials that are 4 bets: 4 clusters, the right members, silhouette above 0.7; 50 unrelated trials: 50 | same |
| Benjamini-Yekutieli | Four p-values by hand | same |
| A11, sign | Same p-values as `arch` on losses; an edge of 20 bp a day is found, the sign-flipped family is not; at most 5 of 60 noise families at 5%, against more than 30 for the naive test of the best variant | `test_spa.py` |
| Thresholds | Equal to spec 08 s5.3; twelve looser settings refused; a stricter one accepted | `test_gates.py` |
| A6 | 500 names, 15 years, h = 21: planted 0.03 estimated 0.0293 (t 12.1), planted 0.05: t 20.4, none: t -0.26; without lags the t-statistic is three times larger | same |
| Noise fails | 10 families of 20 skill-less variants through G2 to G6: none passes all; G2, G4, G6 pass 0 times, G3 0 times | same |
| Planted passes | 10 families with real skill: 8 pass all; the two misses are G4 (finding 2) | same |
| A7 | 200 random-weight books through the vectorised engine with costs: net Sharpe = gross less cost drag, all 200 count as trials, deflated Sharpe ratio of the best below 0.5, G3 and G4 fail | same |
| Coverage of the package | 99% of lines and branches | |

## Not done

- Nested CV for hyperparameters (inner purged k-fold inside each outer training set): the splitters compose, no helper yet.
- Model confidence sets (`arch.bootstrap.MCS`).
- G7 to G11, and the report that runs all gates for a hypothesis from the trial registry (P2-08 supplies the trial matrix).
- Label intervals from real data (the portal's sessions and each signal's horizon); everything here is synthetic.
- The planted-signal tests are time-series strategies and one cross-sectional panel; no factor from real prices has gone through the gates.
