# ADR 0046: P3 signal implementation choices (linear baseline, Stage B)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P3-02: `bt/signals/linear.py`, the `linear` section of `config/factors.yaml` (`LinearConfig` in `bt/factors/config.py`), and `family` / `tier` in the factor catalogue (`FactorDef` in `bt/factors/price_volume.py`).

## Decisions

1. **One refit is one function of what was known on its date.** `fit_linear(history, samples, catalogue, config, as_of=..., previous=...)` returns a `LinearFit` with every number that led to the weights.
   - An IC of a month end is an input only from the session its label was complete (`ICHistory.known_on`). At a month-end refit this normally leaves out the month end before it (its 21-session label ends a session or two later).
   - A training sample is an input only if its label was complete by `as_of`; `fit_linear` raises `LeakageError` otherwise. The fit carries a `FitRecord`, so `check_fit` applies (pitfall P20).
   - Test: the refit of a date from the full data has the same content hash as the refit from data that ends on that date.
2. **Steps 1 to 3 as the spec writes them.**
   - Prior IC by family from config; a family without an entry takes `others`.
   - `IC_hat`: mean of the monthly ICs weighted by `0.5 ^ (age in months / 36)`. `s^2`: sample variance of the factor's monthly ICs. `T`: its number of monthly ICs. `tau^2`: sample variance of the factors' mean ICs across the family, floor `0.01^2`; a family of one takes the floor. `kappa = 1 / (1 + s^2 / (T x tau^2))`.
   - `Sigma_IC`: Ledoit-Wolf (2004) shrinkage towards the mean variance times the identity, on the months in which every used factor has an IC. Weights `Sigma_IC^-1 x IC_post`.
   - Sign rule: a negative weight becomes 0 for a CORE factor of the families momentum, quality, value and SUE, and for `BETA_BAB` by name. Other factors may carry a negative weight.
   - Caps as shares of the gross weight: one multiplier for all factors, a factor stops at 15%, a family stops at 35% with its members kept in proportion. The schema lets the caps be lowered, not raised.
3. **Ridge (step 5).** Pooled regression of the rank-gauss label on the scores, no intercept, samples and weights from the month-end schedule of ADR 0045. The penalty is the grid value with the highest mean daily rank IC on purged folds built from the true label intervals (`Targets.t0` / `t1`, default embargo), the larger penalty on a tie; `check_no_leak` runs on every fold.
4. **Production weights (steps 5 and 6).** Both weight vectors are scaled to a gross of 1 and averaged; the average is held to the sign rule and the caps again; then `w_t = 0.8 w_(t-1) + 0.2 w_new`. The composite is `sum_k w_k z_k` over the scored names of a date, rank-gaussed again; a missing score counts as 0.
5. **Reproducible weights (acceptance).** Factors are handled in name order whatever order they arrive in, nothing is random, and `LinearFit.digest` is the hash of `to_dict()`. Test: two refits of the same inputs, and one with the factors offered in reverse order, give the same weights and the same hash.
6. **IR decomposition printed (acceptance).** `decompose(fit, config, composite_ic=..., bets=...)` and its `text()`: per factor the weight, the shrunk IC, weight x IC and its share; per family the share of gross weight and of weighted IC; the expected ICIR `w' IC_post / sqrt(w' Sigma_IC w)` a month and a year; and the fundamental law `IR = TC x IC x sqrt(bets x rebalances)`. The composite IC is passed in by the caller, who measures it. The transfer coefficient (0.45) and, unless measured, the number of independent bets (80) are the spec's planning values and are printed as such. `effective_bets(correlation)` is the spec's measure.
7. **Family and tier live in the factor catalogue.** `FactorDef` has `family` and `tier`. Price and volume factors: momentum = F01 to F07 and F14 (Jensen's alpha), low risk = F10 to F13, others = F08, F09, F15 to F18. The tier is the spec's status column.

## Readings of the spec (not confirmed by the user)

- **The sign rule and the caps bind the production weights, not only step 3.** The spec states them in step 3 and then averages with the ridge. Taken literally, the ridge half gives a strong-sign factor that pays the wrong way a negative weight again (the test market shows it) and can lift a factor above 15%. The average is therefore constrained again. The smoothed weights are not capped a third time: the spec's formula is kept exact, and a mix of two capped vectors can exceed a cap only where their signs differ.
- **"Average of steps 3 and 5" is an average of weights**, each at a gross of 1, not of the two composites. It keeps one set of weights to print, smooth and hash.
- **The ridge penalty is on the weighted mean squared error.** On the sum of squares, a grid of 0.01 to 1000 would be negligible against some hundred thousand samples.
- **Factor families** in decision 7: the spec gives priors by family but does not assign every factor. F14 to momentum and F13 to low risk are judgement.

## Assumptions (in config)

- `min_months: 24`: a factor needs 24 monthly ICs to get a weight, and the covariance needs 24 months in which all used factors have one. A factor with less is left out of the refit and named in `excluded`. Since P4-03 factors come in one by one, those with the longest history first, and one that would leave fewer than 24 common months waits: a new factor with a gap no longer stops the refit of all.
- `ridge_folds: 5`.

## Checked

- **Ledoit-Wolf: VERIFIED.** Ledoit and Wolf (2004), "A well-conditioned estimator for large-dimensional covariance matrices", JMVA 88, section 3 (norm^2 = trace(A A') / p; m, d^2, b-bar^2, b^2 = min(b-bar^2, d^2); equation 14): https://www.econ.uzh.ch/dam/jcr:ffffffff-961c-1dd9-ffff-ffffceb83f14/wellCond.pdf. The paper takes the mean as zero and divides by n; the code centres the columns first and divides by n. The test rebuilds the estimator from the paper's definitions one observation at a time.
- **Empirical-Bayes shrinkage and max-ICIR weights**: coded from the spec's formulas. The papers behind them (Jensen, Kelly, Pedersen; Qian) were not opened for this ticket.

## Found while building

- **With today's three families the family cap decides almost everything.** The price and volume library has momentum, low risk and others: 3 x 35% = 105%, so each family ends between 30% and 35% of the weight whatever the ICs say (test on the real catalogue). The caps start to choose once the quality, value and earnings families exist (P2-12, P2-13).
- **Caps that cannot hold are reported, not hidden.** With fewer than 7 weighted factors or fewer than 3 weighted families the caps have no solution. The refit then gives every weighted factor the share nearest the caps and sets `caps_met` (or `target_caps_met`) to False. Nothing refuses such a refit yet; the gate that runs a strategy should (P3-13).

## Not met

- **No weights from real data.** There is no real factor panel, label or IC history (ADR 0042, 0043, 0045). The tests use a synthetic market of 150 names and 14 factors in five families with known payoffs.
- **Spec 04 T11 to T13** (live criteria per CORE factor, composite IC >= 0.035 with t >= 4, decile monotonicity) need real data.
- **No job** runs the monthly refit or stores the fits; `refit_monthly` is a function.
- **Ridge tuning is not logged as trials.** The registry counts backtest runs; the six penalties are compared inside the refit and listed in the fit record.

## Evidence

- `tests/unit/signals/test_linear.py`: 24 tests. Config limits; the IC history and what is known when; shrinkage against the formula one factor at a time; Ledoit-Wolf against the paper's definitions; caps (nothing binds, a factor binds, a family binds, both, 200 random cases, the cases without a solution, the real catalogue); weights, sign rule and caps on the fitted market; the samples; ridge against least squares on an augmented system; penalty choice on purged folds with the true label interval; ties; smoothing; composite; the refit end to end; reproducibility; pitfall P20 (two tests, one with the planted fault); short histories; the fundamental law (the spec's example gives 0.70) and effective bets; the printed decomposition; monthly refits and the walk-forward composite (out-of-sample mean rank IC above 0.12 on the synthetic market).
