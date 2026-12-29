# ADR 0052: P3 signal implementation choices (calibration, expected returns, labels)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-06: `bt/signals/calibration.py`, `bt/signals/labels.py`, `config/calibration.yaml` (schema in `bt/signals/config.py`).

## Finding for the user

**The spec's label thresholds and its hit-rate bar do not fit the IC the spec expects.** For a score with rank IC `r`, P(top) = Phi((r z - 0.431) / sqrt(1 - r^2)).

| IC of the score | Score needed for P(top) = 0.42 | Hit rate of the best 15% of names |
|---|---|---|
| 0.05 | 4.6 (never happens) | 36.2% |
| 0.08 | 2.9 | just under 38% |
| 0.22 | 1.0 (the best 15%) | about 46% |

So at an IC near 0.05 nothing is ever BUY or AVOID with the starting thresholds. Tuning to 15% repairs that, by lowering P(top) to about 0.35. It cannot repair T16's hit rate of 38%, which needs an IC of about 0.08 or fewer BUY names. The bar is unchanged; the choice (fewer names, or a lower bar) is the user's.

## Decisions

1. **Two monotone maps**, P(top) rising and P(bottom) falling, refitted each month end on labels complete by then, sampled every 21 sessions back over 1260 sessions. A refit serves the sessions after its month end. Isotonic from 5,000 points, Platt below.
2. **Smoothing** is the exact average of the interpolated map over a window 0.05 wide; it keeps the map monotone.
3. **P(mid) floor**: where the outer two leave less than 0.05, both are scaled down in proportion.
4. **Expected return** = IC x daily residual volatility x sqrt(h) x score, score cut at 3. The IC is the monthly rank IC of the final score, shrunk with the formula of s4.4. It is never negative: a score that loses has an expected return of zero, not a reversed one.
5. **Tuning fits one number per label.** Both thresholds of a label move together from the base rate, in the spec's proportion, until the share is closest to 15%. Sessions outside 2010 to 2018 raise `LeakageError`. The file is written once; a second write fails.
6. **T16 is a function** (`acceptance`); its limits can be made stricter, not looser.

## Readings and assumptions (not confirmed by the user)

- The prior of the score's IC is zero, with the spec's floor for tau (0.01). This is cautious: with 5 years of history and a monthly IC spread of 0.06, about 60% of the measured IC is kept, so expected returns are understated and fewer names clear the cost bar.
- 1,000 points before any map, 30 labelled names per date, isotonic on means of 100 neighbouring points (so that a few extreme scores cannot claim a probability of 1), 12 monthly ICs, 42 of 63 returns for the volatility.
- "Exclusion" (surveillance stage, circuit hits) and "AVOID-only" (pledge, auditor) both give AVOID, as s5.3 says for every hard filter.
- A name under a hard filter counts towards the 15% AVOID share.

## Not met

- **No real data**, so no tuned thresholds exist and the acceptance (ECE, 15% shares on 2010 to 2018) is met on synthetic scores only.
- The hard-filter inputs (pledge, surveillance stage, auditor) are not ingested; filters are passed in as panels.
- Separate maps per regime (an option in the spec) are not built; they would have to pass T18.
- The top five factor contributions (D7) are not built.
- A name that stops trading inside the label window has no label and drops out of the fit.

## Evidence

- `tests/unit/signals/test_calibration.py`: 27 tests. Out of sample on a score with IC 0.25: T16 passes. With a score that reverses half way: T16 fails on ECE, skill and hit rate, and the return maps raise the alert. Tuned shares are within 2 points of 15% at IC 0.25 and 0.10. Leak tests: panels do not change when later days are removed; a map fitted on the whole sample is caught.
