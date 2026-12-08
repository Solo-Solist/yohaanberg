# ADR 0047: P3 signal implementation choices (tree members C1 and C2)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P3-03: `bt/signals/gbdt.py`, `bt/signals/config.py`, `config/members.yaml`, the optional dependency `lightgbm` (extra `ml`, also in the dev group).

## Decisions

1. **Settings are the spec's (04 s4.5) and live in `config/members.yaml`.** num_leaves 31, max_depth 6, learning_rate 0.02, at most 3000 rounds, early stopping after 200, min_data_in_leaf 500, feature_fraction 0.6, bagging 0.7 every round, lambda_l2 10. Rank models: quintile relevance 0 to 4, `lambdarank_truncation_level` 60, NDCG@50. The schema refuses a training window under 7 years, a validation window under 24 months and more than 3000 rounds.
2. **Window.** Validation is the samples of the last 504 sessions among those with a finished label. Training is every sample whose label was complete before the first validation session, so nothing in training overlaps validation (`check_no_leak` runs on the window). The samples in between are used by neither. The embargo between validation and the date the model is used on comes from the samples themselves: only finished labels are offered, and `fit_members` raises `LeakageError` otherwise.
3. **C1.** Objective `regression` (L2) on the rank-gauss label, LightGBM's own metrics off, early stopping on a custom metric: the mean over validation dates of the rank correlation of prediction and label. The model keeps the trees up to the best round; it is not refitted on training plus validation.
4. **C2.** Two `lambdarank` models with the date as query group. Long: relevance = quintile of the label. Short: relevance = 4 - quintile. Early stopping on NDCG@50 of the validation window. The member's prediction is rank-gauss(long) - rank-gauss(short) within each date.
5. **Monotone constraints are an option, off by default** (`gbdt.monotone: {}`), as the spec says to test both ways. When set, the short model gets the opposite signs.
6. **Reproducible.** `deterministic`, `force_row_wise`, a fixed seed and one thread; `GBDTModel.digest` is the hash of the trees kept. Test: two fits of the same samples give the same hash; another seed gives another.
7. **Promotion (T14) is a function, and a member is off without it.** `promotion(member_active, baseline_active, sessions, pbo, config)` takes the daily active returns net of costs of the member's book and of the linear baseline's on the same out-of-sample sessions, and the PBO over the member's hyperparameter grid. Enabled only if the IR gain since 2018 is at least 0.1, the paired-bootstrap p-value is under 0.1 and the PBO is under 0.2; otherwise it lists the reasons. The thresholds can be tightened in config, not loosened.
8. **LightGBM is an optional dependency.** Only `bt/signals/gbdt.py` imports it. Version 4.7.0 in the lock file.

## Checked

- **LightGBM parameters: VERIFIED** in the 4.7.0 documentation (https://lightgbm.readthedocs.io/en/v4.7.0/_sources/Parameters.rst.txt): `deterministic` (to be paired with `force_row_wise` or `force_col_wise`), `lambdarank_truncation_level` (default 30; "slightly above the NDCG cutoff" is suggested, the spec's 60 against NDCG@50 fits), `eval_at`, `label_gain` (default gains cover labels 0 to 30), `monotone_constraints`, group data ordered by query, integer labels with larger = more relevant.

## Readings and assumptions (not confirmed by the user)

- **C2's score is long minus short**, each rank-gaussed per date. The spec asks for two models and does not say how they become one member.
- **Paired bootstrap**: circular blocks of 21 sessions, 5000 draws, fixed seed; p = share of resampled histories in which the member's IR is not above the baseline's. Block length and draws are in config.
- **`num_threads: 1`**, so that a refit does not depend on the machine. It is slow on the real panel (about half a million rows); raising it is a config change whose effect on reproducibility has to be tested first.
- **Sample weights** are passed to both objectives (the month-end schedule's 1/4).

## Not met

- **The ticket's acceptance cannot be run.** "Must beat baseline net of costs OOS to be enabled" needs books simulated through the optimiser (P3-10) on real data. Until then no member is enabled, which is the safe side of the rule.
- **No hyperparameter search.** The spec speaks of ranges and of a PBO across the grid; one setting is coded. The grid, its logging as trials in the registry and the PBO over it belong with the validation run (P3-13).
- **The technical feature block** (about 158 Alpha158-style features, spec 04 s3.4) does not exist; the members take whatever columns the samples carry, today the factor scores.
- **The service image has no `libgomp1`** and does not install the `ml` extra. Nothing in a service imports the members yet.
- **Monthly refit loop and model storage** are not built; `fit_members` is one refit.

## Evidence

- `tests/unit/signals/test_gbdt.py`: 12 tests on a synthetic market of 150 names whose label has a linear term, a U-shaped term and an interaction. Config limits; the window and its purge (P21) and the planted fault; history too short and samples out of order; relevance and groups; the regression member (stopping metric equals the validation rank IC, out-of-sample rank IC more than 0.10 above the best linear fit); the rank pair (each model finds its own tail); reproducibility; the monotone option for all three models; panel scores; P20; the promotion rule (enabled, no gain, a gain that is noise, an overfitted grid, pre-2018 data ignored, input errors).
