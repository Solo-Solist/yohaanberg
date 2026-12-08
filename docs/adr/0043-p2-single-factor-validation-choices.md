# ADR 0043: P2 research core implementation choices (single-factor validation, Stage A)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-14: `bt/factors/stage_a.py` and the `stage_a` section of `config/factors.yaml` (schema in `bt/factors/config.py`).

## Decisions

1. **One function, one result.** `stage_a(inputs, config, primary_horizon=...)` returns a `StageAReport`: one `FactorHorizon` per factor and horizon, and one `FactorStatus` (LIVE or CANDIDATE, with the reasons it is not live) per factor on the primary horizon. `render_html(report)` is one self-contained page; `report.to_json()` is the same content for machines (a statistic that could not be computed is `null`). The daily IC series stays on the result (`ic_series`) for the Stage B weights (P3-02).
2. **Inputs are preprocessed factors with NaN where a name has no value.** The P2-10 pipeline writes 0 there for the models; ranked as a value, a 0 would count as an average score. `preprocessed_scores` runs the pipeline and puts the NaN back.
3. **The label is a parameter.** `targets` maps a horizon to a panel whose row `t` is the return from the close of `t + 1` to the close of `t + 1 + h`. `forward_returns` builds the plain total-return label. The residual label of spec 04 s4.2 belongs to ticket P3-01; until it exists the ICs are measured against total returns. This is a departure from "between the neutralised factor and y_h".
4. **Statistics, as the spec lists them**: daily Spearman rank IC on the tradable universe; mean, sd, ICIR = mean / sd x sqrt(252 / h); Newey-West t with lags = h. Deciles by equal count, equal- and cap-weighted with caps cut at the date's 80th percentile; the 10 - 1 spread per h sessions with its t and the share of positive dates; turnover of the top and bottom decile against the same decile h sessions earlier; mean IC of the factor as it was 1, 5, 21, 63 and 126 sessions earlier, and the half-life from it; IC by sub-period, by size tercile, and by regime when labels are passed.
5. **The live rule is the spec's and cannot be lowered.** Full-sample t >= 3.0, IC since 2018-01-01 of the same sign with |t| >= 1.5, decile monotonicity >= 0.7. The config schema refuses smaller numbers; larger ones are accepted. Because the preprocessing applies the factor's sign, a factor with t <= -3 is significant in the wrong direction and is not live. A factor with no dates since 2018 is not live.
6. **A second t next to the spec's.** ADR 0037 found that the Newey-West t at lag h under-covers for slow signals on overlapping returns. The report also shows the plain t on every h-th date. The live rule uses the spec's statistic only; nothing was changed in the rule.
7. **ASSUMPTION `min_names = 30`**: a date gives an IC and deciles only if that many universe names have both the factor and the label. Size terciles need a third of that.
8. **Gaps are closed up.** The t-statistics treat the dates on which an IC exists as consecutive.
9. **Not registered as trials.** Stage A does not trade and reports nothing net of costs; it is not run through the engines and does not count in a strategy's trial count. Its control for testing many factors is the t >= 3.0 hurdle. This is a reading of spec 08, not something it states.

## Not met

- **"Runs nightly"**: there is no job. A job needs a `PricePanel` built from the portal, and sector classification, free-float market cap, index and risk-free series do not exist yet (ADR 0042).
- **"Report renders for all 48 factors"**: it renders for the 19 price and volume features that exist. F19 to F48 wait for fundamentals and ownership data (P2-12, P2-13).
- **IC by regime**: computed when labels are passed; there is no regime model yet (P3-07).
- **Real factors have no status yet.** Every test is on synthetic data; no statement about any factor's IC in India can be made from this ticket.

## Evidence

- `tests/unit/factors/test_stage_a.py`: 15 tests. The row-wise rank IC equals `metrics.rank_ic` date by date, with ties, missing values and a changing universe. A feature equal to the label has an IC of 1 on every date (spec 04 T5). IC statistics by formula; deciles, cap ceiling and turnover by hand; size terciles by hand.
- A market of 2,400 sessions x 60 names with two planted signals: the persistent one is LIVE; noise, its inverse, and a signal that worked only before 2018 (full-sample t above 3, IC since 2018 near zero) are CANDIDATE with the reason named. The decay falls with the lag and the half-life matches the signal's.
- The live thresholds cannot be lowered through the config. The page renders every factor, escapes names, and is identical on a second call.
- End to end: a random price panel through `compute_price_volume`, `preprocessed_scores` and `stage_a` renders all 19 features and calls none of them live; the one without enough history (seasonality) is reported as empty.
