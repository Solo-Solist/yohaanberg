# Development

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with Compose v2.

```bash
make setup          # install locked dependencies and git hooks
make check          # format, lint, mypy --strict, grep gate, unit tests, coverage gate
make up             # generate local dev secrets, build, start the core profile, wait for health
make integration    # integration tests against the running core profile
make down
```

| URL (loopback) | What |
|---|---|
| http://127.0.0.1:8080/api/v1/health | API liveness |
| http://127.0.0.1:8080/api/v1/health/deps | API readiness (Postgres with extensions, Redis) |
| http://127.0.0.1:8080/grafana/ | Grafana (user `admin`, password in `.secrets/grafana_admin_password`) |
| http://127.0.0.1:4200 | Prefect UI (`--profile batch`) |
| http://127.0.0.1:5000 | MLflow UI: the trial registry (`--profile research`, started by `make up`) |

Other profiles: `docker compose --profile core --profile batch --profile live up -d --wait`.

## Rules that CI enforces

- `ruff format --check`, `ruff check`, `mypy --strict` on `bt/` and `tools/`.
- Grep gate (`tools/grep_gate.py`): no order-entry code (R21), no market orders (R17), no credentials. No inline opt-out exists.
- gitleaks over the full history, and an image scan (`scripts/scan-image.sh`).
- Coverage of at least 85% on `bt/common`, `bt/eval`, `bt/costs`.
- Naive datetimes are lint errors (ruff `DTZ`) and runtime errors (`bt.common.timeutil`).

## Conventions

- One ticket from `docs/spec/14-build-plan.md` per commit, one phase per pull request.
- Config lives in `config/*.yaml` with a strict schema in `bt/common/config.py`. No constants in code.
- Anything unverified is marked `UNVERIFIED` in code or config and listed in the PR body.
- Every run writes `run_manifest.json` (`bt/common/manifest.py`).
- Building behind a TLS-inspecting proxy: pass the CA with `docker build --secret id=extra_ca,src=<ca.pem>`.

## Data spine (P1)

- RAW landing zone: `bt/data/store/raw.py`. Local disk under `BT_RAW_ROOT` by default; `BT_RAW_BACKEND=s3` needs `uv sync --extra s3`, a bucket and AWS credentials. Blobs are write-once and keyed by `(source, sha256)`.
- External hosts, rate limits and URL patterns: `config/sources.yaml`. All outbound requests go through `bt.data.connectors.http.PoliteClient`; do not call `httpx2` directly for exchange data.
- Browser TLS impersonation is off. To enable it for a host: `uv sync --extra impersonate` and set `impersonate` on that host in `sources.yaml`.
- Security master: `bt/data/master/`. Write through `SecurityMaster.set_attr` / `change_isin`; never update or delete `ref.security_attr` rows by hand.
- Parser acceptance on real files (needs the Indian IP):

```bash
uv run python -m bt.jobs.check_cm_bhavcopy --from 2010-01-04 --to 2024-07-05 --days 20
uv run python -m bt.jobs.check_cm_bhavcopy --from 2024-07-01 --to 2024-07-05 --overlap
uv run python -m bt.jobs.check_cm_bhavcopy --from 2024-07-01 --to 2024-07-12 --delivery
uv run python -m bt.jobs.check_fo_bhavcopy --from 2024-11-19 --to 2024-12-27 --all
uv run python -m bt.jobs.check_cm_bhavcopy --exchange BSE --from 2024-06-24 --to 2024-07-19 --overlap
```

- Corporate actions: `bt/data/corpactions/`. Feed ingest is `uv run python -m bt.jobs.ingest_corporate_actions --from 2023-07-01 --to 2023-10-31` (Indian IP, Postgres, populated security master). Records are versioned: change one through `CorporateActionStore.revise` or an override (`add_override` then `apply_override`), never with SQL. Read with `as_of(system_ts, knowledge_ts)`.
- Adjusted prices and returns: `bt/data/adjust/`. Read adjusted prices with `adjusted_eq_eod(eq_eod, store, as_of=, knowledge_ts=, mode=)`; both times are required. For backtests prefer raw prices with `total_returns`. Order on new data: `fill_price_factors`, `check_against_exchange`, then `materialise_release` (inside a release build). Tolerances and the series that make up a price history are in `config/adjustment.yaml`.
- Delistings: enter or correct one with `DelistingStore.record`, take one back with `withdraw`; never with SQL. `terminal_events(store.current(), book, config, data_end=...)` gives the terminal value of every stopped security and lists the ones nobody recorded. Returns are in `config/adjustment.yaml` under `delisting`.
- Index membership: transcribe each press release into a change file (columns in `bt/data/parsers/index_changes.py`), then `parse_change_file`, `resolve_changes`, `rebuild`, `count_breaks`, and `IndexMembershipStore.replace`. Never edit `ref.index_membership` by hand. Targets and tolerances: `config/indices.yaml`.
- Releases: `bt/data/store/release.py` and `publish.py`. Build one inside `with ReleaseBuilder(lake, catalog, kind, code_sha, parent=latest_release(lake)) as b:`, put rows in with `publish(b, EQ_EOD, table)`, derive with `materialise_release(b, events_for_release(store, b), ...)`, then `b.commit()`; skip the commit when `b.changed` is false. Read with `LakeReader(lake).load(dataset, release_id, start=, end=)`. A file in the lake is never edited or deleted; a correction is a new release. Every run records the `release_id` it read.
- Data quality: `bt/data/quality/`. Before publishing a session, run `check_eq_session` / `check_fo_session` and call `report.gate()`; store the results with `DqStore.write` and any revisions `publish` returned with `RevisionLog.write`. A new rule is a function that returns a `CheckResult` with both `n_fail` and `n_checked`, a threshold in `config/dq.yaml`, and a test that injects the bad row. Rules are SQL through `bt.data.quality.sql.rows`; bind every value as a parameter.
- F&O contract master: `bt/data/master/fo_contract.py`. Ingest sessions in date order with `FoContractMaster.ingest_day`; it returns the `contract_id` of every row. Never key anything on the exchange token.
- Unverified file-format facts (F&O instrument codes, volume unit, BSE switch date) are in `config/sources.yaml` under `formats` and `routing`; change them there when a real file says otherwise.

## Research core (P2)

- Market rules: `bt/common/rules/`, data in `config/market_rules/*.yaml`. Ask `MarketRules.from_config(config_dir)` as of a date: `charges_schedule(day).lines(exchange, segment, side)`, `settlement_cycle`, `tick_size`, `price_band`, `lot_size`, `extreme_loss_rate`, `measure`, `position_limit`. Never write a rate, a lot, a tick or a rule date in code.
- When a rule changes: end the old row (`effective_to` = the last day it applies) and add a new row with `status` and `source`; add the document URL to `sources`. Mark a row VERIFIED only after reading the exchange, SEBI or government document itself. Write rates as text (`"0.0005"`).
- An answer is a `Ruling` (`.value`, `.rule_id`, `.status`, `.approximate`). Refuse or flag an approximate answer where it matters. `RuleNotCovered` means nobody researched that date or venue: add the row, do not catch the error.
- A run should record `rules.config_hash` and the output of `rules.not_verified(start, end)`.
- Costs: `bt/costs/`. Every cost anywhere (optimiser, backtest, ticket, TCA) comes from `CostModel`: `explicit(day, exchange, segment, side, value)` for rupees, `implicit(participation=, sigma=, half_spread=)` for spread and impact, `trade_cost(...)` for both, `explicit_rate(...)` for a linear coefficient. Broker terms and impact parameters: `config/costs/costs.yaml`. Statutory rates are never written there. Spread without quotes: `abdi_ranaldo_spread(high, low, close, window=, min_pairs=)`, then `CostModel.half_spread(spread, price=, tick=)`.
- Data for a strategy or a backtest: only through `bt/data/portal.py`. `portal.at(decision_ts)` gives a view; `view.bars(ids, fields, lookback, adjusted)`, `view.universe(name)`, `view.option_chain(underlying)` return what was known at that time. Never read the lake or a table directly in research code, and never catch `LookaheadError` or `VaultAccessError`. A new dataset joins the portal with a knowledge time per row and a case in the future-poisoning test.
- A row's knowledge time is `published_at`; leave it empty for archive files (the rule in `config/portal.yaml` then applies), never put a fetch time there.
- Fast backtests: `bt/eval/vector.py`. Build the panel once with `price_set_from_bars(bars, sessions, cost_model=, rules=)` from total-return adjusted portal bars, then `vector_backtest(Weights(decided_on, ids, values), prices, hypothesis_id=, exec_px=, costs=VectorCosts(model, capital_inr=))`. Check `result.promotable` and `result.diagnostics` (`blocked`, `uncosted`, `cash_limited`, `stale_position_days`, `trades_over_participation_flag`) before reading a return. Never shift weights by hand to add or remove the execution lag; the engine owns it.
- Backtests of record: `bt/eval/event/`. `EventEngine(MarketData.from_tables(raw_bars, price_set), calendar=, rules=, cost_model=, events=, terminal=, portal=).run(strategy, EventConfig(hypothesis_id=, initial_cash=), decide_on=)`. A strategy implements `on_decision(ctx) -> TargetPortfolio | None` and reads data only from `ctx` (`ctx.view` is the point-in-time portal view). Read `result.diagnostics` (`orders_locked`, `orders_cash_limited`, `stale_position_days`, `open_orders_at_end`) before a return. Cash equities only for now.
- Metrics: `bt/eval/metrics.py`. Every number in a report comes from there (`sharpe_annualised`, `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `drawdown`, `rank_ic`, `mean_t_stat`, `calibration`, ...). Sharpe inputs to PSR, DSR and MinTRL are per period; kurtosis is raw (normal = 3); a NAV series starts with the value before the first return. A NaN in a return series is an error: decide what a missing day means before calling. A new metric joins with a test that states its hand calculation.
- Validation: `bt/eval/validation/`. Split with `purged_kfold` or `combinatorial_purged_cv(t0, t1, embargo=default_embargo(h, sessions))` (rows carry their label interval in session numbers) and run `check_no_leak` on any split built elsewhere. Overfitting: `pbo_cscv(trial_returns)`, `effective_trials(trial_returns)`; data snooping: `spa_test`, `superior_variants` (returns in, higher is better). Verdicts: `gates.g1_signal_significance` .. `g6_data_snooping`. `GateThresholds` accepts stricter values only; never edit `_SPEC` to let something pass. PBO must not be used to choose a variant.
- Trials: `bt/eval/registry/`. Copy `config/hypotheses/TEMPLATE.yaml`, fill it, `registry.register(load_hypothesis(path), registered_on)`, then `set_registry(registry)` once per process. Every `vector_backtest` and `EventEngine.run` is admitted and logged by itself; never wrap an engine to avoid that, and never compute results of a hypothesis outside the engines without `registry.note(...)`. Give an event strategy a `params` mapping, or every run counts as a new trial. `registry.n_raw(id)` and `registry.trial_matrix(id)` feed the deflated Sharpe ratio and PBO. Tests get an in-memory registry from the `trial_registry` fixture. A research process calls `activate_registry()` once; it needs `BT_MLFLOW_TRACKING_URI` (`http://127.0.0.1:5000` from the host, `http://mlflow:5000` inside the stack) and `BT_RESEARCHER`. A Postgres volume created before P2-08 needs `CREATE DATABASE mlflow` once.
- Pitfalls: `bt/eval/pitfalls.py`. Before a run is used as evidence, `audit_event_run(result, market, calendar, rules=rules, terminal=...).raise_if_failed()` (or `audit_vector_run`); read `audit.notes` for participation, stale days and delisting P&L. `make pitfalls` runs the suite of spec 08 s7. A new guard gets a test marked `@pytest.mark.pitfall("Pn")` and one marked `catches=True` that puts the bug back and shows it found; change a status in `PITFALLS` only together with `tests/pitfalls/test_catalogue.py`.
- Factor preprocessing: `bt/factors/preprocess.py`. A factor module returns raw values per date; `preprocess_date(raw, specs, section, config)` does the rest and says who is scored. Declare each factor with a `FactorSpec` (sign, `accounting`, `applies_to`, `sector_neutral`). Never scale, winsorise or rank over more than one date; a transform that must be fitted through time carries a `FitRecord` and is checked with `check_fit(record, train_end=...)`. `audit_cross_sectional(transform, panel)` tests any panel transform for leakage across dates.
- Price and volume factors: `bt/factors/price_volume.py`. Build a `PricePanel` (adjusted closes as known at the last row, traded value, delivery share, market cap, sector codes, universe, index and risk-free series) and call `compute_price_volume(panel, config)`; feed one row of each output to `preprocess_date` with the specs of `PRICE_VOLUME`. A new factor is a function of panels that reads row `t` and earlier rows only (use `lag`, `compound_return`, `Moments`, `sector_mean`), gets an entry in `PRICE_VOLUME` that says how far its definition was checked, a test against its definition written out naively, and must pass `audit_causal_features`. Settings are in `config/factors.yaml` (schemas in `bt/factors/config.py`).
- Single-factor validation (Stage A): `bt/factors/stage_a.py`. `preprocessed_scores(raw, specs, sections, config)` turns raw factor panels into scores with NaN where a name has no value; `stage_a(StageAInputs(...), config, primary_horizon=21)` returns the report, `render_html(report)` the page, `report.to_json()` the data. Labels are passed in: `Targets.residual` of `bt.signals.targets` (the spec's label), or `forward_returns(prices, h)` for plain total returns. The live thresholds in `config/factors.yaml` can be raised, not lowered. Never pass the pipeline's zero-filled `z` as a score.
- Targets (labels): `bt/signals/targets.py`. `build_targets(panel, beta, config.targets, max_stale_sessions=...)` gives one `Targets` per horizon (5, 21, 63): `residual` (the label y of spec 04 s4.2), `ranked` (its rank-gauss over the universe of the date, what models fit), `total`, and `t0` / `t1`, the rows a label starts from and is known at. Pass `t0` and `t1` to the splitters of `bt/eval/validation/cv.py`, never `t0 + h` (the skip day makes the label one session longer). A model fitted on session `r` may use `known_by(r)` only. Overlap: `uniqueness_weights(sample_rows, h)` or `month_end_schedule(sessions, h, config.targets)`. Labels read the future on purpose and are never a feature.
- Linear baseline (Stage B): `bt/signals/linear.py`. Inputs: `monthly_ic_history(daily_ic, sessions, 21)` (Stage A's `ic_series`, each IC with the date it was known), `stack_samples(scores, scored, targets, sessions, rows, weights, known_by=row)` (rows and weights from `month_end_schedule`), the factor catalogue (family and tier per factor) and `config.linear`. `fit_linear(history, samples, catalogue, config, as_of=day, previous=last.weights)` is one refit; `refit_monthly(...)` makes one per month end and `walk_forward_composite(fits, scores, scored, sessions)` the composite each session would have had. `fit.weights` are the production weights, `fit.to_dict()` every number behind them, `fit.digest` their hash; `decompose(fit, config, composite_ic=...).text()` prints the IR decomposition. A new factor needs `family` and `tier` in its catalogue entry. The caps in `config/factors.yaml` can be lowered, not raised.
- Tree members (Stage C): `bt/signals/gbdt.py`, settings in `config/members.yaml`. `fit_members(samples, load_members(config_dir), as_of=day)` fits the regression member and the long and short rank models on the samples known that day (same `Samples` as the linear baseline, in date order); `members.scores(scores, scored)` gives each member's rank-gaussed prediction per date. A member stays off until `bt.signals.members.promotion(member_active, baseline_active, sessions, pbo, config.promotion)` enables it. LightGBM comes with the `ml` extra (`uv sync --extra ml`; the dev group has it) and needs the OpenMP runtime (`libgomp1` on Debian). Tests shrink the window and the trees with `model_copy`, which goes around the schema on purpose; production config cannot.
- MLP member (Stage C): `bt/signals/mlp.py`, section `mlp` of `config/members.yaml`. `fit_mlp(samples, config, as_of=day)` fits the seeds; `.scores(scores, scored)` gives the member's rank-gaussed prediction per date under the key `mlp`. Pure numpy; after changing the network keep `test_gradients_match_finite_differences` passing. Run it with `OPENBLAS_NUM_THREADS=1`. What all members share (training window, promotion rule) is in `bt/signals/members.py`.
- Ensemble (Stage D): `bt/signals/ensemble.py`, `config/ensemble.yaml`. `ensemble_score(predictions, histories, sections, styles, promotions, config, horizon_weights=, half_life=)` turns the members' panels per horizon into the score; pass the weights and half-life of `config/horizons.yaml`. A member without an enabled `Promotion` is left out. Read `result.bounded[t].after` for the style exposures of a day and `result.decisions` for who was dropped. A new member needs a family in `config/ensemble.yaml`; a new style goes in `neutralisation.styles` and in the `styles` panels.
- Research UI: `uv run python -m bt.research_ui` (port `BT_RESEARCH_UI_PORT`, default 8501, loopback), or the `research-ui` service of `make up`. It shows the reports that `bt.factors.stage_a.save_report(report, settings.runs_root / "stage_a")` writes and the rows of `ops.dq_result`. Rows for a page are built in `bt/research_ui/data.py` (no Streamlit there); a page is a function in `app.py`, tested with `AppTest.from_function`. Read `docs/adr/0044-p2-research-ui-choices.md` before adding a chart.
- Baselines: `bt/eval/baselines.py`. `equal_weight_baseline(portal, index, decide_on, config)` and `momentum_baseline(...)` return weights for `vector_backtest` under `H-BASE-0001` / `H-BASE-0002` (register `config/hypotheses/baselines/*.yaml` once). Put their net returns into `compare_with_baselines(strategy_net, {...})` for the table of a report. A benchmark index goes in as a `BenchmarkSeries` (`benchmark_from_levels`) and is read with `.at(decision_ts)`; never build a benchmark from one constituent list (`audit_benchmark_universes`).

## Maintaining the trading calendar

- Yearly: when NSE publishes next year's holiday list, add the dates to `config/calendars/nse_holidays.csv`, add Muhurat and weekend sessions to `nse_special_sessions.csv`, and move `coverage_end` in `calendar.yaml`.
- `tools/build_holiday_seed.py` rebuilds the 2010-2026 seed from two open-source calendars and fails on any disagreement that is not explicitly resolved.
- After the P1 backfill, bhavcopy presence is the truth and the seed is only a forward-looking list.
