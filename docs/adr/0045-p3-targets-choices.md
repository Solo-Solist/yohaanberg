# ADR 0045: P3 signal implementation choices (targets)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P3-01: `bt/signals/targets.py`, the `targets` section of `config/factors.yaml` and its schema `TargetsConfig` in `bt/factors/config.py`.

## Decisions

1. **The label is spec 04 s4.2, term by term.** For features of session `t` and horizon `h`: `y = r_i - beta_i x r_m - (r_sector - beta_sector x r_m)`, every return from the close of `t + 1` to the close of `t + 1 + h`.
   - `r_i`: from the adjusted closes of the panel, a missing close carried for at most `price_volume.max_stale_sessions` sessions (the convention of the factor library).
   - `r_m`: the panel's broad index series (Nifty 500), compounded over the same sessions. A hole in that series is an error, not a missing label.
   - `beta_i`: the F11 panel (`BETA_BAB`) of session `t`.
   - Sector: the universe members of the name's sector on `t` that have a return over the window, the name itself included, weighted by the market cap of `t`. `beta_sector` is the same weighted mean of the members' betas, so inside a sector the cap-weighted labels sum to zero.
   - Membership, sector code, weights and betas are those of `t`; only returns come from later sessions. A test changes all four on every later session and no label of `t` moves.
2. **Three outputs per horizon** (`Targets`): `residual` (raw `y`, kept for calibration and the expected-return mapping), `ranked` (rank-gauss of `y` over the universe of the date, what models are fitted on), `total` (the plain forward return). `sector_adjusted` says where the sector term was removed.
3. **A label carries the session it is known at.** `t1 = t0 + skip + h`. Cross-validation is purged and embargoed with `t0` and `t1` from `Targets`, and `known_by(row)` lists the labels a model fitted on `row` may see. Splitting with `t0 + h` instead leaves a training label that ends on the close the first test features are taken at; the P21 test plants exactly that and `check_no_leak` refuses it.
4. **The skip day cannot be configured away.** `targets.skip_sessions` is at least 1 in the schema (decision D2). The T5 test builds a label without it by going around the schema, to show that the skip matters.
5. **Overlap, both remedies of the spec.**
   - `uniqueness_weights(sample_rows, h)`: a label is in force on the sessions whose returns it holds; its weight is the mean over those sessions of 1 / (labels in force). Daily sampling gives 1/h away from the ends, sampling every h sessions gives 1.
   - `month_end_schedule(sessions, h, config)`: month ends plus `phases - 1` offsets of `h // phases` sessions, each with weight `1 / phases`. With the spec's 4 phases and h = 21: offsets 0, 5, 10, 15 and weight 1/4. A date reached from two month ends is kept once (h = 63). The last session of the data is a month end only if the next month has started in the data.
6. **Stage A takes this label now.** `StageAInputs.targets` is still a parameter; `Targets.residual` is the panel to pass. Nothing calls it yet because no job builds a panel from real data (ADR 0043).

## Assumptions (in config, not confirmed by the user)

- `missing_beta: 1.0`: a name without an F11 beta yet (short history) is hedged with beta 1, the prior F11 shrinks towards. The alternative, no label, would drop every recent listing from training.
- `min_sector_names: 8`: the sector term is removed only where the sector has 8 names with a return on the date (the number preprocessing uses); below that, and for names without a sector, only the market term is removed.

## Checked

- **Uniqueness weighting: SECONDARY.** The spec marks it "not opened". The book chapter (Lopez de Prado, Advances in Financial Machine Learning, ch. 4, sections 4.3 and 4.4) is behind a paywall: https://www.oreilly.com/library/view/advances-in-financial/9781119482086/c04.xhtml shows only the section titles ("Number of Concurrent Labels", "Average Uniqueness of a Label"). Two write-ups of the book's snippets 4.1 and 4.2 give the same definition as the code (count the labels active on each bar; a label's weight is the mean of 1 / count over its life): https://www.mql5.com/en/articles/19850 and https://sipemu.github.io/mlfinance/examples/ch04_sample_weights/. The book goes on to weight by attributed absolute return (section 4.5); the spec asks for 1 / (number of overlapping labels) only, and that is what is built.

## Not met

- **No real label.** Sector classification, free-float market cap, the Nifty 500 series and betas from real prices do not exist (ADR 0042). Every test is synthetic.
- **Delisting is not in the label.** A name whose price stops for longer than the carry inside the window has no label, so a model never sees the loss of a name that leaves. The event engine charges that loss in a backtest (ADR 0027, 0035); joining the delisting return into `r_i` needs the delisting records the project has no source for yet.
- **A price carried over a short gap gives a flat return** for those sessions, in the label as in the factors.
- **The spec's preferred label** (the risk model's specific return) waits for P3-08.

## Evidence

- `tests/unit/signals/test_targets.py`: 15 tests. The label for h = 5, 21 and 63 against the definition written out one name at a time on six dates (sector removed or not, name by name); the window starts the session after the decision; a name that moves exactly with the index has a zero label; cap-weighted labels of a sector sum to zero; small sector, no sector, missing beta, name outside the universe; short and long gaps, a hole in the index; the ranked label; only returns are of the future; P21 (three tests, one with the planted fault); T5; the weights against a day-by-day count; the month-end schedule on the 2024 calendar.
