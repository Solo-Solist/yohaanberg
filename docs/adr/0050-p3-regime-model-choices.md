# ADR 0050: P3 signal implementation choices (regime model)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-07: `bt/signals/regime.py`, `config/regime.yaml` (schema `bt/signals/regime_config.py`).

## Decisions

1. **Filtered probabilities only, by construction.** `HMMFit.filtered` runs the forward pass. The backward pass exists inside the fitting step, over the training weeks, where Baum-Welch needs it; no function returns a smoothed probability. A refit is made at a quarter end on the weeks up to it and serves the weeks after it.
2. **The model is the spec's (04 s7.2)**: three Gaussian states with full covariance on x1 (4-week log return), x2 (log 13-week volatility) and x3 (India VIX), expanding window from 2006, quarterly refits, 20 random restarts, states ordered by mean x2 as calm, normal, stress. The schema refuses more than three states.
3. **Own implementation on numpy**, all restarts run together. Checked by hand against hmmlearn on 900 simulated weeks: the same log-likelihood to 1e-6, means within 2e-5 (scaled units), transition probabilities within 6e-6. hmmlearn is not a dependency.
4. **A week is over when the next session is in another ISO week.** So a Thursday before a Friday holiday is a week end, and an unfinished week gives no row.
5. **Rules overlay** as in the spec: STRESS, REBOUND, RISK_ON. Trailing windows end with the week itself. RISK_ON is never set without breadth data.
6. **The momentum guard's target is the median volatility so far, not the full-sample median the spec names.** A backtest on 2012 cannot know the median of 2006 to 2026; the spec's own rule (nothing from the future) wins. Before 252 values exist the guard does nothing.
7. **T18 is a function.** `conditional_use` compares a regime-dependent variant with the same thing without the regime, per date since 2018, and enables it only with a Newey-West t of at least 2 on the difference. The threshold can be raised in config, not lowered.

## Readings and assumptions (not confirmed by the user)

- **"Unstable"** is not defined in the spec. Here: a refit that puts fewer than 80% of the weeks both saw in the same state as the refit before, or a state that holds less than 5% of the weeks. The rules then serve that quarter.
- Weeks before the first fit: 260. EM stops at a gain of 1e-4 or after 200 rounds. 0.01 is added to each state's variances (features scaled to sd 1) so that a state cannot collapse onto a few weeks.
- The rules need 52 weeks of VIX.
- "Nifty 500 below its 200-day average" uses the same index level as x1 (total return).
- The macro-pressure index needs 104 weeks per series.

## Not met

- **No real data.** India VIX, the Nifty 500 TRI, the G-sec yield, USDINR, Brent and FPI flows are not ingested (P1-16, P1-17 and the index levels). Everything is tested on simulated markets.
- The VIX series may start after 2006; the model then starts at the first week that has it, and the start of its history is UNVERIFIED here.
- Breadth (x8) is an input. The share of the index above its 200-session average can be computed from a `PricePanel`, but nothing does it yet.
- The gross and net targets under stress belong to the portfolio section (P3-10, P3-11); this module only says when P(stress) is above 0.6.
- Regime features in the tree members (the spec's option) are not built; they would have to pass T18.
- T18 itself has not been run on anything.

## Evidence

- `tests/unit/signals/test_regime.py`: 20 tests. The filter and the likelihood equal a sum over every state path; EM does not lower the likelihood; states, means and transitions of a simulated history are recovered. Leak tests (the ticket's acceptance): filtered probabilities, and the whole path with its refits, labels, rules and momentum guard, do not change when later days are removed; a smoothed model with the same parameters and a model fitted once on all weeks are both caught by the same audit.
