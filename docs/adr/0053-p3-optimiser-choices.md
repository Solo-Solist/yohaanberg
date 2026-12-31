# ADR 0053: P3 portfolio implementation choices (optimiser)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-10: `bt/portfolio/`, `config/optimiser.yaml`. New dependency: cvxpy (Clarabel and SCS come with it).

## Finding for the user

**With the spec's `gamma_trade` of 6 the book stays empty at a realistic signal.** The objective sets one day of alpha against the full cost of a trade, times six. At an IC of 0.05 and 2% daily residual volatility the alpha of a name with score 1 is about 10 bp by the spec's formula; buying shares costs about 15 bp including 3 bp of half spread, so the bar is 90 bp. A position held for weeks earns its alpha many times and pays the cost once.

200 synthetic names, IC 0.05, 12 sessions from an empty book, no signal changes:

| gamma_trade | Gross | Predicted volatility a year | Transfer coefficient |
|---|---|---|---|
| 6 (spec) | 0% | 0% | - |
| 1 | 11% | 1.6% | 0.36 |
| 0.5 | 41% | 2.8% | 0.57 |
| 0.25 | 121% | 5.0% | 0.72 |
| 0.1 | 155% | 5.9% | 0.70 |

The spec's sweep of 1 to 12 does not reach the useful range. The default is unchanged. A value near 1 / (sessions a position is held), about 0.05 to 0.25, is what the arithmetic suggests; it has to be chosen on real data as a registered trial.

**The spec's alpha is also too large by the square root of the horizon.** It multiplies the 21-session IC by a daily volatility and calls the result a daily return; the expected return per day is that divided by sqrt(21), 4.6 times less. `aim_alpha` follows the spec. Any change here moves the right `gamma_trade` and `gamma_risk` with it, so both should be settled together.

## Decisions

1. **One set of limits, used twice.** `build_constraints` turns the day into rows of numbers. The solver gets them, and `Constraints.violations` checks the answer with plain arithmetic.
2. **Limits come from the soft column of `config/risk.yaml`**, including those of s6.1 that s3.2 leaves out: the ten largest names, business groups, and names without futures. `config/optimiser.yaml` holds only what that file does not.
3. **Solvers: Clarabel, then SCS.** cvxpy no longer ships ECOS. The cost term uses the exact power cone; with cvxpy's default form Clarabel stopped short of full accuracy on most problems. Weights go to the solver in percent of NAV.
4. **The problem is built anew every day**, not compiled once with parameters: the universe changes daily. 700 names and 44 factors take about 1 s.
5. **Purchases and sales have their own rates**, from the same `CostModel` as everything else.
6. **Restricted futures move only towards zero.** The spec's |f| <= |f0| would allow a banned position to change sign.
7. **A position over its cap** (price move, lower ADV) must use 90% of the day's participation to come down. Without this every such day would be unsolvable, and position limits are never relaxed.
8. **The ladder** is the spec's: turnover x2, style x1.5, sector net x1.5, each on top of the last, then risk reduction only. In that last step no position grows, index futures may hedge, and the risk term is 100 times stronger, because at normal strength trading costs would leave the book as it is. If even that has no answer, it raises. Changed for the long-only book in ADR 0066 (part 4): there a position moves towards its weight in the benchmark, not towards nothing.
9. **Rounding**: futures to lots by the search of s3.6, then shares; if a limit breaks, shares are solved again around the lots, then the whole book a little further from its limits. What cannot be repaired is reported in `Rounded.violations`; such a book must not be sent. A trade that a limit forces is at least of the smallest size (P4-03).

## Assumptions (not confirmed by the user)

- Long-only: 2% cash instead of 10% (10% in cash alone uses the whole active-beta limit); tracking error capped at the 8% of `risk.yaml`; sector, style and group limits apply to active weights; the futures overlay can only hedge.
- Rolling a future: 12 times a year, 1 bp half calendar spread, no basis cost.
- One ADV per name for shares and futures together.

## Not met

- **No real data**: margins (SPAN), lots, ban list, open interest, business groups and index weights are inputs that nothing fills yet. T2 asks for days built from history; these are synthetic.
- Days to liquidate the book, VaR and stress limits are not in the optimiser (P3-12). Volatility targeting, the Kelly ceiling and drawdown control are P3-11.
- The rule that shrinks alpha by half in the first year of live trading is not built.
- T14 of spec 04 (does an ML member beat the baseline net of costs) can now be computed, but still needs real data.

## Evidence

- `tests/unit/portfolio/test_optimiser.py`: 50 tests. T1 closed form within 1e-6; T2 on 24 random days in the suite; T3; T4; T5 with 700 names; T6 order, log, and that nothing else is loosened.
- Run once by hand: 1,000 random days of 60 names with limits binding (`gamma_trade` 0.2). No limit broken by more than 1e-6 after the solve or after rounding, and none of 5,956 banned futures positions grew. 17 days needed the turnover step, 3 the last one; SCS stepped in on 4.
