# ADR 0055: P3 portfolio choices (sizing and drawdown control)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-11: `bt/portfolio/sizing.py`, `Inputs.exposure` in `bt/portfolio/problem.py`, section `sizing` of `config/risk.yaml`.

## Decisions

1. **One number, the exposure**: volatility scale times drawdown multiplier times Kelly share, from 0 to 1. The optimiser gets it as an input, so a cut is traded with costs, lots and participation limits in view.
2. **The exposure shrinks every limit on the size of the book** and raises the risk aversion by the same factor: single names (liquidity cap included), net, beta, gross, sectors, business groups, styles, top ten, volatility. **Deviation**: spec 07 s4.1 shrinks the gross limit and the risk cap only, which had no effect (see Findings). Turnover, participation and cash limits stay as they are. So does the active beta limit of the long-only book, because the cash of such a book is an active beta by itself.
3. **The volatility is that of the book at full size**: the current one divided by the exposure the book was built with. The spec takes the current book as it stands, so a book that was cut looks calm and is scaled back up. One with 12% volatility at full size would settle at 9.8% instead of the 8% target, and at 6.9% instead of 4% in a 10% drawdown.
4. **The scale never goes above 1. Deviation**: the spec allows 1.5. That would mean a gross of 240% against a hard limit of 180%, and a volatility of 14.4% against 10%.
5. **Kelly ceiling**: 30% of the Sharpe ratio is the highest volatility allowed. The share is 0 at a Sharpe ratio of 0 or less. The estimate comes from the caller.
6. **Long-only book**: active risk against the 6% target, NAV relative to the benchmark.
7. **"Realised 63 days for the current book"** = today's weights on the last 63 days of returns, not the P&L of the books held on those days.
8. **Sleeves**: weights whose shares of the variance equal the risk budgets, from a 252-day covariance (half-life 126) shrunk to one common correlation. When a sleeve would move by more than 25 points in a month, all sleeves go the same share of the way. The drawdown multiplier (floor 85%) then cuts the capital of a sleeve; the rest stays in cash and is not given to the others.

## Findings

The whole loop in the optimiser: 60 names, trading costs on, 10% lost over ten days and not recovered, so the multiplier falls to 0.5. Volatility of the book after, over before:

| Rule | Standard limits | Loose limits | Costly trading | Model risk half of the true one |
|---|---|---|---|---|
| Spec: gross and risk cap only, scale up to 1.5 | 1.03 | 1.01 | 1.13 | 1.01 |
| The same, scale at most 1 | 0.96 | 1.01 | 1.13 | 0.96 |
| The same, volatility at full size | 0.90 | 1.01 | 1.13 | 0.59 |
| **Every limit and the risk aversion (built)** | **0.55** | **0.54** | **0.66** | **0.55** |

- **With the spec's rule a drawdown does not make the book smaller.** Its volatility and gross stay well below their caps, because name, sector and liquidity limits hold it first. Halving a cap that holds nothing does nothing.
- With costly trading the book stops short of half: the last trades are not worth their cost to the optimiser. The limits are met every day.
- No day needed a relaxed limit.
- At the lowest exposure (6% of full size) whole shares can miss a limit by up to 0.003% of NAV in a long-only book of 80 names. `to_lots` reports it, as before.

## Assumptions (not confirmed by the user)

- "Max sleeve weight change 25% per month" is read as 25 points of capital.
- The averages in the constant-correlation shrinkage are weighted by the same half-life, and its number of days is the effective one. The paper has equal weights only.

## Checked

- Grossman and Zhou multipliers against the spec's own numbers (acceptance).
- Ledoit and Wolf, "Honey, I shrunk the sample covariance matrix" (UPF working paper 691): target and intensity read through a page reader; the correlation term of the intensity was not legible there and is SECONDARY (reasonabledeviations.com), and follows from the delta method.

## Not met

- **No real NAV, Sharpe estimate or sleeve exists**, and no job runs this yet.
- The kill levels at 10% and 15% drawdown are manual actions (P4-09), not part of this ticket.
- Roll rules and the ban-period model (spec 07 s4.3) need F&O data.

## Evidence

- `tests/unit/portfolio/test_sizing.py`: 14 tests. The acceptance: NAV paths at 5, 10 and 15% drawdown give 0.75, 0.5 and 0.25. Without costs, half the exposure is exactly half the book. The loop above. Risk budgets against the closed form for two sleeves and against their definition for six; the shrinkage against plain loops. 32 deliberate errors in the code were each caught by a test.
