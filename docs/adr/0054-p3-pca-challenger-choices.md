# ADR 0054: P3 risk choices (PCA challenger and shrinkage benchmark)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-09: `bt/risk/challenger.py`, `bt/risk/shrinkage.py`, `rank_models` in `bt/risk/validation.py`, section `challenger` of `config/risk_model.yaml`.

## Decisions

1. **The model**: 20 principal components of the correlation matrix of the last 504 sessions (half-life 126) of the returns left after the country factor, on the estimation universe. The country factor is added back, because a long book carries it. The result is an ordinary `Snapshot`, so it works wherever BT-IND1's does.
2. **Volatilities come from BT-IND1's settings** (half-life 84, serial correction, the same regime multipliers). The spec gives a half-life for the correlations only. With 126 sessions for the volatilities too, the challenger's forecast was above 1.25 times BT-IND1's on about 30% of days in a market where nothing was missing and volatility only rose and fell; with shared settings it never was. The two forecasts now differ by their correlations only, which is what the alarm is about.
3. **Loadings are a regression over the days a name has a return**, so a recent listing gets the loadings of its own days. With fewer than 100 returns the missing days count as days without a move, which pulls the loadings towards 0.
4. **Alarm 1 (volatility)**: the challenger's forecast for the book above 1.25 times BT-IND1's on three sessions in a row.
5. **Alarm 2 (ticket "missing factor")**: a component with more than 20% of the book's variance and an absolute correlation below 0.5 with every BT-IND1 factor. The ticket also shows how much of the component all factors explain together, and the five names behind the exposure.
6. The four alarm levels can be made more sensitive in the config, not less.
7. **Benchmark**: the analytical nonlinear shrinkage of Ledoit and Wolf. It fails when there are about as many names as days (checked: from 0.95 to 1.05 names per day), so it refuses 0.9 to 1.1.

## Findings

500 names, 20 sectors, 7 styles, volatility swinging by a quarter, 200 sessions, three markets each. The hidden risk is a group of 12 names (2.5% a day), a theme of 60 names (1%) or a style (0.35%).

| Share of days with an alarm | Volatility alarm | Ticket |
|---|---|---|
| Half of the book on the hidden risk | 99% in all nine cases | 19% to 100% |
| Random long-short | 0% to 0.1% | 0% to 0.8% |
| Random long-only | 0% | 0% |
| One sector against the market | 0% | 13% to 22%, all false |
| One style | 0% to 1.4% | 3% to 20%, all false |

- **The volatility alarm is the one to act on; the ticket says where to look.** A component is a mixture whenever two risks are of similar size, so a ticket can lapse for weeks while the risk is still there, and a pure sector or style bet can raise one although nothing is missing. A high "explained" share points to the second case.
- **Requiring that all factors together explain less than half of the component would not help**: false tickets fall to 1% to 3%, but tickets for a hidden group or theme fall from about 90% of days to 20% to 30%. The spec's rule is kept.
- **Time to alarm** once a shared shock starts, for a book fully on it: about 15 sessions at 1.5% a day, 45 at 1%, 170 at 0.7% (one simulated market each).
- **"BT-IND1 must not be worst over 6 months" fails by chance.** In markets built exactly like BT-IND1, it came last of the three for 24, 0 and 4 of 100 random books. Judge the live book over a longer span too.
- Minimum-variance portfolio of 250 names, realised volatility a year in the three markets: BT-IND1 17.0 / 12.4 / 12.8%, PCA 17.0 / 12.4 / 12.9%, shrinkage 19.3 / 13.5 / 12.7%, sample covariance 24.0 / 17.5 / 15.5%.

## Assumptions (not confirmed by the user)

- 100 returns as the least for a full regression; 6 months = 126 sessions; the correlation of a component with a factor uses the weights of the model.

## Checked

- Ledoit and Wolf, Annals of Statistics 48(5), 2020: kernel, bandwidth, the formula for no more names than days, and n - 1 after removing the mean: VERIFIED in the paper. More names than days: the non-zero eigenvalues and the target for the zero ones VERIFIED in the working paper (UZH 264); the estimate at zero is this kernel's transform evaluated there (own derivation). Both were read through a page reader that restates formulas, so the numbers below are the stronger check. On known covariances the estimator gets 98% (200 names, 600 days) and 99% (300 names, 150 days) of what the best eigenvalues would.

## Not met

- **No real data**, so no real alarm has been seen and the models are not ranked on a live book.
- The eigenvalue-ratio test as another way to choose the number of components is not built.
- No daily job runs the challenger, and nothing sends its alarms yet (P4-09).

## Evidence

- `tests/unit/risk/test_challenger.py`: 13 tests. The components equal a direct eigendecomposition; gaps and short histories; P1 as a cut-off test, bit for bit; the acceptance: a group of 20 names that starts to share a shock raises both alarms, the tickets name its members, and random books stay quiet while volatility swings. Twelve deliberate errors in the code were each caught by a test.
