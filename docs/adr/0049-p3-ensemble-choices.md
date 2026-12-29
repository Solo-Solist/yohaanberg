# ADR 0049: P3 signal implementation choices (stage D: ensemble, neutralisation, smoothing, crowding guard)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-05: `bt/signals/ensemble.py`, `config/ensemble.yaml` (schema in `bt/signals/config.py`). Horizon weights and the smoothing half-life come from `config/horizons.yaml`.

## Decisions

1. **Order of the steps is the spec's (04 s4.6)**: rank-gauss each member, filter, equal weight across families, partial neutralisation, horizon blend, smoothing, crowding guard. Steps 1 to 4 run per horizon (5, 21, 63).
2. **Admission before the filter.** `ensemble_score` takes the `Promotion` of each member and leaves out every member other than the linear baseline that T14 has not enabled. Today that leaves the linear baseline alone.
3. **Filter.** On each month end, from ICs whose label was complete by then: the mean over the last 24 months, against half of the median member's. It holds from the next session to the next month end.
4. **Partial neutralisation: sectors first, then styles within sectors.** `p' = p - 1.0 x (sector mean of p) - 0.5 x S b`, `S` = styles less their sector means. The spec writes one joint projection with two strengths. Applied to the joint regression literally, half of the style part stays and brings its sector means back, so a sector strength of 1 would not remove the sectors. In this form it does, and with both strengths at 1 the two are the same.
5. **Styles** are log market cap, beta (from the cross-section), MOM_12_1 and VOL_252, winsorised and standardised over the scored names; a missing value counts as average. BP is listed as pending until fundamentals exist. A configured style that is not pending and not supplied is an error.
6. **Smoothing** weights a name's own history (half-life 5 sessions) with weights that sum to 1, so a new name starts at its own value. The result is rank-gaussed again.
7. **Crowding guard.** "Purely from momentum" is tested by running the same pipeline on predictions made with the momentum features at 0: a name of the projected basket above the 90th percentile of the date, and not above it without momentum, is held at the 90th percentile. It applies on the 15 sessions before the rebalance, not on the day itself. The overlap of our top decile with the basket is reported on every day.

## A finding: half strength does not bound the exposure

The ticket's acceptance is "style exposures bounded". With a style strength of 0.5 they are not: a signal whose correlation with a style is 0.9 still has one of about 0.7 after it, because ranking restores the spread. Averaging members and horizons and smoothing raise the exposure further, since they cancel what the parts do not share, and what they share is the styles.

So the configuration has a bound, `max_style_exposure`, on the absolute correlation of the score with each style. It is checked after step 4 (the style strength goes up from 0.5 in steps until the bound holds) and again on the final score. **The value 0.35 is an ASSUMPTION**; the spec gives none. Set it to 1.0 to get the spec's rule alone.

## Readings and assumptions (not confirmed by the user)

- The bound above.
- A member with fewer than 12 months of realised IC is neither judged nor counted in the median; it stays in.
- If the median IC is not positive, nobody is dropped: half of a negative median would drop the median member itself.
- The filter can drop the linear baseline as well; the spec makes no exception.
- Yearly re-estimate of the horizon weights: proportional to each horizon's realised IC at the 21-session holding period, a negative one counted as 0, then halfway back to the initial weights.
- Horizon weights in use are the manual-trading ones (0.1 / 0.675 / 0.225), already flagged as an assumption in `config/horizons.yaml`.

## Not met

- **No real scores.** Members, ICs and sector data exist only as synthetic panels.
- **The projection of the momentum basket is not validated** (spec 04 T7: 80% overlap with the actual constituents). The spec says T7 blocks the crowding guard, so do not pass `crowding` on real data before it is run. The rebalance dates are an input; there is no table of them yet.
- **The members have to be trained on the 5 and 63 session labels too**; `fit_linear`, `fit_members` and `fit_mlp` take any horizon's samples, but no job does it.
- The smoothing's cost trade-off is tuned with the optimiser (P3-10).

## Evidence

- `tests/unit/signals/test_ensemble.py`: 18 tests. Filter arithmetic, its 24-month window and its timing; admission; the blend; the neutralisation against the formula written out with dummies, and against the preprocessing regression at full strength; 40 random signals all within the bound where half strength alone fails on more than 10; the exposure of the final score within the bound on a panel where averaging had lifted it above; half-life; the crowding guard fixture (three names on momentum alone capped on exactly the 15 sessions, two names on their own merit untouched); P1 on the whole path.
