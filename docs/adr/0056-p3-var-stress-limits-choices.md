# ADR 0056: P3 risk choices (VaR, stress scenarios, limits)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-12: `bt/risk/var.py`, `bt/risk/replay.py`, `bt/portfolio/stress.py`, `bt/portfolio/limits.py`, `config/scenarios.yaml`.

## Decisions

**VaR**

1. **Every pairing instead of random draws.** The spec draws the specific shocks of a random day (blocks of five days for the 5-day VaR) for each factor day. The code counts all pairings of a factor day with a specific day, which is what many draws tend to. No seed, no noise, a millisecond per book.
2. **Specific shocks are brought to variance 1** before they get the model's specific risk. **Deviation**: without it the specific part came out about 5% too high in simulated markets, because a volatility from about 30 days is noisy.
3. The stressed windows join the sample once they are past, and a day counts once.
4. A name without a return on a day gets the shock of another name on that day. Otherwise a new listing would look nearly free of risk. The same holds for an industry without a share that day, since 2027-01-02 (ADR 0094, decision 12); while fewer than 20 of its own returns are known, it moves as much as the middle one of the others.
5. The Cornish-Fisher number is for the report only. It is left empty where the formula is not a quantile.

**Stress**

6. **Replay**: the book is bought on the eve and held, at today's exposures. An episode the history does not cover in full is left out and named in `missing`.
7. **A name without a history** gets the 99th percentile shock of its sector and size. These shocks are combined as independent ones. Added up instead, 100 names of 1.6% each would lose 56% of NAV in the 56 sessions of S2; combined, 5.6%.
8. **H1**: the specific move of twice the daily volatility goes against every F&O position at once. Names without futures lose one lower band, and what cannot be sold for three sessions is reported beside the loss.
9. **H4** stretches the whole margin by 1.5, not the SPAN part only, because no split exists. **H5** is the cost of leaving the book, for index futures the spread only (as in the optimiser). **H8** marks the shares of F&O names 3% lower and leaves the futures. **H9** takes the group that loses most.
10. **Liquidity VaR** = VaR + spread and impact of leaving at 10% of half the usual volume with three times the spread + band times the share of days a name closed at its lower band.
11. Long-only: VaR, stress, sectors and styles are measured on the weights less the benchmark.

**Limits**

12. **Over the soft level: an alert. Over the hard level: no ticket that makes it worse**; tickets that improve it may go. Each sector, style, name and scenario is compared with itself, so one cannot be fixed at the cost of another.
13. **VaR, stress, margin and liquidation are not constraints of the optimiser.** When one is over its soft level, `plan_day` builds the book again at a smaller exposure (up to four times). ADR 0055 made every limit shrink with it.
14. The table is worked out from the book itself. A test compares it with the optimiser's own account.
15. Names with a price band of 5% or less count double (spec 07 s6.6), in the optimiser too. Futures in names above 85% of the market-wide limit can only be reduced.

## Findings

- **VaR in simulated markets** (99%, three markets, 750 days): exceeded on 0.7% to 0.9% of days for 24 random long-short books (9,000 book-days per market), where the normal formula with the volatility of the risk model gives 0.8% to 1.1%. For 12-name, long-only, sector and style books: 0.5% to 1.1% (750 to 3,000 book-days each). For a book of factor risk only: 0.93% to 0.98% (40,000 book-days).
- **The historical stress limit stops ordinary books.** Losses add up over long episodes (S10 has 109 sessions, S3 74), whatever the book. Share of books without any flaw that are over the limit in the worst of the 13 episodes:

| Volatility of the book | In the episodes | Over 6% (soft) | Over 8% (hard) |
|---|---|---|---|
| 5.7% (typical when all limits bind) | as usual | 9% | 2% |
| 5.7% | 1.5 times | 33% | 14% |
| 8% (target) | as usual | 28% | 12% |
| 8% | 1.5 times | 60% | 37% |

  The limit is unchanged. It should be looked at again on real returns, for example by judging the worst ten sessions of an episode instead of all of it.
- **Hypothetical shocks** for a full book of 200 to 300 names: H1 5% to 7% of NAV, every other one 2% or less. H1 is the one that can reach the 8% limit.

## Assumptions (not confirmed by the user)

- 250 days as the least for a VaR, 20 returns behind the first volatility; three size groups and ten names for decision 7; "at the band" from 97% of it; four solves a day.

## Checked

- Kupiec and Christoffersen likelihood ratios and the zones of the traffic light: SECONDARY (MathWorks documentation). The spec's 4 and 9 exceptions in 250 days are the usual zones.
- Volatility from earlier days only, then times today's: SECONDARY (Bank of England working paper 525, which also warns that a decay as fast as 0.94 distorts correlations more than a slower one).
- Cornish-Fisher: SECONDARY (portfoliooptimizer.io); the test for a quantile is the derivative of the formula.

## Not met

- **No real returns.** T14 and T15 pass on simulated data only.
- S1, S2 and the 2008 window need the backfill from 2005 (P1-20).
- Nothing fills these inputs yet: price bands and closes at the band, open interest, margins, business groups and affiliates, betas to USDINR, Brent and the 10-year yield. H6 also needs the pending FII factor. A scenario without its inputs is named in `missing`.
- "Force reduce if banned and squeeze model > 0.5": there is no squeeze model. No option sleeve, so no vega or gamma limit.
- SPAN arrays and margin during the day (s6.5) need the exchange's risk files. No daily job; alarms are P4-09.

## Evidence

- `tests/unit/risk/test_var.py` (19 tests), `tests/unit/risk/test_replay.py` (5), `tests/unit/portfolio/test_limits.py` (35). The acceptance: the backtest runs over three years of swinging volatility and passes both tests (T15); a crash of nine names is replayed within 2 points (T14); every limit of the table alerts and blocks (T16); in a simulation a volatility shock takes the book over the hard VaR level and the same day's tickets bring it back, and a plan built with wrong limits is not released. 65 deliberate errors in the code were each caught by a test.
