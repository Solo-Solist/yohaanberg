# ADR 0042: P2 research core implementation choices (price and volume factors)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-11: `bt/factors/price_volume.py`, `bt/factors/config.py`, the `price_volume` section of `config/factors.yaml`, and `audit_causal_features` in `bt/eval/pitfalls.py`.

## Decisions

1. **Panels in, panels out.** Every factor takes `(sessions, names)` arrays and returns one. Row `t` is computed from rows up to `t` only. `compute_price_volume(panel, config)` returns the raw values of all factors; sign, winsorising, ranks and neutralisation stay in `bt/factors/preprocess.py` (P2-10). `PRICE_VOLUME` holds each factor's `FactorSpec`, how far its definition was checked, and a note.
2. **Causality is tested from the outside.** `audit_causal_features(compute, rows)` cuts the inputs after a sample of rows and requires that the features of the rows that remain are identical to what the full inputs give (pitfall P1). The factor library passes with exact equality. `PricePanel.first(n)` is the panel as it stood after `n` sessions.
3. **Rolling statistics come from cumulative sums** (`Moments`): counts, sums and cross-products over the rows where every input has a value, from which variances, correlations and one- or two-regressor regressions follow. Memory is a few panels per statistic. Medians, maxima and "top five" are done on blocks of rows. 4,200 sessions x 600 names: 19 seconds and 1.2 GB for all factors (measured in the build environment).
4. **ASSUMPTION: missing days.** The spec does not say. A day without a trade has no return. The last close is carried for at most `max_stale_sessions` (5) sessions, so the first return after a short halt spans the halt; after a longer one no return is measured across it.
5. **ASSUMPTION: minimum observations.** A rolling statistic needs `min_obs_share` (80%) of its window, except F11, where the paper gives the numbers.
6. **Sector returns are built in-house.** The spec regresses on "the sector index" (F04 daily variant, F12) and subtracts "sector R" (F09). No sector index is ingested. `own_sector_returns` is the return of the other universe members of the name's sector, weighted by the previous session's market cap, without the name itself. F06 and F09 use the market cap of the day, as the spec's notation says.
7. **Readings of the spec table.**
   - F04: the daily variant is the one computed (regression over 252 sessions on the broad index and the own-sector return; sum of the residuals of the window without its last 21 sessions, over their standard deviation). The monthly variant (`residual_momentum_monthly`) is written and tested but not wired: it needs SMB and HML, which need fundamentals.
   - F08 "residualised vs sector": the return less the equal-weighted mean of the universe names of the sector (the residual of a regression on sector dummies). Names without a sector form one group, as in the preprocessing.
   - F09 "-R(5,0) minus sector R(5,0)" is read as `-(R - sector R)`.
   - F12: residual standard deviation with `n - 3` degrees of freedom, not annualised.
   - F18: the month is that of the next session; the past months are the same calendar month of the 10 previous years, each measured from month-end close to month-end close.
8. **F17x.** The interaction `DELIV_X_RET` is emitted as its own feature next to F17.
9. **Config schemas moved** to `bt/factors/config.py` (one file `config/factors.yaml`, one loader); `bt/factors/preprocess.py` re-exports the names it had.

## Checked against sources

| Factor | Result | Source |
|---|---|---|
| F11 BETA_BAB | VERIFIED. Equation 14: beta = correlation x stock volatility / market volatility; volatilities from one year of daily log returns (at least 120 days), correlation from five years of overlapping 3-day log returns (at least 750 days). Equation 15: 0.6 x beta + 0.4 x 1. | Frazzini and Pedersen, "Betting against beta", JFE 2014: https://research-api.cbs.dk/ws/portalfiles/portal/60082899/lasse_heje_pedersen_et_al_betting_against_beta_publishersversion.pdf (the 2010 working paper at https://conference.nber.org/confer/2010/BEf10/Frazzini.pdf uses a different estimator and w = 0.5; the published version is followed) |
| F07 FIP | VERIFIED, and the spec is inconsistent. Equation 1: ID = sign(PRET) x (%neg - %pos) over the 12 months that skip the last one; "a large ID measure signifies discrete information, while a small ID measure signifies continuous information"; momentum is stronger for low ID. | Da, Gurun and Warachka, "Frog in the pan", RFS 2014: https://academicweb.nd.edu/~zda/Frog.pdf |
| F03 NMS | SECONDARY for the shape: return over the standard deviation of one year of daily returns, for 6 and 12 months; z-scores across the eligible names; 50/50 average; `1 + Z` or `1 / (1 - Z)`. UNVERIFIED: the price dates and cut-off, whether log returns are used, and any cap on z. | Summary of the methodology: https://freefincal.com/nifty200-momentum-30-index-a-new-strategy-index-from-the-nse/ . The two NSE white papers (https://www.niftyindices.com/docs/default-source/indices/nifty200-momentum-30/nifty200_momentum_30_index_whitepaper_sep_20.pdf , https://www.niftyindices.com/docs/default-source/indices/nifty200-momentum-30/momentum-strategy-whitepaper_2026.pdf) only say "6-month and 12-month price return, adjusted for volatility". The methodology document (https://niftyindices.com/Methodology/Method_NIFTY_Equity_Indices.pdf , page 193) could not be read that far. |

The other factors are computed as the spec table writes them; the papers behind them were not opened and they stay UNVERIFIED in the catalogue.

## Finding for the user: F07

The spec gives F07 as `sign(R(252,21)) x (pct_neg_days - pct_pos_days)` with sign "+ (higher = smoother trend)". By the paper that formula is the information discreteness, and a higher value is a jumpier path, not a smoother one. The factor is computed as **minus** the paper's measure, which matches the spec's sign and its words but not its formula as written. Two things remain open and are not decided here: whether that is what was meant, and whether the measure should enter alone at all, since the paper's result is about momentum *conditional* on it (a steady loser scores as high as a steady winner).

## Not met

- **The ticket's acceptance** ("NSE momentum index constituents overlap >= 80%", spec 04 T7) is not run. It needs real prices, Nifty 200 membership, F&O eligibility and the index's constituent history. `momentum_basket` and `overlap_share` are the two functions the check needs; the index's buffer rule for existing members is not implemented.
- **Inputs that do not exist yet**: sector classification, free-float market cap, Nifty 500 and Nifty 50 return series, a risk-free series. A job that builds a `PricePanel` from the portal is therefore not written; all tests are on synthetic panels.
- **Carried prices are the caller's adjusted prices.** The panel must be adjusted with the corporate actions known at its last row (the portal view), as the momentum baseline does.

## Effect on the pitfall catalogue

None on the counts (17 enforced, 8 partial, 2 waiting). P1's guard now also names `audit_causal_features`.

## Evidence

- `tests/unit/factors/test_price_volume.py`: 37 tests. Each of the 19 outputs is compared, on 5 dates x 24 names, with its definition written with loops, `np.std`, `np.median`, `np.corrcoef` and `np.linalg.lstsq` (same values to 1e-7, values missing in the same places) on a panel with a late listing, a 3-session and a 12-session halt, a sector change, a name without sector and names outside the universe. The pieces by hand: carried prices and returns, rolling regression, sector means, the momentum score, the sign of the information discreteness, monthly residual momentum, median and MAD, seasonality. The last date goes through the P2-10 pipeline.
- P1: no factor value changes when later sessions are added (6 cuts, exact equality); a feature that reads the next close and a z-score over the whole sample are both found.
