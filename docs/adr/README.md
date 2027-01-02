# Architecture decision records

One ADR per row of the decision register in `docs/spec/00-README.md` (ticket P0-09).
The register stays the source of truth; an ADR is changed only together with it.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-database.md) | Database | Accepted |
| [0002](0002-orchestrator.md) | Orchestrator | Accepted |
| [0003](0003-tradable-universe-liquidity.md) | Tradable universe liquidity | Accepted |
| [0004](0004-delisting-return.md) | Delisting return | Accepted |
| [0005](0005-execution-timing.md) | Execution timing | Accepted, partly superseded |
| [0006](0006-kill-switch.md) | Kill switch | Accepted, partly superseded |
| [0007](0007-position-limits-in-pre-trade-checks.md) | Position limits in pre-trade checks | Accepted |
| [0008](0008-paper-trading-length.md) | Paper trading length | Accepted |
| [0009](0009-calibration-bar.md) | Calibration bar | Accepted |
| [0010](0010-signal-horizon.md) | Signal horizon | Accepted |
| [0011](0011-size-factor.md) | Size factor | Accepted |
| [0012](0012-llm-signals.md) | LLM signals | Accepted |
| [0013](0013-shorting.md) | Shorting | Accepted |
| [0014](0014-longs-via-futures.md) | Longs via futures | Accepted |
| [0015](0015-options.md) | Options | Accepted |
| [0016](0016-automation.md) | Automation | Accepted, partly superseded |
| [0017](0017-market-orders.md) | Market orders | Accepted |
| [0018](0018-hosting.md) | Hosting | Accepted, partly superseded |
| [0019](0019-fundamentals-vintage.md) | Fundamentals vintage | Accepted |
| [0020](0020-timestamps.md) | Timestamps | Accepted |
| [0021](0021-execution-mode.md) | Execution mode | Accepted |
| [0022](0022-p0-implementation-choices.md) | P0 implementation choices | Accepted |
| [0023](0023-p1-data-spine-choices.md) | P1 data spine choices (first batch) | Accepted |
| [0024](0024-p1-delivery-fo-bse-choices.md) | P1 data spine choices (second batch: delivery, F&O, BSE) | Accepted |
| [0025](0025-p1-corporate-actions-choices.md) | P1 data spine choices (third batch: corporate actions) | Accepted |
| [0026](0026-p1-adjustment-engine-choices.md) | P1 data spine choices (fourth batch: adjustment engine) | Accepted |
| [0027](0027-p1-delisting-returns-choices.md) | P1 data spine choices (fifth batch: delisting returns) | Accepted |
| [0028](0028-p1-index-membership-choices.md) | P1 data spine choices (sixth batch: index membership) | Accepted |
| [0029](0029-p1-releases-choices.md) | P1 data spine choices (seventh batch: releases and the lake reader) | Accepted |
| [0030](0030-p1-data-quality-choices.md) | P1 data spine choices (eighth batch: data-quality framework) | Accepted |
| [0031](0031-p2-market-rules-choices.md) | P2 research core choices (first batch: market rules registry) | Accepted |
| [0032](0032-p2-cost-model-choices.md) | P2 research core choices (second batch: cost model) | Accepted |
| [0033](0033-p2-data-portal-choices.md) | P2 research core choices (third batch: point-in-time data portal) | Accepted |
| [0034](0034-p2-vectorised-engine-choices.md) | P2 research core choices (fourth batch: vectorised engine) | Accepted |
| [0035](0035-p2-event-engine-choices.md) | P2 research core choices (fifth batch: event-driven engine, cash equities) | Accepted |
| [0036](0036-p2-metrics-choices.md) | P2 research core choices (sixth batch: metrics library) | Accepted |
| [0037](0037-p2-validation-library-choices.md) | P2 research core choices (seventh batch: validation library and gates G1 to G6) | Accepted |
| [0038](0038-p2-trial-registry-choices.md) | P2 research core choices (eighth batch: trial registry) | Accepted |
| [0039](0039-p2-pitfall-suite-choices.md) | P2 research core choices (ninth batch: pitfall suite) | Accepted |
| [0040](0040-p2-factor-preprocessing-choices.md) | P2 research core choices (tenth batch: factor preprocessing) | Accepted |
| [0041](0041-p2-baseline-portfolios-choices.md) | P2 research core choices (eleventh batch: baseline portfolios) | Accepted |
| [0042](0042-p2-price-volume-factor-choices.md) | P2 research core choices (twelfth batch: price and volume factors) | Accepted |
| [0043](0043-p2-single-factor-validation-choices.md) | P2 research core choices (thirteenth batch: single-factor validation, Stage A) | Accepted |
| [0044](0044-p2-research-ui-choices.md) | P2 research core choices (fourteenth batch: research UI, image build fix) | Accepted |
| [0045](0045-p3-targets-choices.md) | P3 signal choices (first batch: targets and overlap weights) | Accepted |
| [0046](0046-p3-linear-baseline-choices.md) | P3 signal choices (second batch: linear baseline, Stage B) | Accepted |
| [0047](0047-p3-tree-members-choices.md) | P3 signal choices (third batch: LightGBM regression and LambdaRank members, promotion rule) | Accepted |
| [0048](0048-p3-mlp-ensemble-choices.md) | P3 signal choices (fourth batch: MLP ensemble on numpy) | Accepted |
| [0049](0049-p3-ensemble-choices.md) | P3 signal choices (fifth batch: ensemble, neutralisation, smoothing, crowding guard) | Accepted |
| [0050](0050-p3-regime-model-choices.md) | P3 signal choices (sixth batch: regime model) | Accepted |
| [0051](0051-p3-risk-model-choices.md) | P3 risk choices (risk model BT-IND1) | Accepted |
| [0052](0052-p3-calibration-and-labels-choices.md) | P3 signal choices (seventh batch: calibration, expected returns, labels) | Accepted |
| [0053](0053-p3-optimiser-choices.md) | P3 portfolio choices (optimiser) | Accepted |
| [0054](0054-p3-pca-challenger-choices.md) | P3 risk choices (PCA challenger, shrinkage benchmark) | Accepted |
| [0055](0055-p3-sizing-choices.md) | P3 portfolio choices (sizing and drawdown control) | Accepted |
| [0056](0056-p3-var-stress-limits-choices.md) | P3 risk choices (VaR, stress scenarios, limits) | Accepted |
| [0057](0057-p4-signal-log-choices.md) | P4 live choices (signal log) | Accepted |
| [0058](0058-p4-paper-ledger-choices.md) | P4 live choices (paper ledger) | Accepted |
| [0059](0059-p4-trade-tickets-choices.md) | P4 live choices (trade tickets) | Accepted |
| [0060](0060-p4-execution-log-choices.md) | P4 live choices (execution log) | Accepted |
| [0061](0061-p4-broker-link-choices.md) | P4 live choices (read-only link to the broker) | Accepted |
| [0062](0062-p4-reconciliation-choices.md) | P4 live choices (comparison with the broker) | Accepted |
| [0063](0063-p4-alarm-choices.md) | P4 live choices (alarms) | Accepted |
| [0064](0064-p4-minute-prices-choices.md) | P4 live choices (prices during the day) | Accepted |
| [0065](0065-p4-terminal-choices.md) | P4 live choices (the screens of the terminal) | Accepted |
| [0066](0066-p4-daily-run-choices.md) | P4 live choices (the daily run) | Accepted |
| [0067](0067-p4-login-and-api-choices.md) | P4 live choices (login and API) | Accepted |
| [0068](0068-p4-schedule-choices.md) | P4 live choices (the schedule) | Accepted |
| [0069](0069-p4-monitoring-choices.md) | P4 live choices (monitoring) | Accepted |
| [0070](0070-p4-backup-choices.md) | P4 live choices (backups) | Accepted |
| [0089](0089-p4-first-evening-choices.md) | P4 choices (the first evening) | Accepted |
| [0094](0094-p4-real-files-choices.md) | P4 choices (what the real files of NSE changed) | Accepted |
| [0095](0095-p4-evening-computer-choices.md) | P4 choices (a computer that is on in the evening only) | Accepted |
