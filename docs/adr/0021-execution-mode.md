# ADR 0021: Execution mode

- Register id: R21
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

Spec assumed API orders via OpenAlgo under the SEBI retail algo framework.

## Decision

**MANUAL TRADING (user decision 2026-12-08).** The system never sends, modifies or cancels orders. It produces trade tickets (side, qty, limit band, urgency, expected cost, reason) and a Kite basket CSV; the trader places orders in the broker app and logs fills (form or tradebook import). Broker APIs are used read-only (quotes, holdings, positions, tradebook). OpenAlgo order path, OMS submission, static-IP whitelisting, algo undertaking, rate limiter and auto kill-switch cancellation are out of scope; kill levels become alerts with prescribed manual actions. Overrides R5, R6, R16, R17 order-path parts and 11 s4.4-4.5, s5. Manual-mode adjustments: E1/E2 weekly rebalance + daily risk-only tickets, ~20 tickets/day cap, 5d sleeve weight 0.1, brackets as broker GTT/OCO placed by the trader, O3 only if hedges can be done twice daily, override log scored as its own signal.

## Where it is enforced

`tools/grep_gate.py` rules `R21-order-call`, `R21-order-endpoint`, `R21-order-sdk` (no inline opt-out); compose has no broker order gateway; `bt/live` docstring.
