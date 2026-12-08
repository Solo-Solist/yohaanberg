# BharatTerminal

Internal quant research and trading terminal for Indian markets (NSE/BSE cash, F&O, macro).

- Deterministic quant core produces signals. LLMs only extract features and explain.
- Execution is manual (decision R21): the system writes trade tickets and Kite basket CSVs. It never places, modifies or cancels orders.
- Capital follows evidence: gates G1-G11, 63 sessions of paper trading, then a pilot.

Build status and how to run are in `docs/`. Architecture decisions are in `docs/adr/`.
