# BharatTerminal

Internal quant research and trading terminal for Indian markets (NSE/BSE cash, F&O, macro).

- A deterministic quant core produces signals. LLMs only extract features and explain.
- Execution is manual (decision R21): the system writes trade tickets and Kite basket CSVs. It never places, modifies or cancels orders, and CI blocks any code that could.
- Capital follows evidence: gates G1-G11, 63 sessions of paper trading, then a pilot.

| Where | What |
|---|---|
| `docs/build-status.md` | What is built, with acceptance evidence, and what needs the user |
| `docs/first-run.md` | From an empty machine to the first orders on paper |
| `docs/development.md` | How to run, test and contribute |
| `docs/secrets.md` | Secrets with sops + age |
| `docs/recovery.md` | What to do when a machine, the database or a table is lost |
| `docs/spec/` | Spec pack: decision register, build plan (about 100 tickets), section specs |
| `docs/adr/` | One architecture decision record per register row |

```bash
make setup && make check    # lint, types, gates, unit tests
make up                     # core stack on http://127.0.0.1:8080
```
