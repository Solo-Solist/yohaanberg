# ADR 0044: P2 research core implementation choices (research UI)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-16: `bt/research_ui/`, `save_report` in `bt/factors/stage_a.py`, the `research-ui` compose service, the `UV_EXTRAS` build argument, and a fix to the image build.

## Decisions

1. **Two pages, both read-only.**
   - *Factor explorer*: reads the Stage A reports saved as JSON under `<runs>/stage_a/` (`save_report` writes `stage-a-<last session>.json` and the HTML page next to it). Report and horizon are chosen in the sidebar. A table of all factors; for one factor its status with the reasons, the decile returns (equal or cap weights), the IC by age of the factor value, and the IC by sub-period, size tercile and regime.
   - *Data validation*: reads `ops.dq_result`. For a business date, the latest run of each rule and dataset, failures first and blocking ones before warnings; then the recent dates with their counts. A rule that checked nothing and failed nothing is shown as NOT JUDGED, never as a pass. The page sets its database session to read-only and shows the class of a database error, never its text (which can hold the connection string).
2. **The UI computes nothing.** `bt/research_ui/data.py` turns a saved report and the stored results into rows; it has no Streamlit in it and is tested on its own. Statistics stay in `bt/factors/stage_a.py`.
3. **Streamlit, as the build plan names it**, as an optional extra (`research-ui`) so the service image does not carry it; the dev group has it for the tests. The pages are tested headless with Streamlit's `AppTest`.
4. **Charts.** Two, both one series of bars over an ordered axis (deciles; age of the factor value). One colour, stepped for the light and the dark surface and checked with the palette validator (contrast at least 3:1 on both); thin bars with a rounded data end; values in the tooltip and in a table under the chart. No second axis, no colour scale.
5. **Nothing leaves the host.** The launcher (`python -m bt.research_ui`) switches Streamlit's usage statistics off and names the browser address, because Streamlit otherwise asks an outside service for the machine's public address when it binds to every interface. It binds to loopback unless `BT_RESEARCH_UI_HOST` says otherwise.
6. **Compose service `research-ui`** in the `research` profile: its own image (`UV_EXTRAS="--extra research-ui"`), read-only root, the runs directory mounted read-only, the database DSN as a secret, published on `BT_BIND_ADDR` only (loopback by default), health check on `/_stcore/health`. It holds no broker credentials (spec 11 D3).

## Fault found and fixed: images could ship the previous build's code

`docker/Dockerfile` installed the project with `uv sync --no-editable` and a cache mount for uv. uv decides whether its cached build of a local project is still valid from `pyproject.toml` alone, and the cache mount outlives a build. A change under `bt/` that left `pyproject.toml` untouched produced an image with the code of the build before. Seen here: the rebuilt UI image did not contain a change made to the launcher a minute earlier. The install step now has `--reinstall-package bharatterminal`. This affected every image since P0; no image has been deployed anywhere.

## Not met

- **"Opens on research host"**: it opens in the build environment, as a process and as the container next to Postgres (browser check of both pages, and an integration test of the service). No research host exists yet.
- **Real content**: no report from real data (ADR 0043) and no stored data-quality result from a real session (no job runs the rules yet, see P1-18), so on a fresh install both pages say that there is nothing to show.
- **No login.** The UI has no authentication of its own; it relies on being published on loopback or the VPN address only, like the other internal services.
- The CI change (the stack now builds and starts `research-ui`) is unverified until pushed.

## Evidence

- `tests/unit/research_ui/test_research_ui.py`: 13 tests. Saved reports are found newest first and read back; a file that is not a report is refused; the rows carry the report's numbers; the chart specifications; the app run headless on a saved report (metrics, selectors, switching factor, horizon and weights); the empty and broken states; the validation page with stored results (blocking, warnings only, clean, empty) and without a database; a failed connection does not show the DSN; the launcher's arguments.
- `tests/integration/test_research_ui_dq.py`: the latest run of a rule supersedes an earlier failure, the ordering, the per-date counts, against Postgres; the service answers on its port.
