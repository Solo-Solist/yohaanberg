"""The research UI (ticket P2-16): a factor explorer over the Stage A reports and the
data-validation results. Read-only; it runs on the research host and holds no broker
credentials (spec 11 D3).

Start it with ``python -m bt.research_ui``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import psycopg
import streamlit as st

from bt.common.settings import get_settings
from bt.research_ui import charts, data

STAGE_A_DIR = "stage_a"  # under the runs directory


def reports_dir() -> Path:
    return get_settings().runs_root / STAGE_A_DIR


def _theme() -> charts.Theme:
    kind = getattr(st.context.theme, "type", None)
    return "dark" if kind == "dark" else "light"


def _table(rows: list[dict[str, Any]], formats: dict[str, str] | None = None) -> None:
    config = {
        name: st.column_config.NumberColumn(format=fmt) for name, fmt in (formats or {}).items()
    }
    st.dataframe(rows, hide_index=True, width="stretch", column_config=config)


# ------------------------------------------------------------------- factor explorer


def factor_explorer() -> None:
    st.title("Factor explorer")
    directory = reports_dir()
    files = data.list_reports(directory)
    if not files:
        st.info(
            f"No Stage A report in {directory}. A report is written with "
            "bt.factors.stage_a.save_report(report, directory)."
        )
        return
    chosen = st.sidebar.selectbox("Report", files, format_func=lambda path: path.stem)
    try:
        report = data.load_report(chosen)
    except data.ReportError as error:
        st.error(str(error))
        return
    available = data.horizons(report)
    primary = int(report["primary_horizon"])
    horizon = st.sidebar.selectbox("Horizon (sessions)", available, index=available.index(primary))

    statuses = [status["status"] for status in report["status"]]
    first, second, third, fourth = st.columns(4)
    first.metric("Factors", len(statuses))
    second.metric("Live", statuses.count("LIVE"))
    third.metric("Candidate", statuses.count("CANDIDATE"))
    fourth.metric("Sessions", report["sessions"])
    st.caption(
        f"{report['first']} to {report['last']}. Status is decided on the {primary}-session "
        f"horizon; the statistics below are for {horizon} sessions."
    )
    for note in report["notes"]:
        st.caption(note)

    st.subheader("All factors")
    _table(
        data.summary_rows(report, horizon),
        {
            "mean IC": "%.4f",
            "ICIR": "%.2f",
            "t (NW)": "%.2f",
            "t (every h-th date)": "%.2f",
            "monotonicity": "%.2f",
            "spread p.a. (%)": "%.1f",
            "top decile turnover (%)": "%.1f",
            "coverage (%)": "%.1f",
        },
    )

    st.subheader("One factor")
    name = st.selectbox("Factor", data.factor_names(report))
    result = data.factor_result(report, name, horizon)
    status = next(s for s in report["status"] if s["factor"] == name)
    if status["status"] == "LIVE":
        st.success(
            f"{name} is LIVE on the {primary}-session horizon.", icon=":material/check_circle:"
        )
    else:
        reasons = "\n".join(f"- {reason}" for reason in status["reasons"])
        st.warning(f"{name} is a CANDIDATE, not live:\n\n{reasons}", icon=":material/info:")

    left, right = st.columns(2)
    with left:
        st.markdown("**Mean forward return by decile**")
        weights = st.radio("Weights", ["equal", "cap"], horizontal=True)
        rows = data.decile_rows(result, cast("Any", weights))
        if rows:
            st.altair_chart(charts.decile_chart(rows, horizon, _theme()), width="stretch")
            with st.expander("Values"):
                _table(rows, {"mean forward return (%)": "%.3f"})
        else:
            st.caption("No decile has a value: too few names with the factor and a return.")
    with right:
        st.markdown("**IC by age of the factor value**")
        rows = data.decay_rows(result)
        if rows:
            st.altair_chart(charts.decay_chart(rows, _theme()), width="stretch")
            half_life = result["half_life"]
            st.caption(
                "The IC never halves within the lags measured."
                if half_life is None
                else f"The IC has halved after {half_life} sessions."
            )
            with st.expander("Values"):
                _table(rows, {"mean IC": "%.4f"})
        else:
            st.caption("No IC could be measured.")

    formats = {"mean IC": "%.4f", "t (NW)": "%.2f"}
    for title, key in (
        ("By sub-period", "sub_periods"),
        ("By size tercile", "size"),
        ("By regime", "regimes"),
    ):
        pieces = data.slice_rows(result, cast("Any", key))
        if pieces:
            st.markdown(f"**{title}**")
            _table(pieces, formats)


# -------------------------------------------------------------------- data validation


def data_validation() -> None:
    st.title("Data validation")
    dsn = get_settings().postgres_dsn
    if dsn is None:
        st.info("No database is configured (BT_POSTGRES_DSN), so there are no results to show.")
        return
    try:
        with psycopg.connect(str(dsn), connect_timeout=5, autocommit=True) as conn:
            conn.execute("SET default_transaction_read_only = on")
            overview = data.dq_overview(conn)
            if not overview:
                st.info("No data-quality result has been stored yet.")
                return
            dates = [row["business date"] for row in overview]
            day = st.sidebar.selectbox("Business date", dates)
            rows = data.dq_latest(conn, day)
    except psycopg.Error as error:
        st.error(f"The database cannot be read: {type(error).__name__}.")
        return

    outcomes = [row.outcome for row in rows]
    blocking = sum(1 for row in rows if row.outcome == "FAIL" and row.severity == "BLOCK")
    first, second, third, fourth = st.columns(4)
    first.metric("Rules run", len(rows))
    second.metric("Blocking failures", blocking)
    third.metric("Other failures", outcomes.count("FAIL") - blocking)
    fourth.metric("Not judged", outcomes.count("NOT JUDGED"))
    if blocking:
        st.error(
            f"{day}: {blocking} blocking failure(s). The dataset is not published.",
            icon=":material/block:",
        )
    elif "FAIL" in outcomes:
        st.warning(f"{day}: published with warnings.", icon=":material/warning:")
    else:
        st.success(f"{day}: no rule failed.", icon=":material/check_circle:")

    st.subheader(f"Rules for {day}")
    _table([row.as_row() for row in rows])
    st.subheader("Recent business dates")
    _table(overview)


# -------------------------------------------------------------------------------- page


def main() -> None:
    st.set_page_config(page_title="BharatTerminal research", layout="wide")
    pages = [
        st.Page(factor_explorer, title="Factor explorer", url_path="factors", default=True),
        st.Page(data_validation, title="Data validation", url_path="data"),
    ]
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
