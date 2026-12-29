"""The two charts of the factor explorer (ticket P2-16), as Vega-Lite specifications.

Both are one series of bars over an ordered axis: one colour, thin bars with a rounded
data end, hairline grid, the values in the tooltip and in the table next to the chart.
The blue is the first categorical slot of the palette, stepped for the page's theme.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import altair as alt

Theme = Literal["light", "dark"]
SERIES = {"light": "#257de0", "dark": "#338ced"}
GRID = {"light": "#e6e6e6", "dark": "#333333"}
TEXT = {"light": "#666666", "dark": "#9c9c9c"}
BAR_WIDTH = 20


def _axis(theme: Theme, *, grid: bool, number_format: str | None = None) -> alt.Axis:
    axis = alt.Axis(
        grid=grid,
        gridColor=GRID[theme],
        domainColor=GRID[theme],
        tickColor=GRID[theme],
        labelColor=TEXT[theme],
        titleColor=TEXT[theme],
        labelAngle=0,
    )
    if number_format is not None:
        axis.format = number_format
    return axis


def _bars(
    rows: Sequence[dict[str, Any]],
    *,
    x: str,
    y: str,
    x_title: str,
    y_title: str,
    y_format: str,
    theme: Theme,
) -> alt.Chart:
    chart: alt.Chart = (
        alt.Chart(alt.InlineData(values=list(rows)))
        .mark_bar(color=SERIES[theme], width=BAR_WIDTH, cornerRadiusEnd=4)
        .encode(
            x=alt.X(f"{x}:O", title=x_title, axis=_axis(theme, grid=False)),
            y=alt.Y(f"{y}:Q", title=y_title, axis=_axis(theme, grid=True, number_format=y_format)),
            tooltip=[
                alt.Tooltip(f"{x}:O", title=x_title),
                alt.Tooltip(f"{y}:Q", title=y_title, format=y_format),
            ],
        )
        .properties(height=260)
        .configure_view(stroke=None)
    )
    return chart


def decile_chart(rows: Sequence[dict[str, Any]], horizon: int, theme: Theme = "light") -> alt.Chart:
    """Mean forward return of each decile, lowest score on the left."""
    return _bars(
        rows,
        x="decile",
        y="mean forward return (%)",
        x_title="Decile (1 = lowest score)",
        y_title=f"Mean {horizon}-session return (%)",
        y_format=".2f",
        theme=theme,
    )


def decay_chart(rows: Sequence[dict[str, Any]], theme: Theme = "light") -> alt.Chart:
    """Mean IC of the factor as it was L sessions earlier."""
    return _bars(
        rows,
        x="lag",
        y="mean IC",
        x_title="Age of the factor value (sessions)",
        y_title="Mean rank IC",
        y_format=".3f",
        theme=theme,
    )
