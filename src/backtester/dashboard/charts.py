"""Plotly charts used by the dashboard."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import cycle

import pandas as pd
import plotly.graph_objects as go

from ..engine import BacktestResult
from ..metrics import drawdown

COLOURS = ["#2a6fbb", "#d9822b", "#3a9268", "#8a5fb0"]
BENCHMARK = "#8b949e"


def _layout(figure: go.Figure, title: str, y_format: str) -> go.Figure:
    figure.update_layout(
        title=title, height=380, hovermode="x unified", margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=-0.15),
    )
    figure.update_yaxes(tickformat=y_format)
    return figure


def _lines(series: Mapping[str, pd.Series], benchmark: str | None) -> go.Figure:
    figure = go.Figure()
    colours = cycle(COLOURS)
    for name, values in series.items():
        reference = name == benchmark
        line = dict(color=BENCHMARK, dash="dash") if reference else dict(color=next(colours))
        figure.add_scatter(x=values.index, y=values, name=name, mode="lines", line=line)
    return figure


def equity_chart(results: Mapping[str, BacktestResult], benchmark: str | None) -> go.Figure:
    figure = _lines({name: r.equity for name, r in results.items()}, benchmark)
    return _layout(figure, "Simulated equity after costs", ",.0f")


def drawdown_chart(results: Mapping[str, BacktestResult], benchmark: str | None) -> go.Figure:
    figure = _lines({name: drawdown(r.equity) for name, r in results.items()}, benchmark)
    return _layout(figure, "Drawdown from the previous peak", ".0%")


def trade_chart(prices: pd.DataFrame, result: BacktestResult, symbol: str) -> go.Figure:
    figure = go.Figure()
    figure.add_scatter(
        x=prices.index, y=prices["close"], name="Close", mode="lines",
        line=dict(color=BENCHMARK, width=1.3),
    )
    fills = result.fills[result.fills["symbol"] == symbol]
    for name, rows, marker, colour in (
        ("Buy", fills[fills["quantity"] > 0], "triangle-up", COLOURS[2]),
        ("Sell", fills[fills["quantity"] < 0], "triangle-down", "#c0453b"),
    ):
        figure.add_scatter(
            x=rows["timestamp"], y=rows["price"], name=name, mode="markers",
            marker=dict(symbol=marker, color=colour, size=9),
            customdata=rows["quantity"].abs(),
            hovertemplate="%{customdata:,} at %{y:,.2f}",
        )
    return _layout(figure, f"{symbol}: price and fills", ",.2f")
