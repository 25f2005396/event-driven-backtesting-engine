"""Streamlit dashboard. It displays engine output and performs no trading logic itself."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from backtester import (
    BacktestConfig,
    BuyAndHold,
    DataError,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    TrialLog,
    compare,
    load_csv,
    summary_table,
)
from backtester.dashboard import charts
from backtester.sample import sample_data

BENCHMARK = BuyAndHold.name
PERCENTAGES = ["Cumulative return", "CAGR", "Volatility", "Maximum drawdown", "Win rate"]
STRATEGIES = [MovingAverageCrossover.name, MeanReversion.name, Momentum.name]


def choose_data() -> dict[str, pd.DataFrame]:
    source = st.sidebar.radio("Dataset", ["Synthetic sample", "Upload CSV files"])
    if source == "Synthetic sample":
        data = sample_data()
        chosen = st.sidebar.multiselect("Symbols", list(data), default=list(data))
        return {symbol: data[symbol] for symbol in chosen}
    files = st.sidebar.file_uploader(
        "One file per symbol", type="csv", accept_multiple_files=True,
        help="Columns: date, open, high, low, close, volume. The file name is the symbol.",
    )
    data = {}
    for file in files or []:
        symbol = Path(file.name).stem
        if symbol in data:
            raise DataError(f"two files are named {symbol}")
        data[symbol] = load_csv(file, symbol)
    return data


def choose_period(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    first = min(frame.index[0] for frame in data.values()).date()
    last = max(frame.index[-1] for frame in data.values()).date()
    left, right = st.sidebar.columns(2)
    # Keys include the range so that a new dataset resets the dates.
    start = left.date_input("From", first, first, last, key=f"from {first} {last}")
    end = right.date_input("To", last, first, last, key=f"to {first} {last}")
    if start >= end:
        raise DataError("the start date must be before the end date")
    selected = {
        symbol: frame.loc[pd.Timestamp(start) : pd.Timestamp(end)]
        for symbol, frame in data.items()
    }
    empty = [symbol for symbol, frame in selected.items() if frame.empty]
    if empty:
        raise DataError(f"no bars in this period for {', '.join(empty)}")
    return selected


def choose_strategies() -> list:
    names = st.sidebar.multiselect("Strategies", STRATEGIES, default=STRATEGIES[:1])
    long_only = st.sidebar.toggle("Long only", help="Hold cash instead of short positions.")
    chosen = []
    with st.sidebar.expander("Strategy settings"):
        if MovingAverageCrossover.name in names:
            short = st.number_input("Short average (days)", 1, 250, 20)
            long = st.number_input("Long average (days)", 2, 500, 50)
            chosen.append(MovingAverageCrossover(short, long, long_only))
        if MeanReversion.name in names:
            window = st.number_input("Mean reversion window (days)", 2, 250, 20)
            entry = st.number_input("Entry distance (deviations)", 0.5, 5.0, 2.0, 0.1)
            exit_ = st.number_input("Exit distance (deviations)", 0.0, 4.0, 0.5, 0.1)
            chosen.append(MeanReversion(window, entry, exit_, long_only))
        if Momentum.name in names:
            chosen.append(Momentum(st.number_input("Momentum period (days)", 1, 500, 60), long_only))
    return chosen


def choose_config() -> BacktestConfig:
    with st.sidebar.expander("Capital, costs and orders"):
        capital = st.number_input("Initial capital", 1_000.0, None, 100_000.0, 1_000.0)

        def percent(label: str, default: float) -> float:
            return st.number_input(label, 0.0, 50.0, default, 0.01, format="%.3f") / 100

        return BacktestConfig(
            initial_capital=capital,
            commission_rate=percent("Commission (%)", 0.05),
            commission_min=st.number_input("Minimum commission per order", 0.0, None, 0.0, 1.0),
            slippage_rate=percent("Slippage (%)", 0.05),
            buy_tax_rate=percent("Tax on purchases (%)", 0.0),
            sell_tax_rate=percent("Tax on sales (%)", 0.0),
            borrow_rate=percent("Borrow fee (% a year)", 3.0),
            order_type=st.selectbox("Order type", ["market", "limit"]),
            limit_offset=percent("Limit distance from close (%)", 0.5),
        )


def format_summary(table: pd.DataFrame) -> pd.DataFrame:
    def text(column: str, value: float) -> str:
        if pd.isna(value):
            return "n/a"
        if column in PERCENTAGES:
            return f"{value:.1%}"
        if column == "Closed trades":
            return f"{value:,.0f}"
        return f"{value:,.2f}"

    return pd.DataFrame(
        {row: [text(c, table.loc[row, c]) for c in table.columns] for row in table.index},
        index=table.columns,
    )


def show_details(data: dict[str, pd.DataFrame], results: dict) -> None:
    left, right = st.columns(2)
    name = left.selectbox("Strategy", list(results))
    symbol = right.selectbox("Symbol", list(data))
    result = results[name]
    st.plotly_chart(charts.trade_chart(data[symbol], result, symbol), width="stretch")

    trades = result.trades[result.trades["symbol"] == symbol]
    st.subheader("Closed trades")
    if trades.empty:
        st.write("No trades were closed.")
    else:
        dates = {c: st.column_config.DateColumn() for c in ("entry_date", "exit_date")}
        prices = ["entry_price", "exit_price", "gross_pnl", "costs", "net_pnl"]
        st.dataframe(trades.round(dict.fromkeys(prices, 2)), hide_index=True, column_config=dates)
        st.download_button(
            "Download trades", trades.to_csv(index=False), f"trades_{symbol}.csv", "text/csv"
        )
    if held := result.open_positions.get(symbol):
        st.write(f"Still open at the end: {held:,} shares.")
    with st.expander("All orders"):
        orders = result.orders[result.orders["symbol"] == symbol]
        dates = {c: st.column_config.DateColumn() for c in ("timestamp", "closed_at")}
        st.dataframe(orders, hide_index=True, column_config=dates)


def main() -> None:
    st.set_page_config(page_title="Backtesting engine", layout="wide")
    st.title("Event-driven backtesting engine")
    st.caption("Results are simulations. They do not establish future profitability.")
    try:
        data = choose_data()
        if not data:
            st.info("Choose at least one symbol, or upload a CSV file, to begin.")
            return
        data = choose_period(data)
        strategies = choose_strategies()
        config = choose_config()
    except ValueError as error:  # includes DataError
        st.error(f"Please check the settings: {error}")
        return

    if st.sidebar.button("Run backtest", type="primary", width="stretch"):
        log = st.session_state.setdefault("trials", TrialLog())
        with st.spinner("Running"):
            st.session_state["run"] = (data, compare(data, strategies, config, log=log))
    if "run" not in st.session_state:
        st.info("Choose the settings on the left, then select Run backtest.")
        return

    data, results = st.session_state["run"]
    st.caption("Showing the last run. Select Run backtest again after changing a setting.")
    st.caption(
        f"Settings tried this session: {len(st.session_state['trials'])}. The more that are "
        "tried on the same data, the more likely the best result is due to chance."
    )
    for name, result in results.items():
        if result.stopped_early:
            st.warning(f"{name} stopped early because equity reached zero.")
    comparison, details = st.tabs(["Comparison", "Trades"])
    with comparison:
        st.plotly_chart(charts.equity_chart(results, BENCHMARK), width="stretch")
        st.dataframe(format_summary(summary_table(results)), height=530)
        st.plotly_chart(charts.drawdown_chart(results, BENCHMARK), width="stretch")
    with details:
        show_details(data, results)


main()
