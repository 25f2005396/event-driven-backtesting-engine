from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import backtester

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from backtester import Backtest, BacktestConfig, MovingAverageCrossover  # noqa: E402
from backtester.sample import sample_data, sample_prices  # noqa: E402

APP = Path(backtester.__file__).parent / "dashboard" / "app.py"


def button(app):
    return next(b for b in app.sidebar.button if b.label == "Run backtest")


def field(items, label):
    return next(item for item in items if item.label == label)


def test_run_and_compare_all_strategies():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    strategies = field(app.sidebar.multiselect, "Strategies")
    strategies.set_value(strategies.options)
    app.run()
    button(app).click().run()
    assert not app.exception
    summary = app.dataframe[0].value
    assert list(summary.columns) == [*strategies.options, "Buy and hold"]
    assert any("Settings tried this session: 3" in c.value for c in app.caption)


def test_dashboard_shows_the_engine_results_for_the_chosen_settings():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    inputs = app.sidebar.number_input
    field(inputs, "Commission (%)").set_value(0.2)
    field(inputs, "Minimum commission per order").set_value(3.0)
    field(inputs, "Slippage (%)").set_value(0.1)
    field(inputs, "Tax on purchases (%)").set_value(0.05)
    field(inputs, "Tax on sales (%)").set_value(0.15)
    field(inputs, "Borrow fee (% a year)").set_value(8.0)
    field(inputs, "Short average (days)").set_value(10)
    field(app.sidebar.date_input, "From").set_value(date(2020, 6, 1))
    app.run()
    button(app).click().run()
    assert not app.exception

    config = BacktestConfig(
        commission_rate=0.002, commission_min=3, slippage_rate=0.001, buy_tax_rate=0.0005,
        sell_tax_rate=0.0015, borrow_rate=0.08,
    )
    data = {s: f.loc["2020-06-01":] for s, f in sample_data().items()}
    expected = Backtest(data, MovingAverageCrossover(10, 50), config).run()
    shown = app.session_state["run"][1]["Moving average crossover"]
    pd.testing.assert_frame_equal(shown.account, expected.account)
    pd.testing.assert_frame_equal(shown.trades, expected.trades)
    final = app.dataframe[0].value.loc["Final equity", "Moving average crossover"]
    assert final == f"{expected.equity.iloc[-1]:,.2f}"


def test_invalid_settings_show_a_message():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    field(app.sidebar.number_input, "Short average (days)").set_value(80)
    app.run()
    assert not app.exception
    assert "short_window must be smaller" in app.error[0].value


def test_no_symbols_shows_a_prompt():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    field(app.sidebar.multiselect, "Symbols").set_value([])
    app.run()
    assert not app.exception
    assert "at least one symbol" in app.info[0].value


def test_uploaded_csv_files():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.sidebar.radio[0].set_value("Upload CSV files").run()
    if not hasattr(app.sidebar, "file_uploader"):
        pytest.skip("this Streamlit version cannot simulate uploads in tests")
    good = sample_prices(bars=120).to_csv().encode()
    app.sidebar.file_uploader[0].set_value([("MINE.csv", good, "text/csv")]).run()
    button(app).click().run()
    assert not app.exception
    assert field(app.selectbox, "Symbol").options == ["MINE"]

    bad = good.replace(b"close", b"last")
    app.sidebar.file_uploader[0].set_value([("BAD.csv", bad, "text/csv")]).run()
    assert not app.exception
    assert "BAD: missing columns: close" in app.error[0].value
