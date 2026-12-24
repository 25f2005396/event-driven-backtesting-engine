import math

import pandas as pd
import pytest

from backtester import BuyAndHold, Direction, Momentum, compare, summary_table
from backtester.engine import Backtest
from backtester.metrics import (
    cagr,
    cumulative_return,
    daily_returns,
    drawdown,
    sharpe_ratio,
    summarise,
    volatility,
)
from helpers import Scripted, bars, free_config

EQUITY = pd.Series([100.0, 110.0, 99.0, 108.9], index=pd.date_range("2024-01-01", periods=4))


def test_measures_match_hand_calculations():
    # Daily returns are +10%, -10%, +10%: mean 1/30, sample deviation sqrt(1/75).
    assert daily_returns(EQUITY).tolist() == pytest.approx([0.1, -0.1, 0.1])
    assert cumulative_return(EQUITY) == pytest.approx(0.089)
    assert volatility(EQUITY) == pytest.approx(math.sqrt(1 / 75) * math.sqrt(252))
    assert sharpe_ratio(EQUITY) == pytest.approx((1 / 30) / math.sqrt(1 / 75) * math.sqrt(252))
    assert drawdown(EQUITY).min() == pytest.approx(-0.1)


def test_cagr_uses_calendar_time():
    equity = pd.Series([100.0, 121.0], index=pd.to_datetime(["2020-01-01", "2021-12-31"]))
    assert cagr(equity) == pytest.approx(1.21 ** (365.25 / 730) - 1)


def test_undefined_measures_are_nan():
    flat = pd.Series([100.0] * 3, index=pd.date_range("2024-01-01", periods=3))
    assert math.isnan(sharpe_ratio(flat))
    assert math.isnan(cagr(flat.iloc[:1]))
    result = Backtest({"A": bars(10, 10, 10)}, BuyAndHold(), free_config()).run()
    assert math.isnan(summarise(result)["Win rate"])


def test_trade_statistics():
    script = {0: Direction.LONG, 1: Direction.FLAT, 2: Direction.LONG, 3: Direction.FLAT}
    # Buy 10 at 100 and sell at 110 (+100); buy 10 at 110 and sell at 105 (-50).
    result = Backtest({"A": bars(100, 100, 110, 110, 105)}, Scripted(script), free_config()).run()
    summary = summarise(result)
    assert (summary["Closed trades"], summary["Win rate"]) == (2, 0.5)
    assert summary["Profit factor"] == pytest.approx(2.0)
    assert summary["Final equity"] == 1050


def test_compare_adds_a_benchmark_and_keeps_names_unique():
    data = {"A": bars(*range(10, 30))}
    results = compare(data, [Momentum(2), Momentum(5)], free_config())
    assert list(results) == ["Momentum", "Momentum (2)", "Buy and hold"]
    assert list(summary_table(results).index) == list(results)
