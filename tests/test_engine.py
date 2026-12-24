import numpy as np
import pandas as pd
import pytest

from backtester import (
    Backtest,
    BacktestConfig,
    BuyAndHold,
    Direction,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
)
from backtester.portfolio import Portfolio
from backtester.sample import sample_data
from helpers import Scripted, bars, free_config

LONG, SHORT, FLAT = Direction.LONG, Direction.SHORT, Direction.FLAT


def run(data, script, **config):
    data = data if isinstance(data, dict) else {"A": data}
    return Backtest(data, Scripted(script), free_config(**config)).run()


def test_a_signal_fills_at_the_next_open():
    result = run(bars((10, 10, 10, 10), (20, 30, 20, 25), 25), {0: LONG})
    fill = result.fills.iloc[0]
    assert fill["timestamp"] == pd.Timestamp("2024-01-02")
    assert fill["price"] == 20
    # Sized at 1,000 / 10 = 100 shares, then cut to 50 because the open doubled.
    assert fill["quantity"] == 50
    assert result.orders.iloc[0]["status"] == "reduced"
    assert result.equity.tolist() == [1000, 1250, 1250]


def test_a_signal_on_the_last_bar_never_fills():
    result = run(bars(10, 10), {1: LONG})
    assert result.fills.empty
    assert result.orders.iloc[0]["status"] == "pending"


def test_full_run_with_costs_matches_a_hand_calculation():
    result = run(
        bars(100, 100, 90, 80, 80), {0: SHORT, 2: FLAT},
        allocation=0.5, commission_rate=0.01, slippage_rate=0.01, borrow_rate=0.365,
    )
    # Day 2: sell 5 at 99, commission 4.95       -> cash 1,490.05
    # Day 3: borrow 500 * 0.001 = 0.50           -> cash 1,489.55
    # Day 4: borrow 450 * 0.001 = 0.45, then buy 5 at 80.80 = 404, commission 4.04
    #                                            -> cash 1,081.06
    assert result.account["cash"].tolist() == pytest.approx(
        [1000, 1490.05, 1489.55, 1081.06, 1081.06]
    )
    assert result.equity.iloc[1] == pytest.approx(990.05)
    assert result.trades.iloc[0]["net_pnl"] == pytest.approx(81.06)
    assert result.account["slippage"].iloc[-1] == pytest.approx(5 * 1 + 5 * 0.8)


def test_borrow_fees_cover_weekends():
    data = bars(100, 100, 100, dates=["2024-01-04", "2024-01-05", "2024-01-08"])
    result = run(data, {0: SHORT}, borrow_rate=0.365)
    assert result.account["borrow_fees"].iloc[-1] == pytest.approx(1000 * 0.001 * 3)


def test_a_symbol_without_a_bar_does_not_trade_that_day():
    data = {"A": bars(10, 10, 10, 10), "B": bars(10, 20, dates=["2024-01-01", "2024-01-03"])}
    result = run(data, {0: {"B": LONG}, 1: {"B": FLAT}})
    assert result.fills["timestamp"].tolist() == [pd.Timestamp("2024-01-03")]
    assert len(result.signals) == 1


def test_closing_orders_fill_before_opening_orders():
    data = {"A": bars(10, 10, 10, 10), "B": bars(10, 10, 10, 10)}
    # Going long B needs the capacity released by closing A on the same bar.
    result = run(data, {0: {"A": LONG}, 2: {"B": LONG, "A": FLAT}})
    assert result.fills["symbol"].tolist() == ["A", "A", "B"]
    assert (result.fills["quantity"] == [50, -50, 50]).all()


def test_the_fill_check_uses_opening_prices_not_the_unknown_close():
    # A is held short and jumps to 15 by the close. Valued at the open of 10 there is
    # room for 50 shares of B; valued at that later close there would be none.
    data = {"A": bars(10, 10, (10, 15, 10, 15)), "B": bars(10, 10, 10)}
    result = run(data, {0: {"A": SHORT}, 1: {"B": LONG}})
    assert result.fills["quantity"].tolist() == [-50, 50]


def test_a_newer_signal_replaces_a_waiting_limit_order():
    result = run(bars(100, 100, 100, 100), {0: LONG, 1: SHORT},
                 order_type="limit", limit_offset=0.1)
    assert result.orders["status"].tolist() == ["cancelled", "pending"]


def test_limit_order_fills_when_reached():
    result = run(bars(100, 100, (100, 100, 85, 95)), {0: LONG},
                 order_type="limit", limit_offset=0.1)
    fill = result.fills.iloc[0]
    assert (fill["timestamp"].day, fill["price"]) == (3, 90)


def test_the_run_stops_when_equity_reaches_zero():
    result = run(bars(100, 100, 150, 250, 100), {0: SHORT})
    assert result.stopped_early
    assert len(result.account) == 4
    assert result.equity.iloc[-1] == -500  # a gap can carry a short past zero


def test_a_short_stays_within_equity_after_slippage():
    # 10 shares at 100 would leave equity of 990, which supports only 9.
    result = run(bars(100, 100), {0: SHORT}, slippage_rate=0.01)
    assert result.fills["quantity"].tolist() == [-9]
    assert result.account["short_value"].iloc[-1] <= result.equity.iloc[-1]


@pytest.mark.parametrize("order_type", ["market", "limit"])
@pytest.mark.parametrize("seed", range(5))
def test_every_opening_fill_respects_the_exposure_limit(seed, order_type, monkeypatch):
    checked = []
    original = Portfolio.apply_fill

    def apply_and_check(self, fill):
        before = self.positions[fill.symbol].quantity
        original(self, fill)
        after = self.positions[fill.symbol].quantity
        if after and (before * after <= 0 or abs(after) > abs(before)):
            # The engine has already marked every symbol at the open. A limit fill later
            # in the day is valued at its own price.
            market = fill.price if order_type == "limit" else self._prices[fill.symbol]
            others = [self._value(s) for s in self.positions if s != fill.symbol]
            exposure = abs(after) * market + sum(map(abs, others))
            assert exposure <= self.cash + after * market + sum(others) + 1e-6
            checked.append(fill)

    monkeypatch.setattr(Portfolio, "apply_fill", apply_and_check)
    rng = np.random.default_rng(seed)
    script = {
        i: {s: Direction(int(rng.integers(-1, 2))) for s in ("SAMPLE_A", "SAMPLE_B")}
        for i in range(0, 400, 3)
    }
    config = BacktestConfig(allocation=1, slippage_rate=0.01, commission_min=2,
                            order_type=order_type)
    Backtest(sample_data(), Scripted(script), config).run()
    assert len(checked) > 50


def test_two_signals_for_one_symbol_on_one_bar_are_an_error():
    class Twice(Scripted):
        def on_bar(self, history):
            for signal in super().on_bar(history):
                yield from (signal, signal)

    with pytest.raises(ValueError, match="more than one signal"):
        Backtest({"A": bars(10, 10)}, Twice({0: LONG}), free_config()).run()


def test_a_signal_for_an_unknown_symbol_is_an_error():
    with pytest.raises(ValueError, match="unknown symbol"):
        run(bars(10, 10), {0: {"Z": LONG}})


@pytest.mark.parametrize("order_type", ["market", "limit"])
@pytest.mark.parametrize(
    "strategy", [MovingAverageCrossover(), MeanReversion(), Momentum(), BuyAndHold()],
    ids=lambda s: s.name,
)
def test_accounts_balance_on_every_bar(strategy, order_type):
    config = BacktestConfig(order_type=order_type, sell_tax_rate=0.001, commission_min=1)
    result = Backtest(sample_data(), strategy, config).run()
    a = result.account
    costs = a["commission"] + a["tax"] + a["borrow_fees"]
    expected = config.initial_capital + a["realised"] + a["unrealised"] - costs
    pd.testing.assert_series_equal(a["equity"], expected, check_names=False)
    pd.testing.assert_series_equal(
        a["equity"], a["cash"] + a["long_value"] - a["short_value"], check_names=False
    )
    assert len(result.fills) > 0


def test_repeated_runs_are_identical():
    backtest = Backtest(sample_data(), MeanReversion())
    first, second = backtest.run(), backtest.run()
    for table in ("account", "trades", "fills", "orders", "signals"):
        pd.testing.assert_frame_equal(getattr(first, table), getattr(second, table))


@pytest.mark.parametrize(
    "bad", [{"allocation": 1.1}, {"initial_capital": 0}, {"borrow_rate": -0.1},
            {"slippage_rate": 1}, {"limit_ttl_bars": 0}, {"commission_rate": float("nan")},
            {"order_type": "stop"},
            {"limit_ttl_bars": 1.5}, {"risk_free_rate": -2}],
)
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        BacktestConfig(**bad)
