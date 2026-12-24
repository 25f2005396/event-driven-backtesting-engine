import numpy as np
import pandas as pd
import pytest

from backtester.events import Direction, FillEvent, SignalEvent
from backtester.execution import ExecutionHandler
from backtester.portfolio import Portfolio
from helpers import free_config

DAY = pd.Timestamp("2024-01-01")


def portfolio(symbols=("A",), **changes):
    config = free_config(**changes)
    return Portfolio(list(symbols), config, ExecutionHandler(config).costs)


def trade(book, quantity, price, commission=0.0, symbol="A"):
    book.apply_fill(FillEvent(DAY, 1, symbol, quantity, price, commission))
    book.mark({symbol: price})


def test_long_round_trip():
    book = portfolio()
    trade(book, 10, 50, commission=1)  # cash 1000 - 500 - 1
    assert book.cash == 499
    book.mark({"A": 55})
    assert book.equity == 1049  # 499 + 550
    trade(book, -10, 60, commission=2)  # cash 499 + 600 - 2
    assert book.cash == book.equity == 1097
    assert book.realised == 100
    assert book.trades[0].net_pnl == 97


def test_short_round_trip():
    book = portfolio()
    trade(book, -10, 50, commission=1)  # cash 1000 + 500 - 1
    assert book.cash == 1499
    assert book.equity == 999
    book.mark({"A": 40})
    assert book.equity == 1099  # 1499 - 400
    trade(book, 10, 45, commission=1)  # cash 1499 - 450 - 1
    assert book.equity == 1048
    assert book.trades[0].side == "short"
    assert book.trades[0].gross_pnl == 50


def test_adding_and_partly_closing():
    book = portfolio()
    trade(book, 4, 50, commission=4)
    trade(book, 6, 60, commission=6)  # average (200 + 360) / 10 = 56
    assert book.positions["A"].average_price == 56
    trade(book, -5, 70, commission=1)  # half the entry costs: 5, plus exit 1
    assert book.trades[0].gross_pnl == 70
    assert book.trades[0].costs == 6
    assert book.positions["A"].average_price == 56  # unchanged by a closure
    assert book.positions["A"].open_costs == 5


def test_reversal_from_long_to_short():
    book = portfolio()
    trade(book, 10, 50)
    trade(book, -15, 60, commission=3)  # closes 10 (+100), opens -5 at 60
    position = book.positions["A"]
    assert (position.quantity, position.average_price) == (-5, 60)
    assert book.trades[0].gross_pnl == 100
    assert book.trades[0].costs == 2  # two thirds of the commission
    assert position.open_costs == 1
    assert book.equity == 1097


def test_borrow_fee_is_charged_on_shorts_only():
    book = portfolio(("A", "B"), borrow_rate=0.0365)
    trade(book, -10, 50)
    trade(book, 5, 50, symbol="B")
    book.charge_borrow(3)  # 500 * 0.0365 * 3 / 365 = 0.15
    assert book.borrow_fees == pytest.approx(0.15)
    assert book.equity == pytest.approx(999.85)


def test_exposure_limit_on_opening_trades():
    book = portfolio(("A", "B"))
    book.mark({"A": 100, "B": 100})
    assert book.allowed_quantity("A", 12, 100) == 10
    assert book.allowed_quantity("A", -12, 100) == -10
    trade(book, -6, 100)
    # Cash is now 1,600, but short-sale proceeds must not fund more purchases.
    assert book.allowed_quantity("B", 10, 100) == 4
    assert book.allowed_quantity("A", -10, 100) == -4


def test_exposure_limit_includes_the_costs_of_the_trade():
    book = portfolio(commission_rate=0.01)
    # 10 shares would need 1,000 + 10; 9 shares need 900 + 9.
    assert book.allowed_quantity("A", 10, 100) == 9


def test_closing_is_allowed_above_the_limit_but_increasing_is_not():
    book = portfolio()
    trade(book, -10, 100)
    book.mark({"A": 150})  # equity 500, exposure 1,500
    assert book.exposure > book.equity
    assert book.allowed_quantity("A", -1, 150) == 0
    assert book.allowed_quantity("A", 10, 150) == 10
    # A reversal closes all 10; equity of 500 then supports 3 new shares.
    assert book.allowed_quantity("A", 20, 150) == 13


def test_sizing_divides_the_allocation_between_symbols():
    book = portfolio(("A", "B"), allocation=0.8)
    book.mark({"A": 30, "B": 10})
    assert book.order_for(SignalEvent(DAY, "A", Direction.LONG)).quantity == 13  # 400 / 30
    assert book.order_for(SignalEvent(DAY, "B", Direction.SHORT)).quantity == -40
    assert book.order_for(SignalEvent(DAY, "B", Direction.FLAT)) is None


@pytest.mark.parametrize("seed", range(20))
def test_accounts_balance_after_every_random_event(seed):
    rng = np.random.default_rng(seed)
    book = portfolio(("A", "B"), initial_capital=50_000.0, borrow_rate=0.1,
                     commission_rate=0.001, commission_min=1, sell_tax_rate=0.002)
    prices = {"A": 100.0, "B": 40.0}
    book.mark(prices)
    for step in range(300):
        symbol = str(rng.choice(["A", "B"]))
        prices[symbol] *= float(np.exp(rng.normal(0, 0.03)))
        book.mark(prices)
        book.charge_borrow(int(rng.integers(0, 4)))
        price = prices[symbol]
        held = book.positions[symbol].quantity
        wanted = int(rng.integers(-300, 301))
        quantity = book.allowed_quantity(symbol, wanted, price)
        if quantity:
            commission = book._costs(quantity, price)
            book.apply_fill(FillEvent(DAY, step, symbol, quantity, price, commission))
            after = held + quantity
            if after and (after * held <= 0 or abs(after) > abs(held)):
                assert book.exposure <= book.equity + 1e-6
        expected = 50_000 + book.realised + book.unrealised - book.total_costs
        assert book.equity == pytest.approx(expected, abs=1e-6)
        closed = sum(t.net_pnl for t in book.trades)
        still_open = sum(p.open_costs for p in book.positions.values())
        assert book.equity == pytest.approx(
            50_000 + closed + book.unrealised - still_open, abs=1e-6
        )
