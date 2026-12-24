import pandas as pd
import pytest

from backtester.events import Bar, OrderEvent, OrderType
from backtester.execution import ExecutionHandler
from backtester.orders import OrderManager, OrderStatus
from helpers import free_config

DAY = pd.Timestamp("2024-01-01")
BAR = Bar(open=100, high=110, low=90, close=105, volume=1000)


def order(quantity, limit=None):
    kind = OrderType.MARKET if limit is None else OrderType.LIMIT
    return OrderManager(["A"]).submit(OrderEvent(DAY, "A", quantity, kind, limit))


@pytest.mark.parametrize(("quantity", "price"), [(10, 101.0), (-10, 99.0)])
def test_market_orders_fill_at_the_open_with_adverse_slippage(quantity, price):
    quote = ExecutionHandler(free_config(slippage_rate=0.01)).quote(order(quantity), BAR)
    assert quote.price == pytest.approx(price)
    assert quote.at_open


@pytest.mark.parametrize(
    ("quantity", "limit", "price", "at_open"),
    [
        (10, 95, 95, False),  # reached during the day
        (10, 90, 90, False),  # touched exactly
        (10, 89, None, None),  # never reached
        (10, 105, 101, True),  # already marketable at the open
        (10, 100.5, 100.5, True),  # slippage may not go past the limit
        (-10, 108, 108, False),
        (-10, 111, None, None),
        (-10, 95, 99, True),
        (-10, 99.5, 99.5, True),
    ],
)
def test_limit_orders(quantity, limit, price, at_open):
    quote = ExecutionHandler(free_config(slippage_rate=0.01)).quote(order(quantity, limit), BAR)
    if price is None:
        assert quote is None
    else:
        assert quote.price == pytest.approx(price)
        assert quote.at_open is at_open


def test_commission_and_tax():
    handler = ExecutionHandler(
        free_config(commission_rate=0.001, commission_min=5, buy_tax_rate=0.002,
                    sell_tax_rate=0.003)
    )
    # 100 shares at 20 = 2,000 of value: commission 2 rises to the minimum of 5.
    assert handler.costs(100, 20) == pytest.approx(5 + 4)
    assert handler.costs(-100, 20) == pytest.approx(5 + 6)
    # 1,000 shares at 20 = 20,000: commission 20.
    assert handler.costs(1000, 20) == pytest.approx(20 + 40)


@pytest.mark.parametrize(
    "request_",
    [
        OrderEvent(DAY, "Z", 10),
        OrderEvent(DAY, "A", 0),
        OrderEvent(DAY, "A", 10, OrderType.LIMIT),
        OrderEvent(DAY, "A", 10, OrderType.LIMIT, -5),
        OrderEvent(DAY, "A", 10, OrderType.MARKET, 5),
    ],
)
def test_invalid_orders_are_rejected_with_a_reason(request_):
    manager = OrderManager(["A"])
    rejected = manager.submit(request_)
    assert rejected.status is OrderStatus.REJECTED
    assert rejected.reason
    assert manager.pending() == []


def test_limit_orders_expire():
    manager = OrderManager(["A"], limit_ttl_bars=2)
    waiting = manager.submit(OrderEvent(DAY, "A", 10, OrderType.LIMIT, 5))
    manager.missed(waiting, DAY)
    assert waiting.status is OrderStatus.PENDING
    manager.missed(waiting, DAY)
    assert waiting.status is OrderStatus.EXPIRED
