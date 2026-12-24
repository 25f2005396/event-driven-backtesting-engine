"""Simulated fills and transaction costs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import BacktestConfig
from .events import Bar, FillEvent, OrderType
from .orders import Order


@dataclass(frozen=True, slots=True)
class Quote:
    """The price at which an order could trade during a bar."""

    price: float
    reference: float
    at_open: bool


class ExecutionHandler:
    def __init__(self, config: BacktestConfig) -> None:
        self._config = config

    def quote(self, order: Order, bar: Bar) -> Quote | None:
        """Price an order against one bar, or return None if its limit is not reached."""
        request = order.request
        buying = request.quantity > 0
        slip = self._config.slippage_rate
        slipped = bar.open * (1 + slip if buying else 1 - slip)
        if request.order_type is OrderType.MARKET:
            return Quote(slipped, bar.open, True)

        limit = request.limit_price
        if (bar.open <= limit) if buying else (bar.open >= limit):
            # Already marketable at the open. Slippage applies, but never past the limit.
            price = min(slipped, limit) if buying else max(slipped, limit)
            return Quote(price, bar.open, True)
        if (bar.low <= limit) if buying else (bar.high >= limit):
            return Quote(limit, limit, False)
        return None

    def commission(self, quantity: int, price: float) -> float:
        if quantity == 0:
            return 0.0
        notional = abs(quantity) * price
        return max(notional * self._config.commission_rate, self._config.commission_min)

    def tax(self, quantity: int, price: float) -> float:
        rate = self._config.buy_tax_rate if quantity > 0 else self._config.sell_tax_rate
        return abs(quantity) * price * rate

    def costs(self, quantity: int, price: float) -> float:
        return self.commission(quantity, price) + self.tax(quantity, price)

    def fill(self, order: Order, quantity: int, quote: Quote, when: pd.Timestamp) -> FillEvent:
        return FillEvent(
            timestamp=when,
            order_id=order.id,
            symbol=order.request.symbol,
            quantity=quantity,
            price=quote.price,
            commission=self.commission(quantity, quote.price),
            tax=self.tax(quantity, quote.price),
            slippage=abs(quantity) * abs(quote.price - quote.reference),
        )
