"""Order validation and status tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import pandas as pd

from .events import OrderEvent, OrderType


class OrderStatus(Enum):
    PENDING = "pending"
    FILLED = "filled"
    REDUCED = "reduced"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


@dataclass(slots=True)
class Order:
    id: int
    request: OrderEvent
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: int = 0
    bars_waited: int = 0
    closed_at: pd.Timestamp | None = None
    reason: str = ""


class OrderManager:
    """Keeps every order, and the reason any order did not fill as requested."""

    def __init__(self, symbols: list[str], limit_ttl_bars: int = 5) -> None:
        self._symbols = set(symbols)
        self._ttl = limit_ttl_bars
        self._pending: dict[int, Order] = {}
        self.orders: list[Order] = []

    def _problem(self, request: OrderEvent) -> str:
        if request.symbol not in self._symbols:
            return "unknown symbol"
        if request.quantity == 0 or request.quantity != int(request.quantity):
            return "quantity must be a non-zero whole number"
        if request.order_type is OrderType.LIMIT:
            price = request.limit_price
            if price is None or not math.isfinite(price) or price <= 0:
                return "limit orders need a positive limit price"
        elif request.limit_price is not None:
            return "market orders cannot have a limit price"
        return ""

    def submit(self, request: OrderEvent) -> Order:
        order = Order(len(self.orders) + 1, request)
        self.orders.append(order)
        if problem := self._problem(request):
            self._close(order, OrderStatus.REJECTED, request.timestamp, problem)
        else:
            self._pending[order.id] = order
        return order

    def pending(self, symbol: str | None = None) -> list[Order]:
        return [o for o in self._pending.values() if symbol in (None, o.request.symbol)]

    def _close(self, order: Order, status: OrderStatus, when: pd.Timestamp, reason: str) -> None:
        order.status, order.closed_at, order.reason = status, when, reason
        self._pending.pop(order.id, None)

    def fill(self, order: Order, quantity: int, when: pd.Timestamp) -> None:
        order.filled_quantity = quantity
        if quantity == order.request.quantity:
            self._close(order, OrderStatus.FILLED, when, "")
        else:
            self._close(order, OrderStatus.REDUCED, when, "exposure limit")

    def reject(self, order: Order, when: pd.Timestamp, reason: str) -> None:
        self._close(order, OrderStatus.REJECTED, when, reason)

    def cancel(self, order: Order, when: pd.Timestamp, reason: str) -> None:
        self._close(order, OrderStatus.CANCELLED, when, reason)

    def missed(self, order: Order, when: pd.Timestamp) -> None:
        """Record a bar on which a limit order was not reached."""
        order.bars_waited += 1
        if order.bars_waited >= self._ttl:
            self._close(order, OrderStatus.EXPIRED, when, "limit price not reached")
