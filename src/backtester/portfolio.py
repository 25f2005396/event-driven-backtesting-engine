"""Long and short accounting, position sizing and the exposure limit.

Quantities are signed, so one set of rules covers both sides. After any event:

    equity = cash + sum(quantity * price)
           = initial capital + realised P&L + unrealised P&L - costs

where costs are commission, tax and borrow fees. Slippage is part of the fill price.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import pandas as pd

from .config import BacktestConfig
from .events import Direction, FillEvent, OrderEvent, OrderType, SignalEvent

CostFunction = Callable[[int, float], float]


def sign(value: float) -> int:
    return (value > 0) - (value < 0)


@dataclass(slots=True)
class Position:
    quantity: int = 0
    average_price: float = 0.0
    realised: float = 0.0
    opened_at: pd.Timestamp | None = None
    # Entry costs and borrow fees not yet assigned to a closed trade.
    open_costs: float = 0.0

    def unrealised(self, price: float) -> float:
        return self.quantity * (price - self.average_price)


@dataclass(frozen=True, slots=True)
class Trade:
    """A closed quantity. A partial closure produces its own record."""

    symbol: str
    side: str
    quantity: int
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    gross_pnl: float
    costs: float

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.costs


class Portfolio:
    def __init__(self, symbols: list[str], config: BacktestConfig, costs: CostFunction) -> None:
        self._config = config
        self._costs = costs
        self._prices: dict[str, float] = {}
        self.cash = config.initial_capital
        self.positions = {symbol: Position() for symbol in symbols}
        self.trades: list[Trade] = []
        self.commission = 0.0
        self.tax = 0.0
        self.borrow_fees = 0.0
        self.slippage = 0.0

    # Valuation

    def mark(self, prices: Mapping[str, float]) -> None:
        """Update valuation prices. Symbols with no new price keep their last one."""
        self._prices.update(prices)

    def _value(self, symbol: str) -> float:
        quantity = self.positions[symbol].quantity
        return quantity * self._prices[symbol] if quantity else 0.0

    @property
    def long_value(self) -> float:
        return sum(max(self._value(s), 0.0) for s in self.positions)

    @property
    def short_value(self) -> float:
        return sum(max(-self._value(s), 0.0) for s in self.positions)

    @property
    def exposure(self) -> float:
        return self.long_value + self.short_value

    @property
    def equity(self) -> float:
        return self.cash + self.long_value - self.short_value

    @property
    def realised(self) -> float:
        return sum(p.realised for p in self.positions.values())

    @property
    def unrealised(self) -> float:
        return sum(p.unrealised(self._prices[s]) for s, p in self.positions.items() if p.quantity)

    @property
    def total_costs(self) -> float:
        return self.commission + self.tax + self.borrow_fees

    # Exposure limit and sizing

    def allowed_quantity(
        self, symbol: str, quantity: int, price: float, market: float | None = None
    ) -> int:
        """Reduce a trade so total absolute exposure stays within equity.

        ``price`` is what the trade would pay or receive. ``market`` is the price
        before slippage, used to value the position; it defaults to ``price``.

        The part that closes an existing position is always allowed. Only the part
        that opens or increases one is limited, and the trade's own costs count.
        """
        held = self.positions[symbol].quantity
        side = sign(quantity)
        closing = min(abs(quantity), abs(held)) if side == -sign(held) else 0
        opening = abs(quantity) - closing
        if opening == 0:
            return quantity

        market = price if market is None else market
        kept = 0 if closing else abs(held)
        others = [self._value(s) for s in self.positions if s != symbol]
        other_exposure = sum(abs(v) for v in others)
        equity = self.cash + held * market + sum(others)

        def fits(extra: int) -> bool:
            traded = closing + extra
            exposure = (kept + extra) * market + other_exposure
            slippage = traded * side * (price - market)
            after_costs = equity - slippage - self._costs(side * traded, price)
            return exposure <= after_costs + 1e-9

        if fits(opening):
            return quantity
        low, high = 0, opening  # low is allowed (or nothing is), high is not
        while high - low > 1:
            middle = (low + high) // 2
            if fits(middle):
                low = middle
            else:
                high = middle
        return side * (closing + low)

    def order_for(self, signal: SignalEvent) -> OrderEvent | None:
        """Turn a signal into an order, or None if the position already matches it.

        A position is sized when it is opened and then left alone, so daily price
        moves do not trigger rebalancing trades.
        """
        held = self.positions[signal.symbol].quantity
        if sign(held) == signal.direction:
            return None
        price = self._prices[signal.symbol]
        target = 0
        if signal.direction is not Direction.FLAT:
            budget = max(self.equity, 0.0) * self._config.allocation / len(self.positions)
            target = int(signal.direction) * int(budget / price)
        quantity = self.allowed_quantity(signal.symbol, target - held, price)
        if quantity == 0:
            return None
        if self._config.order_type is OrderType.MARKET:
            return OrderEvent(signal.timestamp, signal.symbol, quantity)
        offset = self._config.limit_offset
        limit = price * (1 - offset if quantity > 0 else 1 + offset)
        return OrderEvent(signal.timestamp, signal.symbol, quantity, OrderType.LIMIT, limit)

    # Accounting

    def charge_borrow(self, days: int) -> None:
        """Charge borrow fees for shorts held over ``days`` calendar days."""
        for symbol, position in self.positions.items():
            if position.quantity < 0:
                fee = -self._value(symbol) * self._config.borrow_rate * days / 365
                self.cash -= fee
                self.borrow_fees += fee
                position.open_costs += fee

    def apply_fill(self, fill: FillEvent) -> None:
        position = self.positions[fill.symbol]
        side = sign(fill.quantity)
        size = abs(fill.quantity)

        self.cash -= fill.quantity * fill.price + fill.costs
        self.commission += fill.commission
        self.tax += fill.tax
        self.slippage += fill.slippage
        self._prices.setdefault(fill.symbol, fill.price)

        closing = min(size, abs(position.quantity)) if side == -sign(position.quantity) else 0
        if closing:
            self._close(position, closing, fill)

        opening = size - closing
        if opening:
            held = abs(position.quantity)
            if held == 0:
                position.opened_at = fill.timestamp
            position.average_price = (
                position.average_price * held + fill.price * opening
            ) / (held + opening)
            position.quantity += side * opening
            position.open_costs += fill.costs * opening / size

    def _close(self, position: Position, quantity: int, fill: FillEvent) -> None:
        """Realise P&L on ``quantity`` shares and record the trade."""
        side = sign(position.quantity)
        gross = side * quantity * (fill.price - position.average_price)
        entry_costs = position.open_costs * quantity / abs(position.quantity)
        exit_costs = fill.costs * quantity / abs(fill.quantity)
        self.trades.append(
            Trade(
                symbol=fill.symbol,
                side="long" if side > 0 else "short",
                quantity=quantity,
                entry_date=position.opened_at,
                exit_date=fill.timestamp,
                entry_price=position.average_price,
                exit_price=fill.price,
                gross_pnl=gross,
                costs=entry_costs + exit_costs,
            )
        )
        position.realised += gross
        position.open_costs -= entry_costs
        position.quantity -= side * quantity
        if position.quantity == 0:
            position.average_price = 0.0
            position.open_costs = 0.0
            position.opened_at = None
