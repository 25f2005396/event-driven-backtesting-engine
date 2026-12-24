"""The event loop that connects the components."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import pandas as pd

from .config import BacktestConfig
from .data import History, MarketDataHandler
from .events import EventQueue, FillEvent, MarketEvent, OrderEvent, SignalEvent
from .execution import ExecutionHandler, Quote
from .orders import Order, OrderManager
from .portfolio import Portfolio, Trade, sign
from .strategies.base import Strategy

TRADE_COLUMNS = ["symbol", "side", "quantity", "entry_date", "exit_date", "entry_price",
                 "exit_price", "gross_pnl", "costs", "net_pnl"]
FILL_COLUMNS = ["timestamp", "order_id", "symbol", "quantity", "price", "commission", "tax",
                "slippage"]
ORDER_COLUMNS = ["id", "timestamp", "symbol", "type", "quantity", "limit_price", "status",
                 "filled_quantity", "closed_at", "reason"]
SIGNAL_COLUMNS = ["timestamp", "symbol", "direction"]


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Everything recorded in a run. All values are simulated."""

    strategy: str
    parameters: dict
    config: BacktestConfig
    account: pd.DataFrame
    trades: pd.DataFrame
    fills: pd.DataFrame
    orders: pd.DataFrame
    signals: pd.DataFrame
    open_positions: dict[str, int]
    stopped_early: bool

    @property
    def equity(self) -> pd.Series:
        return self.account["equity"]


class Backtest:
    """Runs one strategy over one dataset.

    For each date the engine charges borrow fees, tries to fill orders placed on
    earlier bars, values the portfolio at the close, and only then shows the bar to
    the strategy. Orders created from that bar must wait for a later one.
    """

    def __init__(
        self,
        data: Mapping[str, pd.DataFrame],
        strategy: Strategy,
        config: BacktestConfig | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        self.strategy = strategy
        self.data = MarketDataHandler(data)

    def run(self) -> BacktestResult:
        symbols = self.data.symbols
        self._queue = EventQueue()
        self._history = History(symbols)
        self._execution = ExecutionHandler(self.config)
        self._orders = OrderManager(symbols, self.config.limit_ttl_bars)
        self._portfolio = Portfolio(symbols, self.config, self._execution.costs)
        self._account: list[dict] = []
        self._signals: list[SignalEvent] = []
        self._fills: list[FillEvent] = []
        self.strategy.reset()

        previous = None
        stopped = False
        for market in self.data:
            if previous is not None:
                self._portfolio.charge_borrow((market.timestamp - previous).days)
            self._fill_waiting_orders(market)
            self._queue.put(market)
            self._drain()
            previous = market.timestamp
            if self._portfolio.equity <= 0:
                stopped = True
                break
        return self._result(stopped)

    def _drain(self) -> None:
        while self._queue:
            event = self._queue.get()
            match event:
                case MarketEvent():
                    self._on_market(event)
                case SignalEvent():
                    self._on_signal(event)
                case OrderEvent():
                    self._orders.submit(event)
                case FillEvent():
                    self._portfolio.apply_fill(event)
                    self._fills.append(event)

    def _on_market(self, event: MarketEvent) -> None:
        portfolio = self._portfolio
        portfolio.mark({symbol: bar.close for symbol, bar in event.bars.items()})
        self._account.append(
            {
                "date": event.timestamp,
                "cash": portfolio.cash,
                "long_value": portfolio.long_value,
                "short_value": portfolio.short_value,
                "equity": portfolio.equity,
                "realised": portfolio.realised,
                "unrealised": portfolio.unrealised,
                "commission": portfolio.commission,
                "tax": portfolio.tax,
                "borrow_fees": portfolio.borrow_fees,
                "slippage": portfolio.slippage,
            }
        )
        if portfolio.equity <= 0:
            return
        self._history._append(event)
        seen: set[str] = set()
        for signal in self.strategy.on_bar(self._history):
            if signal.symbol not in self._history.symbols:
                raise ValueError(f"signal for unknown symbol {signal.symbol!r}")
            if signal.symbol in seen:
                raise ValueError(f"more than one signal for {signal.symbol!r} on one bar")
            seen.add(signal.symbol)
            if signal.symbol not in event.bars:
                continue  # no bar today, so there is no new information to act on
            self._queue.put(signal)

    def _on_signal(self, signal: SignalEvent) -> None:
        self._signals.append(signal)
        held = self._portfolio.positions[signal.symbol].quantity
        for order in self._orders.pending(signal.symbol):
            if sign(held + order.request.quantity) == signal.direction:
                return  # an order for this position is already waiting
            self._orders.cancel(order, signal.timestamp, "replaced by a newer signal")
        if order := self._portfolio.order_for(signal):
            self._queue.put(order)

    def _fill_waiting_orders(self, market: MarketEvent) -> None:
        # Other holdings are valued at the open, because the close is not known yet.
        self._portfolio.mark({symbol: bar.open for symbol, bar in market.bars.items()})
        reachable: list[tuple[Order, Quote]] = []
        for order in self._orders.pending():
            bar = market.bars.get(order.request.symbol)
            if bar is None:
                continue
            quote = self._execution.quote(order, bar)
            if quote is None:
                self._orders.missed(order, market.timestamp)
            else:
                reachable.append((order, quote))

        # Fills at the open come before fills later in the day. Within each group,
        # orders that reduce a position go first, since they free capacity.
        def priority(item: tuple[Order, Quote]) -> tuple[bool, bool, int]:
            order, quote = item
            held = self._portfolio.positions[order.request.symbol].quantity
            reduces = sign(order.request.quantity) == -sign(held)
            return (not quote.at_open, not reduces, order.id)

        for order, quote in sorted(reachable, key=priority):
            request = order.request
            quantity = self._portfolio.allowed_quantity(
                request.symbol, request.quantity, quote.price, quote.reference
            )
            if quantity == 0:
                self._orders.reject(order, market.timestamp, "exposure limit")
                continue
            self._orders.fill(order, quantity, market.timestamp)
            self._queue.put(self._execution.fill(order, quantity, quote, market.timestamp))
            self._drain()  # update the account before the next order is checked

    def _result(self, stopped: bool) -> BacktestResult:
        def trade_row(trade: Trade) -> dict:
            return {**asdict(trade), "net_pnl": trade.net_pnl}

        def order_row(order: Order) -> dict:
            request = order.request
            return {
                "id": order.id,
                "timestamp": request.timestamp,
                "symbol": request.symbol,
                "type": request.order_type.value,
                "quantity": request.quantity,
                "limit_price": request.limit_price,
                "status": order.status.value,
                "filled_quantity": order.filled_quantity,
                "closed_at": order.closed_at,
                "reason": order.reason,
            }

        signals = [(s.timestamp, s.symbol, int(s.direction)) for s in self._signals]
        return BacktestResult(
            strategy=self.strategy.name,
            parameters=self.strategy.parameters,
            config=self.config,
            account=pd.DataFrame(self._account).set_index("date").astype(float),
            trades=pd.DataFrame(map(trade_row, self._portfolio.trades), columns=TRADE_COLUMNS),
            fills=pd.DataFrame(map(asdict, self._fills), columns=FILL_COLUMNS),
            orders=pd.DataFrame(map(order_row, self._orders.orders), columns=ORDER_COLUMNS),
            signals=pd.DataFrame(signals, columns=SIGNAL_COLUMNS),
            open_positions={
                s: p.quantity for s, p in self._portfolio.positions.items() if p.quantity
            },
            stopped_early=stopped,
        )
