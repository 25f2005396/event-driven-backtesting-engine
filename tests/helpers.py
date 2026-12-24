import pandas as pd

from backtester import BacktestConfig, Direction, SignalEvent, Strategy

FREE = {"commission_rate": 0.0, "slippage_rate": 0.0, "borrow_rate": 0.0}


def free_config(**changes) -> BacktestConfig:
    """No costs and full allocation unless a test changes them."""
    return BacktestConfig(**{"initial_capital": 1000.0, "allocation": 1.0, **FREE, **changes})


def bars(*rows, start="2024-01-01", dates=None) -> pd.DataFrame:
    """Build bars from (open, high, low, close) rows, or single prices for flat bars."""
    rows = [row if isinstance(row, tuple) else (row,) * 4 for row in rows]
    index = pd.DatetimeIndex(dates) if dates else pd.date_range(start, periods=len(rows))
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index, dtype=float)
    return frame.assign(volume=1000.0)


class Scripted(Strategy):
    """Emits chosen directions: {bar number: direction} or {bar number: {symbol: direction}}."""

    name = "Scripted"

    def __init__(self, script):
        super().__init__()
        self.script = script
        self.reset()

    def reset(self):
        self.bar = -1

    def decide(self, symbol, closes):
        raise NotImplementedError

    def on_bar(self, history):
        self.bar += 1
        step = self.script.get(self.bar, {})
        if isinstance(step, Direction):
            step = dict.fromkeys(history.symbols, step)
        for symbol, direction in step.items():
            yield SignalEvent(history.now, symbol, direction)
