"""Three baseline strategies and a buy-and-hold benchmark."""

from __future__ import annotations

import numpy as np

from ..events import Direction
from .base import Strategy, check_window

# Differences smaller than this are rounding noise from averaging, not a price signal.
TOLERANCE = 1e-12


class MovingAverageCrossover(Strategy):
    """Long while the short average is above the long average, short while below."""

    name = "Moving average crossover"

    def __init__(self, short_window: int = 20, long_window: int = 50, long_only: bool = False):
        super().__init__(long_only)
        self.short_window = check_window("short_window", short_window, 1)
        self.long_window = check_window("long_window", long_window, 2)
        if self.short_window >= self.long_window:
            raise ValueError("short_window must be smaller than long_window")
        self.lookback = self.long_window

    def decide(self, symbol: str, closes: np.ndarray) -> Direction:
        slow = closes.mean()
        gap = closes[-self.short_window :].mean() / slow - 1
        if abs(gap) < TOLERANCE:
            return Direction.FLAT
        return Direction.LONG if gap > 0 else Direction.SHORT


class MeanReversion(Strategy):
    """Trade against prices that are unusually far from their recent average.

    Distance is measured in standard deviations. A position opens beyond ``entry``
    and closes once the price is back within ``exit`` of the average, or past it.
    """

    name = "Mean reversion"

    def __init__(self, window: int = 20, entry: float = 2.0, exit: float = 0.5,
                 long_only: bool = False):
        super().__init__(long_only)
        self.window = check_window("window", window, 2)
        if not 0 <= exit < entry:
            raise ValueError("exit must be at least 0 and below entry")
        self.entry, self.exit = entry, exit
        self.lookback = self.window
        self.reset()

    def reset(self) -> None:
        self._wanted: dict[str, Direction] = {}

    def decide(self, symbol: str, closes: np.ndarray) -> Direction:
        average, spread = closes.mean(), closes.std(ddof=1)
        score = 0.0 if spread <= TOLERANCE * average else (closes[-1] - average) / spread
        wanted = self._wanted.get(symbol, Direction.FLAT)
        if score >= self.entry:
            wanted = Direction.SHORT
        elif score <= -self.entry:
            wanted = Direction.LONG
        elif (wanted is Direction.LONG and score >= -self.exit) or (
            wanted is Direction.SHORT and score <= self.exit
        ):
            wanted = Direction.FLAT
        self._wanted[symbol] = wanted
        return wanted


class Momentum(Strategy):
    """Follow the direction of the return over the last ``period`` bars."""

    name = "Momentum"

    def __init__(self, period: int = 60, long_only: bool = False):
        super().__init__(long_only)
        self.period = check_window("period", period, 1)
        self.lookback = self.period + 1

    def decide(self, symbol: str, closes: np.ndarray) -> Direction:
        return Direction(int(np.sign(closes[-1] - closes[0])))


class BuyAndHold(Strategy):
    """Benchmark: buy every symbol at the first opportunity and keep it."""

    name = "Buy and hold"

    def decide(self, symbol: str, closes: np.ndarray) -> Direction:
        return Direction.LONG
