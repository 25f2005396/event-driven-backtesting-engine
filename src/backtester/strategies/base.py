"""The interface every strategy implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np

from ..data import History
from ..events import Direction, SignalEvent


class Strategy(ABC):
    """Base class for strategies.

    Most strategies only need ``decide``, which looks at one symbol's closing prices.
    Override ``on_bar`` instead to compare symbols or use other price fields.
    """

    name = "Strategy"
    lookback = 1

    def __init__(self, long_only: bool = False) -> None:
        self.long_only = long_only

    @property
    def parameters(self) -> dict:
        """The settings that identify this strategy: its public attributes."""
        return {
            name: value
            for name, value in vars(self).items()
            if not name.startswith("_") and name != "lookback"
        }

    def reset(self) -> None:
        """Clear any state kept between bars. Called at the start of each run."""

    @abstractmethod
    def decide(self, symbol: str, closes: np.ndarray) -> Direction | None:
        """Return the position wanted, or None to leave things as they are.

        ``closes`` holds the last ``lookback`` closes and ends with the current bar.
        """

    def on_bar(self, history: History) -> Iterable[SignalEvent]:
        for symbol in history.updated:
            if history.count(symbol) < self.lookback:
                continue
            direction = self.decide(symbol, history.values(symbol, last=self.lookback))
            if direction is None:
                continue
            if self.long_only and direction is Direction.SHORT:
                direction = Direction.FLAT
            yield SignalEvent(history.now, symbol, direction)


def check_window(name: str, value: int, minimum: int) -> int:
    if value != int(value) or value < minimum:
        raise ValueError(f"{name} must be a whole number of at least {minimum}")
    return int(value)
