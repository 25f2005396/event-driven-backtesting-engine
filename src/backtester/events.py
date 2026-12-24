"""The four event types passed between components, and the queue that carries them."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, IntEnum

import pandas as pd


class Direction(IntEnum):
    """The position a strategy wants to hold."""

    SHORT = -1
    FLAT = 0
    LONG = 1


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


@dataclass(frozen=True, slots=True)
class Bar:
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True, slots=True)
class MarketEvent:
    """All bars completed on one date. Symbols with no bar that day are absent."""

    timestamp: pd.Timestamp
    bars: Mapping[str, Bar]


@dataclass(frozen=True, slots=True)
class SignalEvent:
    timestamp: pd.Timestamp
    symbol: str
    direction: Direction


@dataclass(frozen=True, slots=True)
class OrderEvent:
    """A request to trade. Positive quantities buy and negative quantities sell."""

    timestamp: pd.Timestamp
    symbol: str
    quantity: int
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None


@dataclass(frozen=True, slots=True)
class FillEvent:
    """A completed trade.

    ``price`` already includes slippage. ``slippage`` records its cost for
    reporting and must not be deducted again.
    """

    timestamp: pd.Timestamp
    order_id: int
    symbol: str
    quantity: int
    price: float
    commission: float = 0.0
    tax: float = 0.0
    slippage: float = 0.0

    @property
    def costs(self) -> float:
        return self.commission + self.tax


Event = MarketEvent | SignalEvent | OrderEvent | FillEvent


class EventQueue:
    """First-in, first-out queue, so events are always handled in a repeatable order."""

    def __init__(self) -> None:
        self._events: deque[Event] = deque()

    def put(self, event: Event) -> None:
        self._events.append(event)

    def get(self) -> Event:
        return self._events.popleft()

    def __len__(self) -> int:
        return len(self._events)
