"""Run settings. The defaults are illustrative and do not describe any real broker."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .events import OrderType


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Settings shared by every component in a run.

    Rates are fractions, so 0.001 means 0.1%. ``allocation`` is the share of equity
    divided equally between the symbols; the remainder leaves room for costs and gaps.
    """

    initial_capital: float = 100_000.0
    allocation: float = 0.95
    commission_rate: float = 0.0005
    commission_min: float = 0.0
    buy_tax_rate: float = 0.0
    sell_tax_rate: float = 0.0
    slippage_rate: float = 0.0005
    borrow_rate: float = 0.03
    order_type: OrderType = OrderType.MARKET
    limit_offset: float = 0.005
    limit_ttl_bars: int = 5
    risk_free_rate: float = 0.0
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        object.__setattr__(self, "order_type", OrderType(self.order_type))
        for name, value in asdict(self).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not 0 < self.allocation <= 1:
            raise ValueError("allocation must be above 0 and at most 1 (no leverage)")
        for name in ("commission_rate", "buy_tax_rate", "sell_tax_rate", "slippage_rate",
                     "limit_offset"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 0 and below 1")
        if self.commission_min < 0 or self.borrow_rate < 0:
            raise ValueError("commission_min and borrow_rate cannot be negative")
        for name in ("limit_ttl_bars", "periods_per_year"):
            value = getattr(self, name)
            if value != int(value) or value < 1:
                raise ValueError(f"{name} must be a whole number of at least 1")
        if self.risk_free_rate <= -1:
            raise ValueError("risk_free_rate must be above -1")

    def to_dict(self) -> dict:
        return {**asdict(self), "order_type": self.order_type.value}
