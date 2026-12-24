"""Synthetic prices for examples and tests. They do not represent any real security."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_prices(
    seed: int = 7,
    bars: int = 1000,
    start: str = "2020-01-01",
    price: float = 100.0,
    drift: float = 0.06,
    volatility: float = 0.22,
) -> pd.DataFrame:
    """Daily bars from a random walk, with small overnight gaps."""
    rng = np.random.default_rng(seed)
    daily = volatility / np.sqrt(252)
    gap = rng.normal(0, daily * 0.3, bars)
    move = rng.normal(drift / 252, daily, bars)
    close = price * np.exp(np.cumsum(gap + move))
    open_ = close * np.exp(-move)
    wick = np.abs(rng.normal(0, daily * 0.5, (2, bars)))
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1 + wick[0]),
            "low": np.minimum(open_, close) * (1 - wick[1]),
            "close": close,
            "volume": rng.integers(100_000, 1_000_000, bars).astype(float),
        },
        index=pd.bdate_range(start, periods=bars, name="date"),
    )
    # Round outwards so that a high or low can never fall inside the bar.
    frame["high"] = np.ceil(frame["high"] * 100) / 100
    frame["low"] = np.floor(frame["low"] * 100) / 100
    return frame.round(2)


def sample_data() -> dict[str, pd.DataFrame]:
    """Two unrelated synthetic symbols."""
    return {
        "SAMPLE_A": sample_prices(seed=7),
        "SAMPLE_B": sample_prices(seed=21, price=60.0, drift=0.02, volatility=0.30),
    }
