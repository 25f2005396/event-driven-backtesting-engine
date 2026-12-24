"""Compare the engine with a separate Pandas calculation that shares none of its code."""

import numpy as np
import pandas as pd
import pytest

from backtester import Backtest, MovingAverageCrossover
from backtester.sample import sample_prices
from helpers import free_config


def pandas_equity(frame, fast, slow, long_only, capital):
    """Equity of a full-size crossover strategy that trades at the next open."""
    close = frame["close"]
    gap = close.rolling(fast).mean() - close.rolling(slow).mean()
    wanted = pd.Series(np.sign(gap.where(gap.abs() > 1e-9, 0)), index=close.index).fillna(0)
    if long_only:
        wanted = wanted.clip(lower=0)
    held = wanted.shift(1).fillna(0)
    segment = held.ne(held.shift()).cumsum()
    entry = frame["open"].groupby(segment).transform("first")
    # Return on each fixed-size position since it was opened.
    growth = 1 + held * (close / entry - 1)
    finished = growth.groupby(segment).last().cumprod().shift(1).fillna(1)
    return capital * segment.map(finished) * growth


@pytest.mark.parametrize("long_only", [True, False])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_crossover_matches_pandas(seed, long_only):
    frame = sample_prices(seed=seed, bars=600)
    # With no overnight gap, the open equals the price used for sizing.
    frame["open"] = frame["close"].shift(1).fillna(frame["open"])
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    capital = 1e12  # large enough that whole-share rounding is negligible

    config = free_config(initial_capital=capital)
    result = Backtest({"A": frame}, MovingAverageCrossover(10, 30, long_only), config).run()
    expected = pandas_equity(frame, 10, 30, long_only, capital)

    assert len(result.fills) > 5
    np.testing.assert_allclose(result.equity.to_numpy(), expected.to_numpy(), rtol=1e-8)
