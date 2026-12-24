"""Checks that decisions do not depend on future prices.

A run is repeated after the bars beyond a cutoff date have been removed, and again
after they have been changed. Signals, fills and account values up to the cutoff
must be identical each time. A pass is evidence for the dates and data tested, not
a proof, and it does not cover other biases such as choosing parameters in hindsight.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .engine import Backtest, BacktestResult
from .strategies import Strategy

Data = Mapping[str, pd.DataFrame]
Runner = Callable[[Data], BacktestResult]


class LookAheadError(AssertionError):
    """Raised when changing future data alters an earlier result."""


def remove_future(data: Data, cutoff: pd.Timestamp) -> dict[str, pd.DataFrame]:
    kept = {symbol: frame.loc[:cutoff] for symbol, frame in data.items()}
    return {symbol: frame for symbol, frame in kept.items() if len(frame)}


def change_future(data: Data, cutoff: pd.Timestamp, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Multiply each later bar by a random factor, which keeps every bar valid."""
    rng = np.random.default_rng(seed)
    changed = {}
    for symbol, frame in data.items():
        frame = frame.copy()
        later = frame.index > cutoff
        factors = rng.uniform(0.5, 2.0, later.sum())
        prices = ["open", "high", "low", "close"]
        frame.loc[later, prices] = frame.loc[later, prices].mul(factors, axis=0)
        changed[symbol] = frame
    return changed


def _until(result: BacktestResult, cutoff: pd.Timestamp) -> dict[str, pd.DataFrame]:
    return {
        "signals": result.signals[result.signals["timestamp"] <= cutoff],
        "fills": result.fills[result.fills["timestamp"] <= cutoff],
        "account values": result.account.loc[:cutoff],
    }


def _same(first: pd.DataFrame, second: pd.DataFrame) -> bool:
    # Empty tables are equal even if Pandas gave their columns different types.
    return (first.empty and second.empty) or first.equals(second)


def check_run(run: Runner, data: Data, cutoffs: Iterable[pd.Timestamp]) -> None:
    """Raise :class:`LookAheadError` if ``run`` uses data from after any cutoff.

    Every symbol must have a bar on or before each cutoff, so that removing later
    bars does not also change the number of symbols.
    """
    original = run(data)
    for cutoff in cutoffs:
        shortened = remove_future(data, cutoff)
        if len(shortened) != len(data):
            raise ValueError(f"every symbol needs a bar on or before {cutoff.date()}")
        expected = _until(original, cutoff)
        variants = {"removed": shortened, "changed": change_future(data, cutoff)}
        for action, variant in variants.items():
            actual = _until(run(variant), cutoff)
            for item, frame in expected.items():
                if not _same(frame, actual[item]):
                    raise LookAheadError(
                        f"{item} up to {cutoff.date()} differ when later bars are {action}"
                    )


def check_strategy(
    factory: Callable[[], Strategy],
    data: Data,
    cutoffs: Iterable[pd.Timestamp],
    config: BacktestConfig | None = None,
) -> None:
    """Check a strategy. ``factory`` must build a new instance for each run."""
    check_run(lambda variant: Backtest(variant, factory(), config).run(), data, cutoffs)
