"""Running several strategies under the same data and settings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

from .config import BacktestConfig
from .engine import Backtest, BacktestResult
from .metrics import summarise
from .strategies import BuyAndHold, Strategy
from .trials import TrialLog


def compare(
    data: Mapping[str, pd.DataFrame],
    strategies: Iterable[Strategy],
    config: BacktestConfig | None = None,
    benchmark: bool = True,
    log: TrialLog | None = None,
) -> dict[str, BacktestResult]:
    """Run each strategy and, by default, a buy-and-hold benchmark.

    Strategy runs are added to ``log`` if one is given. The benchmark is not, since it
    has no settings to choose.
    """
    strategies = list(strategies)
    runs = [*strategies, *([BuyAndHold()] if benchmark else [])]
    results: dict[str, BacktestResult] = {}
    for number, strategy in enumerate(runs):
        label, copy = strategy.name, 2
        while label in results:
            label, copy = f"{strategy.name} ({copy})", copy + 1
        results[label] = Backtest(data, strategy, config).run()
        if log is not None and number < len(strategies):
            log.record(results[label], data)
    return results


def summary_table(results: Mapping[str, BacktestResult]) -> pd.DataFrame:
    return pd.DataFrame({name: summarise(result) for name, result in results.items()}).T
