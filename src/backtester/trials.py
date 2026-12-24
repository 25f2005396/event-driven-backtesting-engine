"""A record of the settings that have been tried.

Trying many settings on the same data makes it more likely that the best one only
suits the past. The count gives readers a way to judge that risk.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from .engine import BacktestResult


class TrialLog:
    """Counts distinct combinations of strategy, settings and data.

    With a ``path``, trials are also saved as one JSON object per line, so that the
    count continues across sessions.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path else None
        self._trials: dict[str, None] = {}
        if self._path and self._path.exists():
            lines = self._path.read_text(encoding="utf-8").splitlines()
            self._trials = {line: None for line in lines if line.strip()}

    def __len__(self) -> int:
        return len(self._trials)

    def record(self, result: BacktestResult, data: Mapping[str, pd.DataFrame]) -> bool:
        """Add a run. Returns False if the same trial was already recorded."""
        trial = {
            "strategy": result.strategy,
            "parameters": result.parameters,
            "config": result.config.to_dict(),
            "data": {
                symbol: [str(data[symbol].index[0].date()), str(data[symbol].index[-1].date())]
                for symbol in sorted(data)
            },
        }
        line = json.dumps(trial, sort_keys=True, default=str)
        if line in self._trials:
            return False
        self._trials[line] = None
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
        return True
