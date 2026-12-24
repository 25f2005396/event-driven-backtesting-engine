"""Loading, checking and releasing historical daily bars."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from .events import Bar, MarketEvent

PRICE_COLUMNS = ["open", "high", "low", "close"]
COLUMNS = [*PRICE_COLUMNS, "volume"]
DATE_NAMES = ("date", "timestamp", "datetime")


class DataError(ValueError):
    """Raised when price data fails a validation check."""


def _dates(index: pd.Index) -> str:
    shown = ", ".join(str(d.date()) for d in index[:3])
    return shown + (f" and {len(index) - 3} more" if len(index) > 3 else "")


def validate(frame: pd.DataFrame, name: str = "data") -> pd.DataFrame:
    """Return a clean copy indexed by date, or raise :class:`DataError`.

    Problems are reported, never repaired. Sorting or filling values silently could
    hide a fault in the source file.
    """
    out = frame.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if out.columns.duplicated().any():
        raise DataError(f"{name}: duplicate column names")
    if not isinstance(out.index, pd.DatetimeIndex):
        date_column = next((c for c in DATE_NAMES if c in out.columns), None)
        if date_column is None:
            raise DataError(f"{name}: missing a date column")
        values = out[date_column]
        if values.isna().any():
            raise DataError(f"{name}: blank dates")
        try:
            # Only ISO dates are accepted. Guessing would let 01/02/2024 be read as
            # either January or February without any warning.
            if not pd.api.types.is_datetime64_any_dtype(values):
                values = pd.to_datetime(values.astype(str), format="ISO8601")
            dates = pd.DatetimeIndex(values)
        except (ValueError, TypeError) as error:
            raise DataError(f"{name}: unreadable date, use YYYY-MM-DD ({error})") from error
        out.index = dates

    missing = [c for c in COLUMNS if c not in out.columns]
    if missing:
        raise DataError(f"{name}: missing columns: {', '.join(missing)}")
    if out.empty:
        raise DataError(f"{name}: no rows")
    if out.index.hasnans:
        raise DataError(f"{name}: blank dates")

    out = out[COLUMNS]
    # The engine works on daily bars, so any time of day is dropped here. Two bars on
    # one day are then caught by the duplicate check.
    out.index = out.index.tz_localize(None).normalize().rename("date")
    duplicated = out.index[out.index.duplicated()]
    if len(duplicated):
        raise DataError(f"{name}: duplicate dates: {_dates(duplicated)}")
    if not out.index.is_monotonic_increasing:
        raise DataError(f"{name}: dates are out of order")

    try:
        out = out.astype(float)
    except (ValueError, TypeError) as error:
        raise DataError(f"{name}: non-numeric value ({error})") from error

    checks = {
        "blank or infinite values": ~np.isfinite(out).all(axis=1),
        "prices that are not positive": (out[PRICE_COLUMNS] <= 0).any(axis=1),
        "negative volume": out["volume"] < 0,
        "a high below another price": out["high"] < out[PRICE_COLUMNS].max(axis=1),
        "a low above another price": out["low"] > out[PRICE_COLUMNS].min(axis=1),
    }
    for problem, rows in checks.items():
        if rows.any():
            raise DataError(f"{name}: {problem} on {_dates(out.index[rows])}")
    return out


def load_csv(source, name: str | None = None) -> pd.DataFrame:
    """Read and validate one symbol from a CSV path or file-like object."""
    if name is None:
        name = Path(source).stem if isinstance(source, (str, Path)) else "data"
    try:
        frame = pd.read_csv(source)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise DataError(f"{name}: not a readable CSV file ({error})") from error
    return validate(frame, name)


def load_directory(path: str | Path) -> dict[str, pd.DataFrame]:
    """Load every CSV in a folder, using each file name as the symbol."""
    files = sorted(Path(path).glob("*.csv"))
    if not files:
        raise DataError(f"no CSV files found in {path}")
    return {file.stem: load_csv(file) for file in files}


class History:
    """Completed bars a strategy is allowed to see.

    Only released bars are ever stored here, and every read returns a separate
    read-only copy. A strategy therefore has no route to a later bar and cannot
    change the record used by other components.
    """

    def __init__(self, symbols: list[str]) -> None:
        self._symbols = tuple(symbols)
        self._rows: dict[str, list[tuple[float, ...]]] = {s: [] for s in symbols}
        self._dates: dict[str, list[pd.Timestamp]] = {s: [] for s in symbols}
        self._now: pd.Timestamp | None = None

    def _append(self, event: MarketEvent) -> None:
        self._now = event.timestamp
        for symbol, bar in event.bars.items():
            self._rows[symbol].append((bar.open, bar.high, bar.low, bar.close, bar.volume))
            self._dates[symbol].append(event.timestamp)

    @property
    def now(self) -> pd.Timestamp | None:
        return self._now

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    @property
    def updated(self) -> tuple[str, ...]:
        """Symbols that have a bar on the current date."""
        return tuple(s for s in self._symbols if self._dates[s] and self._dates[s][-1] == self._now)

    def count(self, symbol: str) -> int:
        return len(self._rows[symbol])

    def values(self, symbol: str, field: str = "close", last: int | None = None) -> np.ndarray:
        """The most recent ``last`` values of a field, oldest first (all if omitted)."""
        if last is not None and last < 1:
            raise ValueError("last must be at least 1")
        column = COLUMNS.index(field)
        rows = self._rows[symbol] if last is None else self._rows[symbol][-last:]
        result = np.array([row[column] for row in rows], dtype=float)
        result.flags.writeable = False
        return result


class MarketDataHandler:
    """Releases validated bars one date at a time, with all symbols kept together."""

    def __init__(self, data: Mapping[str, pd.DataFrame]) -> None:
        if not data:
            raise DataError("at least one symbol is required")
        self._data = {symbol: validate(data[symbol], symbol) for symbol in sorted(data)}
        self.symbols = list(self._data)

    def __iter__(self) -> Iterator[MarketEvent]:
        by_date: dict[pd.Timestamp, dict[str, Bar]] = {}
        for symbol, frame in self._data.items():
            for row in frame.itertuples():
                by_date.setdefault(row.Index, {})[symbol] = Bar(*row[1:])
        for date in sorted(by_date):
            yield MarketEvent(date, by_date[date])
