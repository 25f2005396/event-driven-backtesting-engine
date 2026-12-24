import io

import numpy as np
import pandas as pd
import pytest

from backtester.data import DataError, History, MarketDataHandler, load_csv, validate
from helpers import bars

GOOD = "Date,Open,High,Low,Close,Volume\n2024-01-01,10,12,9,11,100\n2024-01-02,11,13,10,12,200\n"


def test_loads_a_csv_and_normalises_column_names():
    frame = load_csv(io.StringIO(GOOD))
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert frame.loc["2024-01-02", "close"] == 12


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("Close", "Last", "missing columns: close"),
        ("Date", "Day", "missing a date column"),
        ("2024-01-02", "2024-01-01", "duplicate dates"),
        ("2024-01-02", "2023-12-31", "out of order"),
        ("2024-01-02", "not a date", "unreadable date"),
        ("2024-01-02", "", "blank dates"),
        ("2024-01-02", "02/01/2024", "use YYYY-MM-DD"),
        ("11,13,10,12,200", "11,11.5,10,12,200", "high below"),
        ("11,13,10,12,200", "11,13,11.5,12,200", "low above"),
        ("11,13,10,12,200", "11,13,10,,200", "blank or infinite"),
        ("11,13,10,12,200", "11,13,0,12,200", "not positive"),
        ("11,13,10,12,200", "11,13,10,12,-1", "negative volume"),
        ("11,13,10,12,200", "11,13,10,abc,200", "non-numeric"),
    ],
)
def test_rejects_bad_files(old, new, message):
    with pytest.raises(DataError, match=message):
        load_csv(io.StringIO(GOOD.replace(old, new)))


def test_day_first_dates_are_not_silently_read_as_months():
    text = GOOD.replace("2024-01-01", "01/02/2024").replace("2024-01-02", "02/02/2024")
    with pytest.raises(DataError, match="use YYYY-MM-DD"):
        load_csv(io.StringIO(text))


def test_accepts_compact_iso_dates():
    text = GOOD.replace("2024-01-01", "20240101").replace("2024-01-02", "20240102")
    assert load_csv(io.StringIO(text)).index[1] == pd.Timestamp("2024-01-02")


def test_rejects_two_bars_on_one_day():
    with pytest.raises(DataError, match="duplicate dates"):
        validate(bars(10, 11, dates=["2024-01-01 09:00", "2024-01-01 15:00"]))


def test_rejects_an_empty_file():
    with pytest.raises(DataError, match="not a readable CSV"):
        load_csv(io.StringIO(""))


def test_validation_leaves_the_input_unchanged():
    frame = bars(10, 11).rename(columns=str.upper)
    before = frame.copy()
    validate(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_symbols_are_released_together_and_missing_bars_are_absent():
    data = {
        "B": bars(5, 6, dates=["2024-01-01", "2024-01-03"]),
        "A": bars(1, 2, 3),
    }
    events = list(MarketDataHandler(data))
    assert [sorted(e.bars) for e in events] == [["A", "B"], ["A"], ["A", "B"]]
    assert [e.timestamp.day for e in events] == [1, 2, 3]


def test_history_holds_only_released_bars_and_is_read_only():
    events = iter(MarketDataHandler({"A": bars(1, 2, 3)}))
    history = History(["A"])
    history._append(next(events))
    history._append(next(events))
    closes = history.values("A")
    np.testing.assert_array_equal(closes, [1, 2])
    assert closes.base is None  # no link back to a larger array
    with pytest.raises(ValueError, match="read-only"):
        closes[0] = 99
    # Even a strategy that forces its copy to be writable cannot alter the record.
    closes.flags.writeable = True
    closes[0] = 99
    np.testing.assert_array_equal(history.values("A"), [1, 2])


def test_history_lists_only_symbols_with_a_bar_today():
    data = {"A": bars(1, 2), "B": bars(5)}
    history = History(["A", "B"])
    for event in MarketDataHandler(data):
        history._append(event)
    assert history.updated == ("A",)
