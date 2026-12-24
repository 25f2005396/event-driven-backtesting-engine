"""Write a new strategy, run it, and check it for look-ahead.

Run from the project folder:  python examples/custom_strategy.py
"""

from pathlib import Path

from backtester import Backtest, Direction, Strategy, check_strategy, load_directory, summarise


class Breakout(Strategy):
    """Long after a new 40-day closing high, short after a new 40-day closing low."""

    name = "Breakout"
    lookback = 41

    def decide(self, symbol, closes):
        previous, latest = closes[:-1], closes[-1]
        if latest > previous.max():
            return Direction.LONG
        if latest < previous.min():
            return Direction.SHORT
        return None  # keep the current position


def main() -> None:
    data = load_directory(Path(__file__).parent / "data")
    dates = next(iter(data.values())).index
    check_strategy(Breakout, data, cutoffs=[dates[200], dates[600]])
    print("Look-ahead check passed\n")

    for name, value in summarise(Backtest(data, Breakout()).run()).items():
        print(f"{name:20} {value:14,.4f}")


if __name__ == "__main__":
    main()
