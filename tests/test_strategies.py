import numpy as np
import pytest

from backtester import Direction, MeanReversion, Momentum, MovingAverageCrossover
from backtester.data import History, MarketDataHandler
from helpers import bars

LONG, SHORT, FLAT = Direction.LONG, Direction.SHORT, Direction.FLAT


def directions(strategy, prices):
    history = History(["A"])
    found = []
    for event in MarketDataHandler({"A": bars(*prices)}):
        history._append(event)
        signals = list(strategy.on_bar(history))
        found.append(signals[0].direction if signals else None)
    return found


def test_moving_average_crossover():
    # Averages of the last 1 and 3 closes, compared from the third bar.
    prices = [10, 10, 13, 9, 9, 9]
    assert directions(MovingAverageCrossover(1, 3), prices) == [
        None, None, LONG, SHORT, SHORT, FLAT
    ]


def test_long_only_turns_short_signals_into_cash():
    prices = [10, 10, 13, 9]
    assert directions(MovingAverageCrossover(1, 3, long_only=True), prices)[-2:] == [LONG, FLAT]


def test_momentum():
    assert directions(Momentum(2), [10, 11, 12, 11, 8]) == [None, None, LONG, FLAT, SHORT]


def test_mean_reversion_enters_holds_and_exits():
    strategy = MeanReversion(window=4, entry=1.4, exit=0.5)
    # Scores from bar 4: -1.50 (enter long), -0.80 (hold), -0.17 (exit), +1.31 (stay out)
    prices = [10, 10, 10, 6, 7, 8, 10]
    assert directions(strategy, prices)[3:] == [LONG, LONG, FLAT, FLAT]


def test_mean_reversion_exits_after_a_jump_past_the_average():
    strategy = MeanReversion(window=4, entry=1.45, exit=0.5)
    assert directions(strategy, [10, 10, 10, 6, 11])[3:] == [LONG, FLAT]


def test_constant_prices_give_no_position():
    for strategy in (MovingAverageCrossover(3, 7), MeanReversion(5), Momentum(3)):
        found = [d for d in directions(strategy, [0.1] * 12) if d is not None]
        assert found and set(found) == {FLAT}


@pytest.mark.parametrize(
    "build",
    [
        lambda: MovingAverageCrossover(50, 20),
        lambda: MovingAverageCrossover(0, 20),
        lambda: MeanReversion(entry=0.5, exit=1),
        lambda: MeanReversion(window=1),
        lambda: Momentum(0),
        lambda: Momentum(2.5),
    ],
)
def test_invalid_parameters(build):
    with pytest.raises(ValueError):
        build()


def test_strategies_accept_numpy_values():
    assert Momentum(1).decide("A", np.array([1.0, 2.0])) is LONG
