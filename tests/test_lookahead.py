import pytest

from backtester import (
    Backtest,
    BacktestConfig,
    BuyAndHold,
    Direction,
    LookAheadError,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    Strategy,
    check_strategy,
)
from backtester.data import History, validate
from backtester.lookahead import change_future, check_run
from backtester.sample import sample_data

DATA = {symbol: frame.iloc[:300] for symbol, frame in sample_data().items()}
DATES = DATA["SAMPLE_A"].index
CUTOFFS = [DATES[i] for i in (80, 150, 151, 260)]


@pytest.mark.parametrize("order_type", ["market", "limit"])
@pytest.mark.parametrize(
    "factory",
    [MovingAverageCrossover, MeanReversion, lambda: Momentum(20), BuyAndHold],
    ids=["crossover", "mean reversion", "momentum", "buy and hold"],
)
def test_built_in_strategies_do_not_look_ahead(factory, order_type):
    check_strategy(factory, DATA, CUTOFFS, BacktestConfig(order_type=order_type))


def test_a_cutoff_before_the_first_trade_is_not_a_false_alarm():
    check_strategy(MovingAverageCrossover, DATA, [DATES[30]])


class Leaky(Strategy):
    """Deliberately faulty: it is given the whole dataset and reads tomorrow's close."""

    name = "Leaky"

    def __init__(self, data):
        super().__init__()
        self.data = data

    def on_bar(self, history):
        self.now = history.now
        yield from super().on_bar(history)

    def decide(self, symbol, closes):
        later = self.data[symbol]["close"].loc[self.now :]
        rises = len(later) > 1 and later.iloc[1] > closes[-1]
        return Direction.LONG if rises else Direction.SHORT


def test_a_leaky_strategy_is_detected():
    with pytest.raises(LookAheadError, match="signals"):
        check_run(lambda data: Backtest(data, Leaky(data)).run(), DATA, CUTOFFS)


def test_a_leaky_data_feed_is_detected(monkeypatch):
    """A fault in the engine itself: history that runs one bar ahead."""

    def run(data):
        engine = Backtest(data, Momentum(5))
        closes = {s: f["close"].to_numpy() for s, f in engine.data._data.items()}

        def values(self, symbol, field="close", last=None):
            end = self.count(symbol) + 1
            return closes[symbol][max(0, end - last) : end]

        monkeypatch.setattr(History, "values", values)
        return engine.run()

    with pytest.raises(LookAheadError):
        check_run(run, DATA, CUTOFFS)


def test_changed_data_is_still_valid_and_keeps_the_past():
    changed = change_future(DATA, CUTOFFS[1])
    for symbol, frame in changed.items():
        validate(frame)
        assert frame.loc[: CUTOFFS[1]].equals(DATA[symbol].loc[: CUTOFFS[1]])
        assert not frame.equals(DATA[symbol])
