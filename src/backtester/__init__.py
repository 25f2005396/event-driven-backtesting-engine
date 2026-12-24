"""An event-driven backtesting engine for daily long and short strategies."""

from .compare import compare, summary_table
from .config import BacktestConfig
from .data import DataError, History, load_csv, load_directory
from .engine import Backtest, BacktestResult
from .events import Direction, OrderType, SignalEvent
from .lookahead import LookAheadError, check_strategy
from .metrics import summarise
from .strategies import BuyAndHold, MeanReversion, Momentum, MovingAverageCrossover, Strategy
from .trials import TrialLog

__version__ = "0.1.0"

__all__ = [
    "Backtest", "BacktestConfig", "BacktestResult", "BuyAndHold", "DataError", "Direction",
    "History", "LookAheadError", "MeanReversion", "Momentum", "MovingAverageCrossover",
    "OrderType", "SignalEvent", "Strategy", "TrialLog", "check_strategy", "compare", "load_csv",
    "load_directory", "summarise", "summary_table",
]
