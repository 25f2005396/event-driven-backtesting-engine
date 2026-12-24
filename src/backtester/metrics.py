"""Performance measures. All are calculated after costs.

A measure that is undefined, such as a win rate with no trades, is NaN, not zero.
"""

from __future__ import annotations

import math

import pandas as pd

from .engine import BacktestResult

NAN = float("nan")


def daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().iloc[1:]


def cumulative_return(equity: pd.Series) -> float:
    return equity.iloc[-1] / equity.iloc[0] - 1


def cagr(equity: pd.Series) -> float:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        return NAN
    growth = equity.iloc[-1] / equity.iloc[0]
    return growth ** (1 / years) - 1 if growth > 0 else -1.0


def volatility(equity: pd.Series, periods: int = 252) -> float:
    return daily_returns(equity).std(ddof=1) * math.sqrt(periods)


def sharpe_ratio(equity: pd.Series, risk_free: float = 0.0, periods: int = 252) -> float:
    """Annualised mean excess return divided by its standard deviation."""
    excess = daily_returns(equity) - ((1 + risk_free) ** (1 / periods) - 1)
    spread = excess.std(ddof=1)
    if not spread > 1e-12:
        return NAN
    return excess.mean() / spread * math.sqrt(periods)


def drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def summarise(result: BacktestResult) -> dict[str, float]:
    equity, trades, config = result.equity, result.trades, result.config
    account = result.account.iloc[-1]
    wins = trades.loc[trades["net_pnl"] > 0, "net_pnl"]
    losses = trades.loc[trades["net_pnl"] < 0, "net_pnl"]
    return {
        "Final equity": equity.iloc[-1],
        "Cumulative return": cumulative_return(equity),
        "CAGR": cagr(equity),
        "Volatility": volatility(equity, config.periods_per_year),
        "Sharpe ratio": sharpe_ratio(equity, config.risk_free_rate, config.periods_per_year),
        "Maximum drawdown": drawdown(equity).min(),
        "Closed trades": len(trades),
        "Win rate": len(wins) / len(trades) if len(trades) else NAN,
        "Average win": wins.mean() if len(wins) else NAN,
        "Average loss": losses.mean() if len(losses) else NAN,
        "Profit factor": wins.sum() / -losses.sum() if len(losses) else NAN,
        "Commission and tax": account["commission"] + account["tax"],
        "Borrow fees": account["borrow_fees"],
        "Slippage": account["slippage"],
    }
