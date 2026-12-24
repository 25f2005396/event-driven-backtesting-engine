# Event-Driven Backtesting Engine

A Python engine, written from scratch, for testing systematic trading strategies on
historical daily prices. It processes one date at a time, supports long and short
positions, applies trading costs, and includes automated checks for look-ahead bias.

All results are simulations and do not establish future profitability.

## Installation

Python 3.11 or later is required.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux and macOS
pip install -e ".[dashboard,dev]"
```

## Usage

```bash
python examples/compare_strategies.py    # three strategies against buy and hold
python examples/custom_strategy.py       # write and check a new strategy
backtester-dashboard                     # interactive dashboard
pytest                                   # tests
```

From Python:

```python
from backtester import Backtest, BacktestConfig, MovingAverageCrossover, load_csv, summarise

data = {"SAMPLE_A": load_csv("examples/data/SAMPLE_A.csv")}
config = BacktestConfig(commission_rate=0.0005, slippage_rate=0.0005, borrow_rate=0.03)
result = Backtest(data, MovingAverageCrossover(20, 50), config).run()

print(summarise(result))
print(result.trades)
```

With Docker:

```bash
docker build -t backtester .
docker run --rm -p 8501:8501 backtester    # then open http://localhost:8501
```

## Data format

One CSV file per symbol, with `date`, `open`, `high`, `low`, `close` and `volume` columns.
Dates must be written as YYYY-MM-DD, unique and in ascending order. Files with missing values or inconsistent prices
are rejected with a message, not repaired. Prices should already be adjusted for splits and
dividends, and all symbols must share one currency.

The files in `examples/data` are synthetic and do not represent real securities.

## How it works

```
CSV data -> Market Data Handler -> Strategy -> Portfolio Manager -> Order Manager
                                                    ^                    |
                                                    |                    v
                                                FillEvent <------ Execution Handler
```

For each date, the engine:

1. charges borrow fees on open short positions;
2. tries to fill orders placed on earlier bars;
3. values the portfolio at the close;
4. passes the completed bar to the strategy, whose orders can fill only on a later bar.

| Module | Purpose |
| --- | --- |
| `data.py` | Validates prices, releases bars and holds the read-only history |
| `events.py`, `engine.py` | Event types, queue and main loop |
| `strategies/` | Strategy interface, three baselines and the benchmark |
| `portfolio.py` | Sizing, exposure limit and long/short accounting |
| `orders.py`, `execution.py` | Order status, simulated fills and costs |
| `metrics.py`, `compare.py` | Performance measures and strategy comparison |
| `lookahead.py` | Look-ahead checks |
| `trials.py` | Records how many settings have been tried |
| `dashboard/` | Streamlit dashboard |

The exact rules and their limitations are described in [docs/assumptions.md](docs/assumptions.md).

## Testing

The tests compare fills, costs and accounts with hand-calculated results, check that the
accounts balance after every event, and compare a complete run with a separate Pandas
calculation. The look-ahead tests remove or change future prices and require earlier results
to stay the same. Deliberately faulty components confirm that these tests detect a leak.

## Licence

MIT. See [LICENSE](LICENSE).
