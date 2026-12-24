"""Compare the three baseline strategies with buy and hold on synthetic data.

Run from the project folder:  python examples/compare_strategies.py
"""

from pathlib import Path

from backtester import (
    BacktestConfig,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    TrialLog,
    compare,
    load_directory,
    summary_table,
)

HERE = Path(__file__).parent


def main() -> None:
    data = load_directory(HERE / "data")
    config = BacktestConfig(commission_rate=0.0005, slippage_rate=0.0005, borrow_rate=0.03)
    output = HERE / "output"
    log = TrialLog(output / "trials.jsonl")
    strategies = [MovingAverageCrossover(), MeanReversion(), Momentum()]
    results = compare(data, strategies, config, log=log)

    table = summary_table(results)
    print("Simulated results on synthetic prices\n")
    print(table.T.round(4).to_string())
    print(f"\nDistinct settings tried so far: {len(log)}")

    table.to_csv(output / "summary.csv")
    for name, result in results.items():
        result.trades.to_csv(output / f"trades_{name.lower().replace(' ', '_')}.csv", index=False)
    print(f"\nTrade lists saved in {output}")


if __name__ == "__main__":
    main()
