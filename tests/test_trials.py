from backtester import Momentum, TrialLog, compare
from backtester.sample import sample_prices


def test_counts_distinct_settings_and_continues_from_a_file(tmp_path):
    data = {"A": sample_prices(bars=80)}
    path = tmp_path / "trials.jsonl"
    log = TrialLog(path)
    results = compare(data, [Momentum(5), Momentum(10)], log=log)
    assert len(log) == 2  # the benchmark is not a trial
    assert results["Momentum (2)"].parameters == {"long_only": False, "period": 10}

    compare(data, [Momentum(5)], log=log)
    assert len(log) == 2  # a repeat is not a new trial

    log = TrialLog(path)
    compare(data, [Momentum(5, long_only=True)], log=log)
    assert len(log) == 3
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
