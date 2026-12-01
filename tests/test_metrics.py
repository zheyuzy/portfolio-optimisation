import numpy as np
import pandas as pd

from portfolio_optimisation.metrics import (
    compare_strategies,
    performance_summary,
    relative_performance,
)


def test_performance_summary_on_constant_returns():
    idx = pd.date_range("2020-01-01", periods=252, freq="B")
    r = pd.Series(0.001, index=idx)

    stats = performance_summary(r)

    assert stats["maximum_drawdown"] == 0.0
    assert np.isclose(stats["annualised_volatility"], 0.0)
    assert np.isnan(stats["sharpe"])
    assert stats["cumulative_return"] > 0


def test_relative_performance_zero_excess_for_identical_series():
    idx = pd.date_range("2020-01-01", periods=50, freq="B")
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 50), index=idx)

    rel = relative_performance(r, r)

    assert rel["excess_return"] == 0.0
    assert rel["tracking_error"] == 0.0


def test_compare_strategies_uses_common_dates():
    idx = pd.date_range("2020-01-01", periods=30, freq="B")
    frame = pd.DataFrame(
        {"equal_weight": 0.001, "other": 0.002},
        index=idx,
    )
    frame.loc[idx[:5], "other"] = np.nan

    table = compare_strategies(frame, benchmark="equal_weight")

    assert set(table.index) == {"equal_weight", "other"}
    assert table.loc["other", "observations"] == 25
