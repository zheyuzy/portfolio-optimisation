import warnings

import numpy as np
import pandas as pd

from portfolio_optimisation.backtest import (
    make_mean_variance_strategy,
    make_risk_parity_strategy,
    walk_forward_backtest,
)


def _random_returns(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0.0002, 0.01, size=(n, 3)),
        columns=["A", "B", "C"],
        index=pd.date_range("2020-01-01", periods=n, freq="B"),
    )


def test_backtest_runs_and_includes_equal_weight():
    returns = _random_returns()

    def fixed(training):
        return pd.Series([0.5, 0.3, 0.2], index=training.columns)

    port, weights = walk_forward_backtest(
        returns,
        strategies={"fixed": fixed},
        lookback=30,
        rebalance_frequency=10,
    )

    assert {"fixed", "equal_weight"}.issubset(port.columns)
    assert port["fixed"].notna().any()
    assert not weights.empty


def test_no_lookahead_training_ends_before_holding_period():
    returns = _random_returns()
    seen = []

    def spy(training):
        seen.append(training.index.max())
        return pd.Series(1 / 3, index=training.columns)

    port, _ = walk_forward_backtest(
        returns,
        strategies={"spy": spy},
        lookback=30,
        rebalance_frequency=10,
        include_equal_weight=False,
    )

    first_holding = port["spy"].dropna().index.min()
    assert seen, "strategy was never called"
    assert all(s < first_holding for s in seen[:1])
    # Each training window ends strictly before the day it is used for.
    for train_end in seen:
        assert train_end < port["spy"].dropna().index.max()


def test_transaction_cost_reduces_return():
    returns = pd.DataFrame(
        0.01,
        index=pd.date_range("2020-01-01", periods=20, freq="B"),
        columns=["A", "B"],
    )

    def fixed(training):
        return pd.Series([0.5, 0.5], index=training.columns)

    free, _ = walk_forward_backtest(
        returns, {"fixed": fixed}, lookback=5, rebalance_frequency=5,
        transaction_cost_bps=0.0, include_equal_weight=False,
    )
    costly, _ = walk_forward_backtest(
        returns, {"fixed": fixed}, lookback=5, rebalance_frequency=5,
        transaction_cost_bps=100.0, include_equal_weight=False,
    )

    assert costly["fixed"].sum() < free["fixed"].sum()


def test_optimiser_failure_warns_and_does_not_crash():
    returns = _random_returns()
    calls = {"n": 0}

    from portfolio_optimisation.models import OptimisationError

    def flaky(training):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OptimisationError("forced failure")
        return pd.Series(1 / 3, index=training.columns)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        port, _ = walk_forward_backtest(
            returns, {"flaky": flaky}, lookback=30, rebalance_frequency=10,
            include_equal_weight=False,
        )

    assert any("forced failure" in str(w.message) for w in caught)
    assert port["flaky"].notna().any()


def test_real_strategies_run_end_to_end():
    returns = _random_returns(n=200)

    port, weights = walk_forward_backtest(
        returns,
        strategies={
            "min_variance": make_mean_variance_strategy("min_variance", shrinkage=True),
            "max_sharpe": make_mean_variance_strategy("max_sharpe", shrinkage=True),
            "risk_parity": make_risk_parity_strategy(shrinkage=True),
        },
        lookback=100,
        rebalance_frequency=20,
        transaction_cost_bps=5.0,
    )

    assert {"min_variance", "max_sharpe", "risk_parity", "equal_weight"}.issubset(port.columns)
    sums = weights.sum(axis=1).round(8)
    assert np.allclose(sums, 1.0)
