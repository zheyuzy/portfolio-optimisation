from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

from .models import (
    OptimisationError,
    black_litterman_weights,
    estimate_parameters,
    max_sharpe,
    min_variance,
    risk_parity,
)

WeightFunction = Callable[[pd.DataFrame], pd.Series]


def _equal_weight(training_returns: pd.DataFrame) -> pd.Series:
    n = training_returns.shape[1]
    return pd.Series(np.full(n, 1.0 / n), index=training_returns.columns, name="equal_weight")


def _clean_weights(raw, columns: pd.Index, name: str) -> pd.Series:
    if isinstance(raw, pd.Series):
        weights = raw.reindex(columns).fillna(0.0)
    else:
        weights = pd.Series(np.asarray(raw, dtype=float), index=columns)

    weights = weights.astype(float)
    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError(f"Strategy {name!r} produced non-finite weights.")
    total = weights.sum()
    if abs(total) < 1e-12:
        raise ValueError(f"Strategy {name!r} produced weights summing to zero.")
    return weights / total


def walk_forward_backtest(
    returns: pd.DataFrame,
    strategies: dict[str, WeightFunction],
    lookback: int = 252,
    rebalance_frequency: int = 21,
    transaction_cost_bps: float = 0.0,
    include_equal_weight: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Walk-forward out-of-sample backtest.

    At each rebalance date t, each strategy sees only the `lookback` returns
    strictly before t. Its weights are then held for the next
    `rebalance_frequency` observations. Weights are held constant within a
    block (an implicit daily rebalance to target), and turnover costs are
    charged on the first day of each block.

    If a strategy's optimiser fails, the strategy keeps its previous weights
    (or equal weight on the first rebalance) and a warning is issued. The
    failure is never silent.

    Returns
    -------
    portfolio_returns:
        Daily out-of-sample returns, one column per strategy. Days before the
        first rebalance are NaN.
    weights:
        Target weights at each rebalance, indexed by (rebalance_date, strategy).
    """
    returns = returns.dropna(how="any").astype(float)
    if returns.empty:
        raise ValueError("Returns cannot be empty.")
    if lookback <= 0 or rebalance_frequency <= 0:
        raise ValueError("lookback and rebalance_frequency must be positive.")
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative.")

    all_strategies: dict[str, WeightFunction] = {}
    if include_equal_weight:
        all_strategies["equal_weight"] = _equal_weight
    all_strategies.update(strategies)

    if not all_strategies:
        raise ValueError("At least one strategy is required.")

    names = list(all_strategies)
    columns = returns.columns
    cost_rate = transaction_cost_bps / 10_000.0

    portfolio_returns = pd.DataFrame(np.nan, index=returns.index, columns=names)
    previous = {name: pd.Series(0.0, index=columns) for name in names}
    records: dict[tuple[pd.Timestamp, str], pd.Series] = {}

    for start in range(lookback, len(returns), rebalance_frequency):
        end = min(start + rebalance_frequency, len(returns))
        training = returns.iloc[start - lookback : start]
        holding = returns.iloc[start:end]
        rebalance_date = returns.index[start]

        for name, strategy in all_strategies.items():
            try:
                weights = _clean_weights(strategy(training), columns, name)
            except OptimisationError as exc:
                warnings.warn(
                    f"{name} failed at {rebalance_date.date()}; holding previous weights. ({exc})",
                    stacklevel=2,
                )
                held = previous[name]
                weights = held if held.abs().sum() > 0 else _equal_weight(training)

            turnover = float((weights - previous[name]).abs().sum())
            block = holding @ weights
            block = block.copy()
            block.iloc[0] -= turnover * cost_rate

            portfolio_returns.loc[holding.index, name] = block.to_numpy()
            records[(rebalance_date, name)] = weights
            previous[name] = weights

    weights_frame = pd.DataFrame.from_dict(records, orient="index")
    weights_frame.index = pd.MultiIndex.from_tuples(
        weights_frame.index, names=["rebalance_date", "strategy"]
    )
    weights_frame = weights_frame.sort_index()

    return portfolio_returns.dropna(how="all"), weights_frame


def make_mean_variance_strategy(
    kind: str = "max_sharpe",
    shrinkage: bool = False,
    risk_free_rate: float = 0.0,
) -> WeightFunction:
    """Strategy factory for minimum-variance or maximum-Sharpe portfolios."""
    if kind not in {"max_sharpe", "min_variance"}:
        raise ValueError("kind must be 'max_sharpe' or 'min_variance'.")

    def strategy(training_returns: pd.DataFrame) -> pd.Series:
        mu, cov = estimate_parameters(training_returns, shrinkage=shrinkage)
        if kind == "max_sharpe":
            return max_sharpe(mu, cov, risk_free_rate=risk_free_rate)
        return min_variance(mu, cov)

    return strategy


def make_black_litterman_strategy(
    views: dict[str, float],
    confidences: dict[str, float] | None = None,
    shrinkage: bool = False,
    tau: float = 0.05,
    risk_free_rate: float = 0.0,
) -> WeightFunction:
    """
    Strategy factory for Black-Litterman max-Sharpe portfolios.

    Views for assets missing from the universe are skipped, so the same
    strategy can run on any subset of tickers.
    """

    def strategy(training_returns: pd.DataFrame) -> pd.Series:
        mu, cov = estimate_parameters(training_returns, shrinkage=shrinkage)
        universe = set(training_returns.columns)

        active_views = {a: v for a, v in views.items() if a in universe}
        active_conf = None
        if confidences is not None:
            active_conf = {a: c for a, c in confidences.items() if a in active_views}

        return black_litterman_weights(
            prior_returns=mu,
            covariance=cov,
            views=active_views,
            confidences=active_conf,
            tau=tau,
            risk_free_rate=risk_free_rate,
        )

    return strategy


def make_risk_parity_strategy(shrinkage: bool = False) -> WeightFunction:
    """Strategy factory for equal-risk-contribution portfolios."""

    def strategy(training_returns: pd.DataFrame) -> pd.Series:
        _, cov = estimate_parameters(training_returns, shrinkage=shrinkage)
        return risk_parity(cov)

    return strategy
