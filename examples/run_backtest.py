from __future__ import annotations

import pandas as pd

from portfolio_optimisation.backtest import (
    make_black_litterman_strategy,
    make_mean_variance_strategy,
    make_risk_parity_strategy,
    walk_forward_backtest,
)
from portfolio_optimisation.data import download_prices, prices_to_returns
from portfolio_optimisation.metrics import compare_strategies
from portfolio_optimisation.models import efficient_frontier, estimate_parameters


TICKERS = ["SPY", "EFA", "IWM", "VNQ", "TLT", "GLD"]
RISK_FREE = 0.02  # Illustrative flat rate; use the actual rate for your period.


def main() -> None:
    prices = download_prices(TICKERS, start="2010-01-01")
    returns = prices_to_returns(prices, method="simple")
    print(f"Sample: {returns.index.min().date()} to {returns.index.max().date()} "
          f"({len(returns)} daily observations)")

    # Illustrative absolute views (annualised). These are examples of the
    # input format, not forecasts.
    views = {"SPY": 0.08, "TLT": 0.03, "GLD": 0.05}
    confidences = {"SPY": 0.60, "TLT": 0.50, "GLD": 0.40}

    strategies = {
        "min_variance": make_mean_variance_strategy("min_variance", shrinkage=True),
        "max_sharpe": make_mean_variance_strategy(
            "max_sharpe", shrinkage=True, risk_free_rate=RISK_FREE
        ),
        "black_litterman": make_black_litterman_strategy(
            views=views,
            confidences=confidences,
            shrinkage=True,
            tau=0.05,
            risk_free_rate=RISK_FREE,
        ),
        "risk_parity": make_risk_parity_strategy(shrinkage=True),
    }

    portfolio_returns, weights = walk_forward_backtest(
        returns=returns,
        strategies=strategies,
        lookback=252,
        rebalance_frequency=21,
        transaction_cost_bps=5.0,
        include_equal_weight=True,
    )

    table = compare_strategies(
        portfolio_returns,
        benchmark="equal_weight",
        risk_free_rate=RISK_FREE,
    )

    print("\nOut-of-sample comparison (vs equal_weight):\n")
    columns = [
        "annualised_return", "annualised_volatility", "sharpe",
        "maximum_drawdown", "excess_return", "tracking_error", "information_ratio",
    ]
    print(table[columns].astype(float).round(4).to_string())

    latest = weights.index.get_level_values("rebalance_date").max()
    print(f"\nLatest target weights (rebalance {latest.date()}):\n")
    print(weights.xs(latest, level="rebalance_date").round(4).to_string())

    # Illustrative in-sample frontier on the trailing year. In-sample results
    # are optimistic; this is for inspection, not evaluation.
    trailing = returns.iloc[-252:]
    mu, cov = estimate_parameters(trailing, shrinkage=True)
    frontier = efficient_frontier(mu, cov, points=8, risk_free_rate=RISK_FREE)
    print("\nIn-sample efficient frontier, trailing 252 days (illustrative only):\n")
    print(frontier[["return", "volatility", "sharpe"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
