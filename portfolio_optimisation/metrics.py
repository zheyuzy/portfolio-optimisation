from __future__ import annotations

import numpy as np
import pandas as pd

ANNUALISATION = 252.0


def performance_summary(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    annualisation: float = ANNUALISATION,
) -> pd.Series:
    """Annualised return, volatility, Sharpe ratio and maximum drawdown."""
    clean = returns.dropna().astype(float)
    if clean.empty:
        raise ValueError("Returns cannot be empty.")

    n = len(clean)
    cumulative = float((1.0 + clean).prod() - 1.0)
    annual_return = float((1.0 + cumulative) ** (annualisation / n) - 1.0)
    annual_vol = float(clean.std(ddof=1) * np.sqrt(annualisation)) if n > 1 else np.nan

    sharpe = (
        (annual_return - risk_free_rate) / annual_vol
        if annual_vol and np.isfinite(annual_vol) and annual_vol > 1e-12
        else np.nan
    )

    wealth = (1.0 + clean).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0

    return pd.Series(
        {
            "cumulative_return": cumulative,
            "annualised_return": annual_return,
            "annualised_volatility": annual_vol,
            "sharpe": sharpe,
            "maximum_drawdown": float(drawdown.min()),
            "observations": n,
        }
    )


def relative_performance(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    annualisation: float = ANNUALISATION,
) -> pd.Series:
    """
    Performance of a strategy relative to a benchmark.

    excess_return      : annualised mean of (strategy - benchmark)
    tracking_error     : annualised std of (strategy - benchmark)
    information_ratio  : excess_return / tracking_error
    """
    aligned = pd.concat(
        [strategy_returns.rename("s"), benchmark_returns.rename("b")], axis=1
    ).dropna()
    if aligned.empty:
        raise ValueError("No overlapping observations.")

    diff = aligned["s"] - aligned["b"]
    excess = float(diff.mean() * annualisation)
    te = float(diff.std(ddof=1) * np.sqrt(annualisation)) if len(diff) > 1 else np.nan
    ir = excess / te if te and np.isfinite(te) and te > 0 else np.nan

    return pd.Series(
        {
            "excess_return": excess,
            "tracking_error": te,
            "information_ratio": ir,
        }
    )


def compare_strategies(
    portfolio_returns: pd.DataFrame,
    benchmark: str = "equal_weight",
    risk_free_rate: float = 0.0,
    annualisation: float = ANNUALISATION,
) -> pd.DataFrame:
    """
    One row per strategy: performance statistics plus relative stats against a benchmark.

    Rows are computed only over dates on which every strategy has a return,
    so the comparison is like-for-like.
    """
    if benchmark not in portfolio_returns.columns:
        raise ValueError(f"Benchmark {benchmark!r} not found in columns.")

    common = portfolio_returns.dropna(how="any")
    if common.empty:
        raise ValueError("No dates common to all strategies.")

    rows = {}
    for name in common.columns:
        summary = performance_summary(common[name], risk_free_rate, annualisation)
        relative = relative_performance(common[name], common[benchmark], annualisation)
        rows[name] = pd.concat([summary, relative])

    return pd.DataFrame(rows).T
