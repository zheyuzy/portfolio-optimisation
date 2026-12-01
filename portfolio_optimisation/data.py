from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .alpaca_client import close_panel


def download_prices(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    ticker_list = list(dict.fromkeys(tickers))
    if not ticker_list:
        raise ValueError("At least one ticker is required.")
    prices = close_panel(ticker_list, start, end, adjustment="all")
    if prices.empty:
        raise ValueError("No price data was returned.")
    missing = [t for t in ticker_list if t not in prices.columns]
    if missing:
        raise ValueError(f"No price data for tickers: {missing}")
    prices = prices[ticker_list].sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.ffill().dropna(how="any")
    if prices.empty:
        raise ValueError("Price data is empty after cleaning.")
    return prices.astype(float)


def prices_to_returns(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    if prices.empty:
        raise ValueError("Prices cannot be empty.")
    if method == "simple":
        returns = prices.pct_change()
    elif method == "log":
        returns = np.log(prices / prices.shift(1))
    else:
        raise ValueError("method must be 'simple' or 'log'.")
    return returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
