from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import yfinance as yf


def download_prices(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """
    Download dividend- and split-adjusted closing prices from Yahoo Finance.

    Parameters
    ----------
    tickers:
        Yahoo Finance symbols, e.g. ["SPY", "TLT"]. Duplicates are removed
        and the original order is kept.
    start:
        Inclusive start date, e.g. "2010-01-01".
    end:
        Exclusive end date, or None for the latest available data.

    Returns
    -------
    pandas.DataFrame
        Prices indexed by date, one column per ticker. Only dates on which
        every ticker has a price are kept, so all assets share one sample.
    """
    ticker_list = list(dict.fromkeys(tickers))
    if not ticker_list:
        raise ValueError("At least one ticker is required.")

    raw = yf.download(
        ticker_list,
        start=start,
        end=end,
        auto_adjust=True,      # Close is already adjusted for splits and dividends
        progress=False,
        group_by="column",
        threads=False,
    )
    if raw is None or raw.empty:
        raise ValueError("No price data was returned.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            raise ValueError("Downloaded data has no 'Close' column.")
        prices = raw["Close"]
    else:
        if "Close" not in raw.columns:
            raise ValueError("Downloaded data has no 'Close' column.")
        prices = raw[["Close"]].rename(columns={"Close": ticker_list[0]})

    missing = [t for t in ticker_list if t not in prices.columns]
    if missing:
        raise ValueError(f"No price data for tickers: {missing}")

    prices = prices[ticker_list].sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    # Forward-fill short gaps (e.g. a holiday for one market), then keep
    # only the common sample so every asset has a price on every row.
    prices = prices.ffill().dropna(how="any")

    if prices.empty:
        raise ValueError("Price data is empty after cleaning.")

    return prices.astype(float)


def prices_to_returns(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    """
    Convert prices to periodic returns.

    Parameters
    ----------
    prices:
        Price DataFrame, indexed by date.
    method:
        "simple" for P_t / P_{t-1} - 1, or "log" for ln(P_t / P_{t-1}).
    """
    if prices.empty:
        raise ValueError("Prices cannot be empty.")

    if method == "simple":
        returns = prices.pct_change()
    elif method == "log":
        returns = np.log(prices / prices.shift(1))
    else:
        raise ValueError("method must be 'simple' or 'log'.")

    return returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
