from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_optimisation.advanced import (
    almgren_chriss_cost,
    bootstrap_sharpe_ci,
    hrp_weights,
    rmt_denoised_covariance,
)


def crypto_returns(price_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    series = {}
    for name, frame in price_frames.items():
        df = frame.sort_values("timestamp")
        daily = df.set_index(pd.to_datetime(df["timestamp"]).dt.normalize())["close"].groupby(level=0).last()
        series[name] = np.log(daily / daily.shift(1))
    return pd.DataFrame(series).dropna()


def walk_forward_crypto(returns: pd.DataFrame, train_window=180, rebalance=30,
                        adv=None, portfolio_value=1_000_000.0):
    R = returns.values
    n_assets = R.shape[1]
    strategies = {"hrp": [], "equal_weight": [], "min_variance": []}
    costs = {"hrp": 0.0, "equal_weight": 0.0, "min_variance": 0.0}
    prev_w = {k: np.zeros(n_assets) for k in strategies}
    daily_vol = returns.std().values
    for start in range(train_window, len(R) - rebalance, rebalance):
        train = R[start - train_window:start]
        test = R[start:start + rebalance]
        cov = rmt_denoised_covariance(train)
        w_hrp = hrp_weights(train)
        w_eq = np.full(n_assets, 1.0 / n_assets)
        inv = np.linalg.pinv(cov)
        w_mv = inv @ np.ones(n_assets)
        w_mv = np.clip(w_mv, 0, None)
        w_mv = w_mv / w_mv.sum() if w_mv.sum() > 0 else w_eq
        for name, w in (("hrp", w_hrp), ("equal_weight", w_eq), ("min_variance", w_mv)):
            port = test @ w
            if adv is not None:
                trade = np.abs(w - prev_w[name]) * portfolio_value
                cost = sum(almgren_chriss_cost(tv, a, v) for tv, a, v in zip(trade, adv, daily_vol))
                costs[name] += cost / portfolio_value
                port = port.copy()
                port[0] -= cost / portfolio_value
            strategies[name].extend(port.tolist())
            prev_w[name] = w
    out = {}
    for name, series in strategies.items():
        arr = np.array(series)
        ci = bootstrap_sharpe_ci(arr, n_boot=300, seed=0)
        out[name] = {**ci, "total_return": float(np.exp(arr.sum()) - 1), "cost_drag": float(costs[name])}
    return out
