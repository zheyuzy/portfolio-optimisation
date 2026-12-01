from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def _quasi_diagonal_order(link):
    n = link.shape[0] + 1
    order = [int(link[-1, 0]), int(link[-1, 1])]
    while len(order) < n:
        expanded = []
        for item in order:
            if item < n:
                expanded.append(item)
            else:
                row = link[item - n]
                expanded.extend([int(row[0]), int(row[1])])
        order = expanded
    return order


def _cluster_var(cov, items):
    sub = cov[np.ix_(items, items)]
    inv_diag = 1.0 / np.diag(sub)
    w = inv_diag / inv_diag.sum()
    return float(w @ sub @ w)


def hrp_weights(returns):
    cov = np.cov(np.asarray(returns, dtype=float), rowvar=False)
    corr = np.corrcoef(np.asarray(returns, dtype=float), rowvar=False)
    dist = np.sqrt(0.5 * (1 - corr))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    order = _quasi_diagonal_order(link)
    weights = pd.Series(1.0, index=order, dtype=float)
    clusters = [order]
    while clusters:
        cluster = clusters.pop()
        if len(cluster) <= 1:
            continue
        mid = len(cluster) // 2
        left, right = cluster[:mid], cluster[mid:]
        var_left = _cluster_var(cov, left)
        var_right = _cluster_var(cov, right)
        total = var_left + var_right
        alpha = 1 - var_left / total if total > 0 else 0.5
        weights[left] *= alpha
        weights[right] *= 1 - alpha
        clusters.extend([left, right])
    out = np.zeros(cov.shape[0])
    out[weights.index.values] = weights.values
    return out / out.sum()


def rmt_denoised_covariance(returns):
    X = np.asarray(returns, dtype=float)
    T, N = X.shape
    corr = np.corrcoef(X, rowvar=False)
    evals, evecs = np.linalg.eigh(corr)
    q = N / T
    lambda_plus = (1 + np.sqrt(q)) ** 2
    noise = evals <= lambda_plus
    if noise.any():
        evals[noise] = evals[noise].mean()
    clean_corr = evecs @ np.diag(evals) @ evecs.T
    d = np.sqrt(np.diag(clean_corr))
    clean_corr = clean_corr / np.outer(d, d)
    std = X.std(axis=0, ddof=1)
    return clean_corr * np.outer(std, std)


def square_root_impact(trade_value, adv, daily_vol, eta=1.0):
    if adv <= 0:
        raise ValueError("adv must be positive")
    return float(eta * daily_vol * np.sqrt(abs(trade_value) / adv))


def almgren_chriss_cost(trade_value, adv, daily_vol, spread_bps=5.0, eta=1.0):
    impact = square_root_impact(trade_value, adv, daily_vol, eta)
    spread_cost = spread_bps / 10000.0
    return float((impact + spread_cost) * abs(trade_value))


def bootstrap_sharpe_ci(returns, n_boot=1000, block=10, ci=0.95, seed=0):
    r = np.asarray(returns, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(r)
    sharpes = []
    n_blocks = int(np.ceil(n / block))
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        sample = np.concatenate([r[s:s + block] for s in starts])[:n]
        std = sample.std(ddof=1)
        sharpes.append(sample.mean() / std * np.sqrt(252) if std > 0 else np.nan)
    sharpes = np.array(sharpes)
    lo = (1 - ci) / 2
    return {
        "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if r.std(ddof=1) > 0 else float("nan"),
        "ci_low": float(np.nanpercentile(sharpes, lo * 100)),
        "ci_high": float(np.nanpercentile(sharpes, (1 - lo) * 100)),
    }
