from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252.0
_TOL = 1e-6


class OptimisationError(RuntimeError):
    """Raised when a constrained optimiser returns an infeasible or failed solution."""


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def estimate_parameters(
    returns: pd.DataFrame,
    annualisation: float = TRADING_DAYS,
    shrinkage: bool = False,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Estimate annualised expected returns and covariance from periodic returns.

    Expected returns are arithmetic sample means times `annualisation`.
    Covariance is either the sample covariance or, if `shrinkage=True`, the
    Ledoit-Wolf shrinkage estimate, which shrinks the sample covariance toward
    a scaled identity matrix by a data-driven amount [1][2].
    """
    clean = returns.dropna(how="any")
    if clean.shape[0] < 2:
        raise ValueError("At least two observations are required.")

    mu = clean.mean() * annualisation

    if shrinkage:
        estimator = LedoitWolf().fit(clean.to_numpy(dtype=float))
        cov_values = estimator.covariance_
    else:
        cov_values = clean.cov().to_numpy(dtype=float)

    covariance = pd.DataFrame(
        cov_values * annualisation,
        index=clean.columns,
        columns=clean.columns,
    )
    covariance = (covariance + covariance.T) / 2.0
    return mu, covariance


def _align(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:
    assets = list(expected_returns.index)
    if set(assets) != set(covariance.index) or set(assets) != set(covariance.columns):
        raise ValueError("Expected returns and covariance must use the same assets.")

    mu = expected_returns.loc[assets].astype(float)
    sigma = covariance.loc[assets, assets].astype(float)
    sigma = (sigma + sigma.T) / 2.0
    return mu, sigma


# --------------------------------------------------------------------------
# Optimiser core
# --------------------------------------------------------------------------

def _bounds(n_assets: int, long_only: bool) -> list[tuple[float, float]]:
    return [(0.0, 1.0)] * n_assets if long_only else [(-1.0, 1.0)] * n_assets


def _sum_to_one() -> dict:
    return {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}


def _is_feasible(weights: np.ndarray, long_only: bool) -> bool:
    if not np.isfinite(weights).all():
        return False
    if abs(weights.sum() - 1.0) > _TOL:
        return False
    if long_only and (weights < -_TOL).any():
        return False
    return True


def _optimise(
    objective,
    n_assets: int,
    long_only: bool,
    extra_constraints: Sequence[dict] = (),
) -> np.ndarray:
    """
    Minimise `objective` over fully-invested weights using SLSQP.

    SLSQP sometimes reports a line-search failure even at a good point. The
    solution is accepted if it is feasible; otherwise OptimisationError is
    raised so the caller can decide how to handle it.
    """
    x0 = np.full(n_assets, 1.0 / n_assets)
    result = minimize(
        objective,
        x0=x0,
        method="SLSQP",
        bounds=_bounds(n_assets, long_only),
        constraints=[_sum_to_one(), *extra_constraints],
        options={"maxiter": 1_000, "ftol": 1e-10},
    )

    weights = np.asarray(result.x, dtype=float)
    if not _is_feasible(weights, long_only):
        raise OptimisationError(f"Optimisation failed: {result.message}")

    if long_only:
        weights = np.clip(weights, 0.0, None)
    weights[np.abs(weights) < 1e-10] = 0.0
    return weights / weights.sum()


# --------------------------------------------------------------------------
# Mean-variance optimisation
# --------------------------------------------------------------------------

def min_variance(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    long_only: bool = True,
) -> pd.Series:
    """Minimum-variance portfolio: min w'Σw subject to sum(w) = 1."""
    mu, sigma = _align(expected_returns, covariance)
    s = sigma.to_numpy()

    weights = _optimise(
        objective=lambda w: float(w @ s @ w),
        n_assets=len(mu),
        long_only=long_only,
    )
    return pd.Series(weights, index=mu.index, name="min_variance")


def max_sharpe(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
) -> pd.Series:
    """Maximum-Sharpe (tangency) portfolio for annualised inputs."""
    mu, sigma = _align(expected_returns, covariance)
    m = mu.to_numpy()
    s = sigma.to_numpy()

    def negative_sharpe(w: np.ndarray) -> float:
        variance = max(float(w @ s @ w), 1e-16)
        return -(float(w @ m) - risk_free_rate) / np.sqrt(variance)

    weights = _optimise(
        objective=negative_sharpe,
        n_assets=len(m),
        long_only=long_only,
    )
    return pd.Series(weights, index=mu.index, name="max_sharpe")


def efficient_frontier(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    points: int = 25,
    long_only: bool = True,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """
    Trace the efficient frontier by solving min-variance for a grid of targets.

    The grid runs from the minimum-variance portfolio's expected return up to
    the highest single-asset expected return, which covers the efficient part
    of the frontier. Targets that cannot be solved are skipped.
    """
    if points < 2:
        raise ValueError("points must be at least 2.")

    mu, sigma = _align(expected_returns, covariance)
    m = mu.to_numpy()
    s = sigma.to_numpy()
    n = len(m)

    mvp = min_variance(mu, sigma, long_only=long_only)
    low = float(mvp.to_numpy() @ m)
    high = float(m.max())
    if high <= low:
        high = low + 1e-8

    rows = []
    for target in np.linspace(low, high, points):
        constraint = {
            "type": "eq",
            "fun": lambda w, t=target: float(w @ m) - t,
        }
        try:
            w = _optimise(
                objective=lambda x: float(x @ s @ x),
                n_assets=n,
                long_only=long_only,
                extra_constraints=[constraint],
            )
        except OptimisationError:
            continue

        ret = float(w @ m)
        vol = float(np.sqrt(max(w @ s @ w, 0.0)))
        row = {
            "target_return": float(target),
            "return": ret,
            "volatility": vol,
            "sharpe": (ret - risk_free_rate) / vol if vol > 0 else np.nan,
        }
        row.update({asset: float(weight) for asset, weight in zip(mu.index, w)})
        rows.append(row)

    if not rows:
        raise OptimisationError("Could not construct any frontier point.")

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Black-Litterman
# --------------------------------------------------------------------------

def black_litterman_posterior(
    prior_returns: pd.Series,
    covariance: pd.DataFrame,
    views: Mapping[str, float],
    confidences: Mapping[str, float] | None = None,
    tau: float = 0.05,
) -> pd.Series:
    """
    Black-Litterman posterior expected returns for absolute views [Black & Litterman 1992].

    With prior mean pi, covariance Sigma, view matrix P (one row per view),
    view vector q and view-uncertainty matrix Omega:

        mu_BL = pi + tau * Sigma * P' (P tau Sigma P' + Omega)^(-1) (q - P pi)

    Omega is diagonal, with entries tau * (P Sigma P')_kk / c_k, where c_k is
    a confidence in (0, 1]. This is a common heuristic, not a unique
    calibration. Higher confidence gives a smaller Omega entry and therefore
    more weight to the view.

    Notes
    -----
    The prior here is the supplied `prior_returns` (historical means in this
    project). Textbook Black-Litterman uses market-equilibrium returns
    implied by market-cap weights. That choice changes the results materially.
    """
    mu, sigma = _align(prior_returns, covariance)

    if tau <= 0:
        raise ValueError("tau must be positive.")
    if not views:
        return mu.rename("black_litterman_posterior")

    assets = list(mu.index)
    unknown = set(views) - set(assets)
    if unknown:
        raise ValueError(f"Views reference unknown assets: {sorted(unknown)}")

    confidences = dict(confidences or {})
    view_assets = list(views)

    stray = set(confidences) - set(views)
    if stray:
        raise ValueError(f"Confidence supplied without a view: {sorted(stray)}")

    for asset in view_assets:
        confidence = confidences.get(asset, 0.5)
        if not 0.0 < confidence <= 1.0:
            raise ValueError("Confidences must lie in (0, 1].")
        confidences[asset] = confidence

    p = np.zeros((len(view_assets), len(assets)))
    q = np.zeros(len(view_assets))
    for k, asset in enumerate(view_assets):
        p[k, assets.index(asset)] = 1.0
        q[k] = float(views[asset])

    s = sigma.to_numpy()
    pi = mu.to_numpy()

    tau_sigma = tau * s
    p_tau_sigma_pt = p @ tau_sigma @ p.T
    omega = np.diag(
        [p_tau_sigma_pt[k, k] / confidences[asset] for k, asset in enumerate(view_assets)]
    )

    middle = p_tau_sigma_pt + omega
    adjustment = tau_sigma @ p.T @ np.linalg.solve(middle, q - p @ pi)
    posterior = pi + adjustment

    return pd.Series(posterior, index=assets, name="black_litterman_posterior")


def black_litterman_weights(
    prior_returns: pd.Series,
    covariance: pd.DataFrame,
    views: Mapping[str, float],
    confidences: Mapping[str, float] | None = None,
    tau: float = 0.05,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
) -> pd.Series:
    """Max-Sharpe weights computed from Black-Litterman posterior returns."""
    posterior = black_litterman_posterior(
        prior_returns=prior_returns,
        covariance=covariance,
        views=views,
        confidences=confidences,
        tau=tau,
    )
    weights = max_sharpe(
        expected_returns=posterior,
        covariance=covariance,
        risk_free_rate=risk_free_rate,
        long_only=long_only,
    )
    return weights.rename("black_litterman")


# --------------------------------------------------------------------------
# Risk parity
# --------------------------------------------------------------------------

def risk_contributions(weights, covariance) -> np.ndarray:
    """
    Fractional risk contributions RC_i = w_i (Sigma w)_i / (w' Sigma w).

    The entries sum to 1. Each entry is asset i's share of portfolio variance.
    """
    w = np.asarray(weights, dtype=float)
    s = np.asarray(covariance, dtype=float)
    variance = float(w @ s @ w)
    if variance <= 1e-16:
        raise ValueError("Portfolio variance must be positive.")
    return w * (s @ w) / variance


def risk_parity(
    covariance: pd.DataFrame,
    long_only: bool = True,
) -> pd.Series:
    """
    Equal-risk-contribution (risk parity) weights [Maillard et al. 2010].

    Minimises the squared distance between each fractional risk contribution
    and 1/N, using SLSQP on the fully-invested simplex.
    """
    if covariance.empty:
        raise ValueError("Covariance matrix cannot be empty.")

    assets = list(covariance.index)
    s = covariance.loc[assets, assets].to_numpy(dtype=float)
    s = (s + s.T) / 2.0
    n = len(assets)
    target = np.full(n, 1.0 / n)

    def objective(w: np.ndarray) -> float:
        return float(np.sum((risk_contributions(w, s) - target) ** 2))

    weights = _optimise(objective=objective, n_assets=n, long_only=long_only)
    return pd.Series(weights, index=assets, name="risk_parity")
