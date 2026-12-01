import numpy as np
import pandas as pd
import pytest

from portfolio_optimisation.models import (
    OptimisationError,
    black_litterman_posterior,
    efficient_frontier,
    estimate_parameters,
    max_sharpe,
    min_variance,
    risk_contributions,
    risk_parity,
)


def sample_inputs():
    assets = ["A", "B", "C"]
    mu = pd.Series([0.08, 0.10, 0.06], index=assets)
    cov = pd.DataFrame(
        [
            [0.040, 0.010, 0.005],
            [0.010, 0.090, 0.012],
            [0.005, 0.012, 0.025],
        ],
        index=assets,
        columns=assets,
    )
    return mu, cov


def test_min_variance_is_fully_invested_and_long_only():
    mu, cov = sample_inputs()
    w = min_variance(mu, cov)

    assert np.isclose(w.sum(), 1.0)
    assert (w >= -1e-8).all()


def test_min_variance_beats_equal_weight_on_variance():
    mu, cov = sample_inputs()
    w = min_variance(mu, cov).to_numpy()
    eq = np.full(3, 1 / 3)
    s = cov.to_numpy()

    assert w @ s @ w <= eq @ s @ eq + 1e-10


def test_max_sharpe_beats_equal_weight_in_sample():
    mu, cov = sample_inputs()
    w = max_sharpe(mu, cov).to_numpy()
    eq = np.full(3, 1 / 3)
    s = cov.to_numpy()
    m = mu.to_numpy()

    def sharpe(x):
        return (x @ m) / np.sqrt(x @ s @ x)

    assert np.isclose(w.sum(), 1.0)
    assert sharpe(w) >= sharpe(eq) - 1e-6


def test_efficient_frontier_is_feasible_and_monotone_in_return():
    mu, cov = sample_inputs()
    frontier = efficient_frontier(mu, cov, points=9)

    assert len(frontier) >= 2
    assert {"return", "volatility", "sharpe"}.issubset(frontier.columns)
    assert np.allclose(frontier[["A", "B", "C"]].sum(axis=1), 1.0)

    ordered = frontier.sort_values("return")
    assert (np.diff(ordered["return"].to_numpy()) >= -1e-9).all()
    # Volatility is non-decreasing along the efficient part of the frontier.
    assert (np.diff(ordered["volatility"].to_numpy()) >= -1e-6).all()


def test_black_litterman_bullish_view_raises_posterior():
    mu, cov = sample_inputs()
    post = black_litterman_posterior(
        prior_returns=mu,
        covariance=cov,
        views={"A": 0.30},
        confidences={"A": 1.0},
    )
    assert post["A"] > mu["A"]
    # Assets without views move only through covariance links.
    assert set(post.index) == set(mu.index)


def test_black_litterman_no_views_returns_prior():
    mu, cov = sample_inputs()
    post = black_litterman_posterior(mu, cov, views={})
    pd.testing.assert_series_equal(post, mu, check_names=False)


def test_black_litterman_rejects_unknown_asset():
    mu, cov = sample_inputs()
    with pytest.raises(ValueError):
        black_litterman_posterior(mu, cov, views={"Z": 0.1})


def test_risk_parity_equalises_risk_contributions():
    _, cov = sample_inputs()
    w = risk_parity(cov)
    rc = risk_contributions(w.to_numpy(), cov.to_numpy())

    assert np.isclose(w.sum(), 1.0)
    assert np.max(np.abs(rc - 1 / 3)) < 1e-3


def test_risk_parity_on_diagonal_covariance_is_inverse_volatility():
    cov = pd.DataFrame(np.diag([0.04, 0.01]), index=["X", "Y"], columns=["X", "Y"])
    w = risk_parity(cov)

    # For a diagonal covariance, ERC weights are proportional to 1/sigma.
    expected = np.array([1 / 0.2, 1 / 0.1])
    expected /= expected.sum()
    assert np.allclose(w.to_numpy(), expected, atol=1e-4)


def test_shrinkage_returns_symmetric_positive_semidefinite_covariance():
    rng = np.random.default_rng(1)
    returns = pd.DataFrame(rng.normal(0, 0.01, size=(120, 5)), columns=list("ABCDE"))

    _, cov = estimate_parameters(returns, shrinkage=True)
    values = cov.to_numpy()

    assert np.allclose(values, values.T)
    assert np.linalg.eigvalsh(values).min() > -1e-12


def test_estimate_parameters_annualises_mean_and_variance():
    rng = np.random.default_rng(2)
    returns = pd.DataFrame(rng.normal(0.0004, 0.01, size=(500, 2)), columns=["A", "B"])

    mu, cov = estimate_parameters(returns, shrinkage=False)

    assert np.isclose(mu["A"], returns["A"].mean() * 252)
    assert np.isclose(cov.loc["A", "A"], returns["A"].var(ddof=1) * 252)
