import numpy as np
import pytest

from portfolio_optimisation.advanced import (
    almgren_chriss_cost,
    bootstrap_sharpe_ci,
    hrp_weights,
    rmt_denoised_covariance,
    square_root_impact,
)


def _returns(n=600, assets=8, seed=0):
    rng = np.random.default_rng(seed)
    factors = rng.normal(0, 0.01, (n, 2))
    loadings = rng.normal(0, 1, (2, assets))
    idio = rng.normal(0, 0.008, (n, assets))
    return factors @ loadings + idio


def test_hrp_weights_sum_to_one_and_positive():
    w = hrp_weights(_returns())
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()


def test_hrp_beats_equal_weight_variance_on_block_structure():
    rng = np.random.default_rng(1)
    n = 800
    calm = rng.normal(0, 0.005, (n, 3))
    wild = rng.normal(0, 0.03, (n, 3))
    X = np.hstack([calm, wild])
    w_hrp = hrp_weights(X)
    w_eq = np.full(6, 1 / 6)
    cov = np.cov(X, rowvar=False)
    assert w_hrp @ cov @ w_hrp < w_eq @ cov @ w_eq
    assert w_hrp[:3].sum() > w_hrp[3:].sum()


def test_rmt_denoising_preserves_diagonal_scale():
    X = _returns()
    cov = rmt_denoised_covariance(X)
    sample = np.cov(X, rowvar=False)
    assert np.diag(cov) == pytest.approx(np.diag(sample), rel=0.05)
    assert np.all(np.linalg.eigvalsh(cov) > -1e-10)


def test_square_root_impact_scaling():
    small = square_root_impact(1e5, 1e7, 0.02)
    big = square_root_impact(4e5, 1e7, 0.02)
    assert big == pytest.approx(2 * small, rel=1e-9)
    assert square_root_impact(0.0, 1e7, 0.02) == 0.0


def test_almgren_chriss_cost_positive_and_increasing():
    c1 = almgren_chriss_cost(1e5, 1e7, 0.02)
    c2 = almgren_chriss_cost(1e6, 1e7, 0.02)
    assert 0 < c1 < c2


def test_bootstrap_sharpe_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0005, 0.01, 750)
    out = bootstrap_sharpe_ci(r, n_boot=300, seed=0)
    assert out["ci_low"] < out["sharpe"] < out["ci_high"]
