import numpy as np
import pandas as pd

from btc_sidekick.crypto_portfolio import crypto_returns, walk_forward_crypto


def _prices(days=700, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=days, freq="D", tz="UTC")
    frames = {}
    for name, vol in (("BTC", 0.03), ("ETH", 0.035), ("SOL", 0.05)):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0005, vol, days)))
        frames[name] = pd.DataFrame({"timestamp": dates, "close": close})
    return frames


def test_crypto_returns_alignment():
    rets = crypto_returns(_prices())
    assert list(rets.columns) == ["BTC", "ETH", "SOL"]
    assert len(rets) == 699


def test_walk_forward_crypto_results():
    rets = crypto_returns(_prices(seed=1))
    out = walk_forward_crypto(rets, train_window=180, rebalance=30, adv=np.array([5e8, 3e8, 1e8]))
    assert set(out) == {"hrp", "equal_weight", "min_variance"}
    for res in out.values():
        assert np.isfinite(res["sharpe"])
        assert res["cost_drag"] >= 0
