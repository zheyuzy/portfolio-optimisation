# Portfolio Optimisation

Python implementations of:

- Mean-variance optimisation: minimum variance, maximum Sharpe, efficient frontier
- Black-Litterman posterior returns and portfolio weights (absolute views)
- Risk parity (equal risk contributions)
- Ledoit-Wolf covariance shrinkage (optional)
- Walk-forward out-of-sample backtesting against an equal-weight benchmark
- Transaction-cost modelling and benchmark-relative statistics
- Unit tests

## Disclaimer

This is educational software, not investment advice. Backtest results are
historical and in-sample results are optimistic. Yahoo Finance data can contain
errors, revisions and survivorship bias, and it is not point-in-time.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## Robust allocation and real costs

`portfolio_optimisation/advanced.py` adds what separates a classroom optimiser from a usable one:

- **HRP (López de Prado, 2016)** — hierarchical risk parity: clusters assets by correlation and allocates by inverse cluster variance, avoiding the error-maximising matrix inversion of Markowitz.
- **RMT denoising** (Laloux et al., 2000; Marchenko-Pastur) — replaces noise eigenvalues of the correlation matrix with their average before optimising.
- **Almgren-Chriss / square-root impact costs** — trade cost grows with √(size/ADV), so rebalances are charged what a desk would actually pay.
- **Block-bootstrap Sharpe confidence intervals** — point estimates without intervals are marketing.

## BTC sidekick (Deribit)

`btc_sidekick/crypto_portfolio.py` runs the same walk-forward comparison on a crypto basket (BTC/ETH/SOL from Deribit perp data): HRP vs equal weight vs RMT-denoised minimum variance, rebalanced monthly, with Almgren-Chriss square-root impact costs scaled to crypto ADV and bootstrap Sharpe intervals. Crypto's fat tails and 24/7 trading are exactly where naive Markowitz breaks first.
