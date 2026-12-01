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
