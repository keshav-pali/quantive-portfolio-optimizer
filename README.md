# Quantive Portfolio Optimizer

Quantitative portfolio construction, risk modeling, and walk-forward backtesting engine built with Python, NumPy, Pandas, SciPy, and Matplotlib.

## Overview
- **Asset Universe:** Liquid Indian equities (`RELIANCE.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `INFY.NS`, `ITC.NS`, `TCS.NS`) + Gold ETF hedge (`GOLDBEES.NS`), benchmarked against `^NSEI` (NIFTY 50).
- **Optimization Methods:** Long-only Markowitz Mean-Variance optimization (`scipy.optimize.SLSQP`) for **Minimum Variance** and **Maximum Sharpe Ratio** portfolios, with position caps (`max_weight = 0.35`) and Efficient Frontier generation.
- **Risk & Backtesting:** Out-of-sample walk-forward periodic rebalancing (`252`-day lookback, `21`-day rebalance, `10 bps` turnover cost), comparing **Sample** vs. **EWMA** covariance alongside **Max Drawdown**, **95% VaR**, and **95% CVaR**.

## Project Structure
```text
quantive-portfolio-optimizer/
├── data/
│   ├── prices_clean.csv
│   ├── benchmark_clean.csv
│   └── efficient_frontier.png
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── risk_metrics.py
│   ├── optimizer.py
│   ├── plots.py
│   └── backtest.py
├── main.py
└── requirements.txt