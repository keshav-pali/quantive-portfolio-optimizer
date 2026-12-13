import numpy as np
import pandas as pd

from src.backtest import (
    run_walk_forward_backtest,
    run_weight_sensitivity,
    summarize_return_series,
)
from src.data_loader import load_prices
from src.optimizer import (
    generate_efficient_frontier,
    optimize_max_sharpe,
    optimize_min_variance,
)
from src.plots import plot_efficient_frontier
from src.risk_metrics import (
    compute_returns,
    estimate_covariance,
    estimate_expected_returns,
    portfolio_performance,
)


def _format_summary_table(df: pd.DataFrame) -> str:
  formatted = df.copy()
  pct_cols = [
      "Ann_Return",
      "Ann_Vol",
      "Max_DD",
      "VaR95_1D",
      "CVaR95_1D",
      "Excess_Ret_vs_Bench",
  ]
  for col in pct_cols:
    if col in formatted.columns:
      formatted[col] = formatted[col].map(
          lambda x: f"{x:.2%}" if pd.notna(x) else "—"
      )
  if "Sharpe" in formatted.columns:
    formatted["Sharpe"] = formatted["Sharpe"].map(lambda x: f"{x:.2f}")
  return formatted.to_string()


def main() -> None:
  prices, bench = load_prices()
  returns = compute_returns(prices)
  bench_ret = bench.pct_change().dropna().iloc[:, 0]

  mu = estimate_expected_returns(returns)
  cov_sample = estimate_covariance(returns, method="sample")

  n = len(prices.columns)
  w_eq = np.repeat(1.0 / n, n)
  w_min_var = optimize_min_variance(cov_sample, max_weight=0.35)
  w_max_sr = optimize_max_sharpe(
      mu, cov_sample, risk_free_rate=0.06, max_weight=0.35
  )

  print("=== In-Sample Portfolio Snapshot (max_weight = 35%) ===")
  for label, weights in [
      ("Equal-Weight", w_eq),
      ("Min-Variance", w_min_var),
      ("Max-Sharpe", w_max_sr),
  ]:
    ret, vol, sharpe = portfolio_performance(
        weights, mu, cov_sample, risk_free_rate=0.06
    )
    alloc = ", ".join(
        f"{asset}: {wt:.1%}" for asset, wt in zip(prices.columns, weights)
    )
    print(f"\n[{label}] Return: {ret:.2%} | Vol: {vol:.2%} | Sharpe: {sharpe:.2f}")
    print(f"Weights: {alloc}")

  frontier = generate_efficient_frontier(
      mu, cov_sample, n_points=30, max_weight=0.35
  )
  plot_path = plot_efficient_frontier(
      mu,
      cov_sample,
      frontier,
      {
          "Equal-Weight": w_eq,
          "Min-Variance": w_min_var,
          "Max-Sharpe": w_max_sr,
      },
  )
  print(f"\nEfficient Frontier saved to: {plot_path}")

  # Out-of-sample walk-forward backtests (252-day lookback, 21-day rebalance, 10 bps cost)
  bt_eq = run_walk_forward_backtest(
      returns, strategy="equal_weight", cov_method="sample"
  )
  bt_mv_sample = run_walk_forward_backtest(
      returns, strategy="min_variance", cov_method="sample", max_weight=0.35
  )
  bt_sr_sample = run_walk_forward_backtest(
      returns, strategy="max_sharpe", cov_method="sample", max_weight=0.35
  )
  bt_sr_ewma = run_walk_forward_backtest(
      returns, strategy="max_sharpe", cov_method="ewma", max_weight=0.35
  )
  bt_bench = bench_ret.reindex(bt_sr_sample.index).dropna()

  summary_rows = {
      "Equal-Weight (OOS)": summarize_return_series(bt_eq, bt_bench),
      "Min-Var Sample (OOS)": summarize_return_series(bt_mv_sample, bt_bench),
      "Max-Sharpe Sample (OOS)": summarize_return_series(bt_sr_sample, bt_bench),
      "Max-Sharpe EWMA (OOS)": summarize_return_series(bt_sr_ewma, bt_bench),
      "Benchmark ^NSEI (OOS)": summarize_return_series(bt_bench, bt_bench),
  }

  print(
      "\n=== Out-of-Sample Backtest (1-Day 95% VaR/CVaR, 10 bps Cost, vs ^NSEI) ==="
  )
  print(_format_summary_table(pd.DataFrame(summary_rows).T))

  sens_df = run_weight_sensitivity(
      returns=returns,
      benchmark_rets=bt_bench,
      caps=(0.25, 0.35, 0.50),
      cov_method="ewma",
  )
  print("\n=== Sensitivity Analysis: Max-Sharpe EWMA Across Weight Caps ===")
  print(_format_summary_table(sens_df))


if __name__ == "__main__":
  main()