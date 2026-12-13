import numpy as np
import pandas as pd

from src.optimizer import optimize_max_sharpe, optimize_min_variance
from src.risk_metrics import (
    TRADING_DAYS,
    estimate_covariance,
    estimate_expected_returns,
)


def compute_var_cvar(
    daily_returns: pd.Series, confidence: float = 0.95
) -> tuple[float, float]:
  """Compute 1-day historical VaR and CVaR (positive loss %) at `confidence`.

  Methodology:
    - Horizon: 1 trading day (empirical daily return distribution)
    - Confidence level: `confidence` (default 0.95 -> left tail quantile at 5%)
    - VaR_95: max(0, -quantile_0.05(r))
    - CVaR_95 (Expected Shortfall): max(0, -mean(r[r <= quantile_0.05(r)]))
  """
  r = daily_returns.dropna().to_numpy(dtype=float)
  if r.size == 0:
    return 0.0, 0.0
  tail_prob = (1.0 - confidence) * 100.0
  cutoff = float(np.percentile(r, tail_prob))
  var_loss = max(0.0, -cutoff)
  tail_losses = r[r <= cutoff]
  cvar_loss = (
      max(0.0, -float(np.mean(tail_losses))) if tail_losses.size > 0 else var_loss
  )
  return var_loss, cvar_loss


def max_drawdown(daily_returns: pd.Series) -> float:
  """Compute maximum peak-to-trough drawdown from daily returns."""
  clean_r = daily_returns.fillna(0.0).to_numpy(dtype=float)
  if clean_r.size == 0:
    return 0.0
  wealth = np.cumprod(1.0 + clean_r)
  running_peak = np.maximum.accumulate(wealth)
  drawdowns = (wealth - running_peak) / running_peak
  return float(abs(np.min(drawdowns)))


def _assert_strict_temporal_split(
    train_index: pd.DatetimeIndex, test_index: pd.DatetimeIndex
) -> None:
  """Verify zero overlap and strict ordering: max(train) < min(test)."""
  if len(train_index) == 0 or len(test_index) == 0:
    raise ValueError("Train and test windows must be non-empty.")
  if train_index.max() >= test_index.min():
    raise RuntimeError(
        f"Look-ahead leak detected: train max {train_index.max()} >= test min"
        f" {test_index.min()}"
    )


def run_walk_forward_backtest(
    returns: pd.DataFrame,
    strategy: str = "max_sharpe",
    cov_method: str = "sample",
    lookback: int = 252,
    rebalance_every: int = 21,
    risk_free_rate: float = 0.06,
    max_weight: float = 0.35,
    cost_bps: float = 10.0,
    ewma_span: int = 60,
) -> pd.Series:
  """Strict out-of-sample walk-forward backtest with periodic rebalancing.

  At each rebalance index `t` (step `rebalance_every`):
    1. Estimate expected returns & covariance strictly on `returns.iloc[t - lookback : t]`.
    2. Solve optimizer for `target_w` using only those historical estimates.
    3. Apply `target_w` to subsequent testing slice `returns.iloc[t : t + rebalance_every]`.
    4. Repeat at next rebalance date with updated historical window.
  """
  n_obs, n_assets = returns.shape
  if n_obs <= lookback:
    raise ValueError(
        f"Need n_obs ({n_obs}) > lookback ({lookback}) for out-of-sample test."
    )

  current_w = np.repeat(1.0 / n_assets, n_assets)
  cost_rate = cost_bps / 10000.0
  oos_chunks: list[pd.Series] = []

  for t in range(lookback, n_obs, rebalance_every):
    train_slice = returns.iloc[t - lookback : t]
    test_slice = returns.iloc[t : min(t + rebalance_every, n_obs)]
    _assert_strict_temporal_split(train_slice.index, test_slice.index)

    # Step 1: Historical estimation only
    mu_hist = estimate_expected_returns(train_slice)
    cov_hist = estimate_covariance(
        train_slice, method=cov_method, span=ewma_span
    )

    # Step 2: Optimizer generates weights from historical estimates
    if strategy == "equal_weight":
      target_w = np.repeat(1.0 / n_assets, n_assets)
    elif strategy == "min_variance":
      target_w = optimize_min_variance(cov_hist, max_weight=max_weight)
    elif strategy == "max_sharpe":
      target_w = optimize_max_sharpe(
          mu_hist,
          cov_hist,
          risk_free_rate=risk_free_rate,
          max_weight=max_weight,
      )
    else:
      raise ValueError(f"Unsupported strategy: {strategy}")

    target_w = np.asarray(target_w, dtype=float)
    target_w = target_w / np.sum(target_w)

    # Step 3: Apply target weights only on subsequent testing period
    period_rets = []
    w_active = target_w.copy()
    for step_idx in range(len(test_slice)):
      day_vec = test_slice.iloc[step_idx].to_numpy(dtype=float)
      tx_cost = (
          float(np.sum(np.abs(w_active - current_w))) * cost_rate
          if step_idx == 0
          else 0.0
      )
      port_day_ret = float(np.dot(w_active, day_vec)) - tx_cost
      period_rets.append(port_day_ret)

      # Intra-period drift (without look-ahead)
      drifted = w_active * (1.0 + day_vec)
      drifted_sum = float(np.sum(drifted))
      if drifted_sum > 0:
        w_active = drifted / drifted_sum

    current_w = w_active
    oos_chunks.append(
        pd.Series(period_rets, index=test_slice.index, name=strategy)
    )

  full_oos = pd.concat(oos_chunks)
  full_oos.name = strategy
  return full_oos


def summarize_return_series(
    daily_rets: pd.Series,
    benchmark_rets: pd.Series | None = None,
    risk_free_rate: float = 0.06,
    confidence: float = 0.95,
) -> dict[str, float]:
  """Summarize OOS performance, 1-day VaR/CVaR, Max DD, and benchmark spread."""
  ann_ret = float(daily_rets.mean() * TRADING_DAYS)
  ann_vol = float(daily_rets.std() * np.sqrt(TRADING_DAYS))
  sharpe = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0
  mdd = max_drawdown(daily_rets)
  var_1d, cvar_1d = compute_var_cvar(daily_rets, confidence=confidence)

  out = {
      "Ann_Return": ann_ret,
      "Ann_Vol": ann_vol,
      "Sharpe": sharpe,
      "Max_DD": mdd,
      "VaR95_1D": var_1d,
      "CVaR95_1D": cvar_1d,
  }

  if benchmark_rets is not None:
    aligned_b = benchmark_rets.reindex(daily_rets.index).dropna()
    aligned_p = daily_rets.reindex(aligned_b.index)
    bench_ann_ret = float(aligned_b.mean() * TRADING_DAYS)
    out["Excess_Ret_vs_Bench"] = ann_ret - bench_ann_ret

  return out


def run_weight_sensitivity(
    returns: pd.DataFrame,
    benchmark_rets: pd.Series,
    caps: tuple[float, ...] = (0.25, 0.35, 0.50),
    cov_method: str = "ewma",
    lookback: int = 252,
    rebalance_every: int = 21,
    risk_free_rate: float = 0.06,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
  """Compare Max-Sharpe OOS metrics across position weight caps."""
  rows = {}
  for cap in caps:
    series = run_walk_forward_backtest(
        returns=returns,
        strategy="max_sharpe",
        cov_method=cov_method,
        lookback=lookback,
        rebalance_every=rebalance_every,
        risk_free_rate=risk_free_rate,
        max_weight=cap,
        cost_bps=cost_bps,
    )
    rows[f"Max_Weight_{int(cap * 100)}%"] = summarize_return_series(
        series, benchmark_rets=benchmark_rets, risk_free_rate=risk_free_rate
    )
  return pd.DataFrame(rows).T