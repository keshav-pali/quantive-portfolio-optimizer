from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.risk_metrics import portfolio_performance


def plot_efficient_frontier(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    frontier_df: pd.DataFrame,
    weights_dict: dict[str, np.ndarray],
    risk_free_rate: float = 0.06,
    output_path: str = "data/efficient_frontier.png",
) -> Path:
  """Plot Efficient Frontier along with individual assets and key portfolios."""
  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)

  asset_vols = np.sqrt(np.diag(cov_matrix.values))
  asset_rets = expected_returns.values

  fig, ax = plt.subplots(figsize=(10, 6))

  if not frontier_df.empty:
    ax.plot(
        frontier_df["volatility"] * 100,
        frontier_df["return"] * 100,
        color="#1f77b4",
        lw=2.5,
        label="Efficient Frontier",
    )

  ax.scatter(
      asset_vols * 100,
      asset_rets * 100,
      color="#7f7f7f",
      s=55,
      alpha=0.8,
      label="Individual Assets",
  )
  for asset, vol, ret in zip(expected_returns.index, asset_vols, asset_rets):
    ax.annotate(
        asset.replace(".NS", ""),
        (vol * 100, ret * 100),
        textcoords="offset points",
        xytext=(6, 4),
        fontsize=8,
    )

  markers = {
      "Equal-Weight": ("^", "#ff7f0e", 95),
      "Min-Variance": ("s", "#2ca02c", 95),
      "Max-Sharpe": ("*", "#d62728", 170),
  }

  for name, w in weights_dict.items():
    r, v, sr = portfolio_performance(
        w, expected_returns, cov_matrix, risk_free_rate=risk_free_rate
    )
    mk, col, sz = markers.get(name, ("o", "#9467bd", 90))
    ax.scatter(
        v * 100,
        r * 100,
        marker=mk,
        color=col,
        s=sz,
        edgecolors="black",
        linewidths=0.7,
        zorder=5,
        label=f"{name} (SR={sr:.2f})",
    )

  ax.set_title("Portfolio Optimization — Efficient Frontier")
  ax.set_xlabel("Annualized Volatility (%)")
  ax.set_ylabel("Annualized Return (%)")
  ax.legend(loc="best", fontsize=8.5)
  ax.grid(True, alpha=0.3)

  plt.tight_layout()
  plt.savefig(out, dpi=150)
  plt.close(fig)
  return out