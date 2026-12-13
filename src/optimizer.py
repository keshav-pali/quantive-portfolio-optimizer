import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.risk_metrics import portfolio_performance


def _weight_bounds(n_assets: int, max_weight: float = 1.0):
    return tuple((0.0, max_weight) for _ in range(n_assets))


def _sum_to_one_constraint():
    return {"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}


def optimize_min_variance(
    cov_matrix: pd.DataFrame, max_weight: float = 1.0
) -> np.ndarray:
    """Find long-only portfolio weights that minimize annualized volatility."""
    n = cov_matrix.shape[0]
    init_w = np.repeat(1.0 / n, n)

    res = minimize(
        lambda w: float(np.sqrt(np.dot(w.T, np.dot(cov_matrix.values, w)))),
        x0=init_w,
        method="SLSQP",
        bounds=_weight_bounds(n, max_weight),
        constraints=[_sum_to_one_constraint()],
    )
    if not res.success:
        raise RuntimeError(f"Min-variance optimization failed: {res.message}")
    return res.x / np.sum(res.x)


def optimize_max_sharpe(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.06,
    max_weight: float = 1.0,
) -> np.ndarray:
    """Find long-only portfolio weights that maximize Sharpe ratio."""
    n = len(expected_returns)
    init_w = np.repeat(1.0 / n, n)

    def neg_sharpe(w: np.ndarray) -> float:
        _, vol, sr = portfolio_performance(
            w, expected_returns, cov_matrix, risk_free_rate=risk_free_rate
        )
        return -sr if vol > 1e-12 else 1e6

    res = minimize(
        neg_sharpe,
        x0=init_w,
        method="SLSQP",
        bounds=_weight_bounds(n, max_weight),
        constraints=[_sum_to_one_constraint()],
    )
    if not res.success:
        raise RuntimeError(f"Max-Sharpe optimization failed: {res.message}")
    return res.x / np.sum(res.x)


def generate_efficient_frontier(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    n_points: int = 30,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """Compute minimum-volatility portfolios across target return levels."""
    n = len(expected_returns)
    init_w = np.repeat(1.0 / n, n)
    targets = np.linspace(
        float(expected_returns.min()), float(expected_returns.max()), n_points
    )
    rows = []

    for target in targets:
        cons = [
            _sum_to_one_constraint(),
            {
                "type": "eq",
                "fun": lambda w, t=target: float(np.dot(w, expected_returns.values)) - t,
            },
        ]
        res = minimize(
            lambda w: float(np.sqrt(np.dot(w.T, np.dot(cov_matrix.values, w)))),
            x0=init_w,
            method="SLSQP",
            bounds=_weight_bounds(n, max_weight),
            constraints=cons,
        )
        if res.success:
            w = res.x / np.sum(res.x)
            vol = float(np.sqrt(np.dot(w.T, np.dot(cov_matrix.values, w))))
            rows.append({"return": float(target), "volatility": vol})

    return pd.DataFrame(rows)
    