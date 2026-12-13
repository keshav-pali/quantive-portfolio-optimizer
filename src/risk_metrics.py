import numpy as np
import pandas as pd

TRADING_DAYS = 252


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily simple percentage returns."""
    return prices.pct_change().dropna()


def estimate_expected_returns(
    returns: pd.DataFrame, trading_days: int = TRADING_DAYS
) -> pd.Series:
    """Estimate annualized expected returns."""
    return returns.mean() * trading_days


def estimate_covariance(
    returns: pd.DataFrame,
    method: str = "sample",
    span: int = 60,
    trading_days: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Estimate annualized covariance matrix (sample or EWMA)."""
    if method == "sample":
        return returns.cov() * trading_days
    if method == "ewma":
        ewm_cov = returns.ewm(span=span).cov()
        last_date = returns.index[-1]
        return ewm_cov.loc[last_date] * trading_days
    raise ValueError(f"Unsupported covariance method: {method}")


def portfolio_performance(
    weights: np.ndarray,
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.06,
) -> tuple[float, float, float]:
    """Return (annualized_return, annualized_volatility, sharpe_ratio)."""
    w = np.asarray(weights, dtype=float)
    port_ret = float(np.dot(w, expected_returns.values))
    port_vol = float(np.sqrt(np.dot(w.T, np.dot(cov_matrix.values, w))))
    sharpe = (port_ret - risk_free_rate) / port_vol if port_vol > 0 else 0.0
    return port_ret, port_vol, sharpe