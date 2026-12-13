from pathlib import Path
import pandas as pd
import yfinance as yf

DEFAULT_ASSETS = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "TCS.NS",
    "INFY.NS",
    "ITC.NS",
    "GOLDBEES.NS",
]
DEFAULT_BENCHMARK = "^NSEI"


def _fetch_clean_close(
    tickers: list[str], start: str, end: str
) -> pd.DataFrame:
  raw = yf.download(
      tickers, start=start, end=end, auto_adjust=True, progress=False
  )
  prices = (
      raw["Close"].copy()
      if isinstance(raw.columns, pd.MultiIndex)
      else raw[["Close"]].set_axis(tickers, axis=1)
  )
  prices.index = pd.to_datetime(prices.index).tz_localize(None)
  prices = prices[~prices.index.duplicated(keep="first")].sort_index()
  return prices.dropna(axis=1, how="all").ffill(limit=3).dropna()


def load_prices(
    prices_path: str = "data/prices_clean.csv",
    benchmark_path: str = "data/benchmark_clean.csv",
    assets: list[str] = DEFAULT_ASSETS,
    benchmark: str = DEFAULT_BENCHMARK,
    start_date: str = "2021-01-01",
    end_date: str = "2026-12-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
  p_file = Path(prices_path)
  b_file = Path(benchmark_path)

  if p_file.exists() and b_file.exists():
    prices = pd.read_csv(p_file, index_col=0, parse_dates=True)
    bench = pd.read_csv(b_file, index_col=0, parse_dates=True)
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    bench.index = pd.to_datetime(bench.index).tz_localize(None)
  else:
    prices = _fetch_clean_close(assets, start_date, end_date)
    bench = _fetch_clean_close([benchmark], start_date, end_date)
    p_file.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(p_file)
    bench.to_csv(b_file)

  bench = bench.reindex(prices.index).ffill().dropna()
  prices = prices.loc[bench.index]
  return prices, bench