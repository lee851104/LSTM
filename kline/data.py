"""下載並快取日 K 資料（yfinance，已還原權值）。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

# 美股：S&P 500 中 2005 年前就上市的大型股，涵蓋各產業（注意：用今天還活著的公司 → 有倖存者偏差）
US_TICKERS = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "BRK-B", "JPM", "JNJ", "V", "PG", "UNH", "HD",
    "MA", "XOM", "CVX", "LLY", "MRK", "ABBV", "PEP", "KO", "COST", "WMT", "BAC", "AVGO", "ADBE",
    "CRM", "CSCO", "ORCL", "INTC", "AMD", "QCOM", "TXN", "IBM", "AMAT", "MU", "NFLX", "DIS",
    "CMCSA", "T", "VZ", "NKE", "MCD", "SBUX", "LOW", "TGT", "BKNG", "TJX", "PFE", "TMO", "ABT",
    "DHR", "BMY", "AMGN", "GILD", "MDT", "CVS", "CI", "ELV", "ISRG", "SYK", "WFC", "C", "GS",
    "MS", "AXP", "SCHW", "BLK", "USB", "PNC", "COF", "AIG", "CB", "MET", "CAT", "DE",
    "BA", "HON", "GE", "MMM", "UPS", "FDX", "LMT", "RTX", "GD", "NOC", "UNP", "CSX", "EMR",
    "ITW", "ETN", "COP", "SLB", "EOG", "OXY", "PSX", "VLO", "NEE", "DUK", "SO", "D", "AEP",
    "LIN", "APD", "SHW", "ECL", "NEM", "FCX", "DOW", "MO", "CL", "KMB", "GIS", "MDLZ", "EL",
    "AMT", "PLD", "SPG", "EQIX", "ADP", "PAYX", "INTU", "ADI", "KLAC", "LRCX", "EBAY", "F",
]
MARKET_TICKERS = {"us": ["SPY", "^VIX"], "tw": ["0050.TW"]}

# 台股權值股（可自行改）
DEFAULT_TICKERS = [
    "2330.TW", "2317.TW", "2454.TW", "2308.TW", "2382.TW", "2412.TW", "2881.TW",
    "2882.TW", "2891.TW", "2886.TW", "1301.TW", "1303.TW", "2002.TW", "1216.TW",
    "2303.TW", "3711.TW", "2884.TW", "2892.TW", "2357.TW", "2603.TW",
]


def _clean(df: pd.DataFrame, need_volume: bool = True) -> pd.DataFrame:
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0)]
    if need_volume:
        df = df[df["Volume"] > 0]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df[~df.index.duplicated()].sort_index()


def load_one(ticker: str, start: str, cache_dir: Path, refresh: bool = False,
             need_volume: bool = True) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{ticker}.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        df = yf.download(ticker, start=start, auto_adjust=True, progress=False,
                         multi_level_index=False)
        if df.empty:
            raise RuntimeError(f"{ticker} 下載不到資料")
        df.to_csv(path)
    return _clean(df, need_volume)


def load_universe(tickers: list[str], start: str, cache_dir: Path,
                  refresh: bool = False) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        try:
            out[t] = load_one(t, start, cache_dir, refresh)
        except Exception as e:  # 單一檔失敗不影響整體
            print(f"[warn] {t}: {e}")
    return out
