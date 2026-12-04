"""Load multi-asset ETF returns (yfinance) with local cache."""

from __future__ import annotations

import pandas as pd

from config import ASSETS, DATA_CACHE


def load_asset_returns(start: str = "2015-01-01", force: bool = False) -> pd.DataFrame:
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache = DATA_CACHE / "asset_monthly.parquet"
    if cache.exists() and not force:
        df = pd.read_parquet(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df

    import yfinance as yf

    tickers = list(ASSETS.values())
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame()
    monthly = raw.resample("ME").last().pct_change().dropna(how="all")
    monthly.columns = [c if isinstance(c, str) else c for c in monthly.columns]
    # Map ticker → asset name
    inv = {v: k for k, v in ASSETS.items()}
    monthly = monthly.rename(columns=inv)
    # Keep only known assets
    monthly = monthly[[c for c in ASSETS if c in monthly.columns]].dropna()
    out = monthly.reset_index().rename(columns={"Date": "date", "index": "date"})
    if "date" not in out.columns:
        out = out.rename(columns={out.columns[0]: "date"})
    out.to_parquet(cache, index=False)
    (DATA_CACHE / "SOURCE.txt").write_text(
        f"yfinance ETFs {ASSETS}\nstart={start}\nn_months={len(out)}\n",
        encoding="utf-8",
    )
    return out
