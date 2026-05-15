"""Download OHLCV data from yfinance and save as parquet."""
import os
import numpy as np
import pandas as pd
import yfinance as yf
from config import TICKERS, BENCHMARK, START_DATE, END_DATE

os.makedirs("data", exist_ok=True)

all_tickers = TICKERS + [BENCHMARK, "^VIX"]

print(f"Downloading {len(all_tickers)} tickers from {START_DATE} to {END_DATE}...")
raw = yf.download(all_tickers, start=START_DATE, end=END_DATE,
                  auto_adjust=True, progress=True)

for ticker in all_tickers:
    try:
        df = raw.xs(ticker, axis=1, level=1).copy()
    except KeyError:
        print(f"  [WARN] {ticker}: not found in download result, skipping.")
        continue

    if df["Close"].isna().all():
        print(f"  [WARN] {ticker}: all-NaN close prices, skipping.")
        continue

    # Forward-fill gaps of up to 3 days (holidays / trading halts)
    df = df.ffill(limit=3)

    nan_frac = df["Close"].isna().mean()
    if nan_frac > 0.05:
        print(f"  [WARN] {ticker}: {nan_frac:.1%} NaN after ffill.")

    out_path = f"data/{ticker.replace('^', '')}.parquet"
    df.to_parquet(out_path)
    print(f"  {ticker}: {len(df)} rows → {out_path}")

print("Done.")
