"""Compute features for each ticker and save enriched parquets."""
import os
import numpy as np
import pandas as pd
from utils.features import compute_features
from config import TICKERS, BENCHMARK

os.makedirs("data", exist_ok=True)

vix_path = "data/VIX.parquet"
vix = pd.read_parquet(vix_path)["Close"] if os.path.exists(vix_path) else None

for ticker in TICKERS + [BENCHMARK]:
    raw_path = f"data/{ticker}.parquet"
    if not os.path.exists(raw_path):
        print(f"  [SKIP] {ticker}: raw parquet not found.")
        continue

    df = pd.read_parquet(raw_path)
    feat = compute_features(df, vix=vix)

    out_path = f"data/{ticker}_features.parquet"
    feat.to_parquet(out_path)
    print(f"  {ticker}: {len(feat)} rows, {feat.shape[1]} columns → {out_path}")

print("Done.")
