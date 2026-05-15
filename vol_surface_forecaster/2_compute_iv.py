"""Invert Black-Scholes to compute implied volatility for each option."""
import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from utils.iv_solver import compute_iv
from config import R, IV_TOL, IV_MAX_ITER, RAW_CHAINS_DIR

chain_files = sorted(glob.glob(f"{RAW_CHAINS_DIR}/*.parquet"))
if not chain_files:
    raise FileNotFoundError(f"No parquet files in {RAW_CHAINS_DIR}. Run 1_fetch_options.py first.")

for path in chain_files:
    df = pd.read_parquet(path)
    if "implied_vol" in df.columns:
        print(f"  [SKIP] {path}: already has IV.")
        continue

    ivs = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=os.path.basename(path), leave=False):
        iv = compute_iv(
            S=float(row["S0"]),
            K=float(row["strike"]),
            T=float(row["tau"]),
            r=R,
            market_price=float(row["mid_price"]),
            option_type=str(row.get("option_type", "call")),
            tol=IV_TOL,
            max_iter=IV_MAX_ITER,
        )
        ivs.append(iv)

    df["implied_vol"] = ivs
    n_total = len(df)
    n_failed = df["implied_vol"].isna().sum()

    df_out = df.dropna(subset=["implied_vol"])
    out_path = path.replace(".parquet", "_iv.parquet")
    df_out.to_parquet(out_path, index=False)
    print(f"  {os.path.basename(path)}: {n_total - n_failed}/{n_total} IVs computed "
          f"(median={df_out['implied_vol'].median():.3f}, "
          f"range=[{df_out['implied_vol'].min():.3f}, {df_out['implied_vol'].max():.3f}]) → {out_path}")

print("Done.")
