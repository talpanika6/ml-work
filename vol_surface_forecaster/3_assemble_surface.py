"""Assemble per-day IV surfaces on a uniform grid and stack into surfaces.npy."""
import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from utils.surface_grid import assemble_surface
from config import (N_STRIKE_NODES, MONEYNESS_MIN, MONEYNESS_MAX,
                    TAU_GRID_DAYS, SURFACES_DIR, RAW_CHAINS_DIR)

os.makedirs(SURFACES_DIR, exist_ok=True)

moneyness_grid = np.linspace(MONEYNESS_MIN, MONEYNESS_MAX, N_STRIKE_NODES)
tau_grid = np.array(TAU_GRID_DAYS) / 365.0

iv_files = sorted(glob.glob(f"{RAW_CHAINS_DIR}/*_iv.parquet"))
if not iv_files:
    raise FileNotFoundError("No IV parquets found. Run 2_compute_iv.py first.")

surfaces, dates = [], []
for path in tqdm(iv_files, desc="Assembling surfaces"):
    df = pd.read_parquet(path)
    surface = assemble_surface(df, moneyness_grid, tau_grid)
    nan_frac = np.isnan(surface).mean()
    if nan_frac > 0.5:
        print(f"  [SKIP] {os.path.basename(path)}: {nan_frac:.0%} NaN.")
        continue
    surfaces.append(surface)
    date_str = os.path.basename(path).split("_")[0]
    dates.append(date_str)

if not surfaces:
    raise RuntimeError("No valid surfaces assembled. Check IV computation.")

surfaces_arr = np.stack(surfaces, axis=0)   # (N_DAYS, N_STRIKE_NODES, N_EXPIRY_NODES)
dates_arr = np.array(dates)

np.save(f"{SURFACES_DIR}/surfaces.npy", surfaces_arr)
np.save(f"{SURFACES_DIR}/surface_dates.npy", dates_arr)

print(f"\nAssembled: {surfaces_arr.shape} surfaces")
print(f"  Mean IV  : {np.nanmean(surfaces_arr):.3f}")
print(f"  Min / Max: {np.nanmin(surfaces_arr):.3f} / {np.nanmax(surfaces_arr):.3f}")
print(f"  NaN frac : {np.isnan(surfaces_arr).mean():.2%}")
print(f"Saved: {SURFACES_DIR}/surfaces.npy, {SURFACES_DIR}/surface_dates.npy")
