"""Simulate textbook Black-Scholes delta hedge on eval paths."""
import os
import numpy as np
import pandas as pd
from utils.black_scholes import bs_price, bs_delta
from utils.gbm_simulator import simulate_gbm
from config import (S0, K, T_DAYS, R, SIGMA_TRAIN, TC_BPS, N_EVAL_PATHS, SEED)

os.makedirs("data", exist_ok=True)

paths = simulate_gbm(S0=S0, mu=R, sigma=SIGMA_TRAIN, T_days=T_DAYS,
                     steps=T_DAYS, n_paths=N_EVAL_PATHS, seed=SEED + 10_000)

results = []
for path in paths:
    pnl_steps = []
    tc_steps = []
    hedge_ratio = 0.0

    for t in range(T_DAYS):
        S_t = float(path[t])
        tau_t = max((T_DAYS - t) / 252, 1e-6)
        opt_t = bs_price(S_t, K, tau_t, R, SIGMA_TRAIN)

        target = bs_delta(S_t, K, tau_t, R, SIGMA_TRAIN)
        delta_change = target - hedge_ratio
        tc = abs(delta_change) * S_t * TC_BPS / 10_000
        hedge_ratio = target

        S_next = float(path[t + 1])
        tau_next = max((T_DAYS - t - 1) / 252, 1e-6)
        opt_next = bs_price(S_next, K, tau_next, R, SIGMA_TRAIN)

        option_pnl = -(opt_next - opt_t)
        hedge_pnl = hedge_ratio * (S_next - S_t)
        step_pnl = option_pnl + hedge_pnl - tc
        pnl_steps.append(step_pnl)
        tc_steps.append(tc)

    results.append({
        "total_pnl": sum(pnl_steps),
        "total_tc": sum(tc_steps),
        "pnl_std": float(np.std(pnl_steps)),
    })

df = pd.DataFrame(results)
df.to_parquet("data/delta_hedge_results.parquet", index=False)

print(f"Delta hedge over {N_EVAL_PATHS} paths:")
print(f"  Mean P&L : {df['total_pnl'].mean():.4f}")
print(f"  Std  P&L : {df['total_pnl'].std():.4f}")
print(f"  Mean TC  : {df['total_tc'].mean():.4f}")
print("Saved: data/delta_hedge_results.parquet")
