"""Compare RL agent vs delta hedge across 1000 evaluation paths."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from envs.option_hedging_env import OptionHedgingEnv
from utils.gbm_simulator import simulate_gbm
from utils.black_scholes import bs_delta
from utils.metrics import pnl_stats, variance_levene_pvalue
from config import (S0, K, T_DAYS, R, SIGMA_TRAIN, TC_BPS, LAMBDA_VAR,
                    N_EVAL_PATHS, SEED, ALGO, MODEL_DIR, PLOT_DIR)

os.makedirs(PLOT_DIR, exist_ok=True)

from stable_baselines3 import SAC, DQN, PPO
algo_cls = {"SAC": SAC, "DQN": DQN, "PPO": PPO}[ALGO]
model = algo_cls.load(f"{MODEL_DIR}/best_model")

delta_df = pd.read_parquet("data/delta_hedge_results.parquet")
delta_pnl = delta_df["total_pnl"].values

# RL evaluation
env = OptionHedgingEnv(sigma=SIGMA_TRAIN, S0=S0, K=K, T_days=T_DAYS, r=R,
                       tc_bps=TC_BPS, lambda_var=LAMBDA_VAR,
                       n_paths_cache=N_EVAL_PATHS, seed=SEED + 10_000)

rl_pnl = []
sample_traces = []   # collect 5 episodes for plotting
for ep in range(N_EVAL_PATHS):
    obs, _ = env.reset()
    episode_pnl = 0.0
    hedge_trace, delta_trace = [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_pnl += info["step_pnl"]
        hedge_trace.append(env._hedge_ratio)
        S = float(env._path[env._t])
        delta_trace.append(bs_delta(S, K, env._tau(), R, SIGMA_TRAIN))
        done = terminated or truncated
    rl_pnl.append(episode_pnl)
    if ep < 5:
        sample_traces.append((hedge_trace, delta_trace))

rl_pnl = np.array(rl_pnl)
rl_stats = pnl_stats(rl_pnl)
dh_stats = pnl_stats(delta_pnl)
p_val = variance_levene_pvalue(rl_pnl, delta_pnl)

print("RL Agent:")
for k, v in rl_stats.items():
    print(f"  {k}: {v:.4f}")
print("Delta Hedge:")
for k, v in dh_stats.items():
    print(f"  {k}: {v:.4f}")
print(f"Levene p-value (variance equality): {p_val:.4f}")

# P&L distribution plot
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(rl_pnl, bins=60, alpha=0.6, label=f"RL Agent (std={rl_stats['std']:.3f})", density=True)
ax.hist(delta_pnl, bins=60, alpha=0.6, label=f"Delta Hedge (std={dh_stats['std']:.3f})", density=True)
ax.axvline(rl_stats["mean"], color="blue", linestyle="--")
ax.axvline(dh_stats["mean"], color="orange", linestyle="--")
ax.set_xlabel("Total P&L per Episode")
ax.set_ylabel("Density")
ax.set_title(f"P&L Distribution — RL vs Delta Hedge (Levene p={p_val:.3f})")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/pnl_distribution.png", dpi=150)

# Hedge ratio traces
fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True)
for i, (hedge, delta) in enumerate(sample_traces):
    axes[i].plot(hedge, label="RL hedge ratio", color="blue")
    axes[i].plot(delta, label="BS delta", color="orange", linestyle="--")
    axes[i].set_ylabel(f"Ep {i+1}")
    if i == 0:
        axes[i].legend()
    axes[i].grid(True, alpha=0.3)
axes[-1].set_xlabel("Time step (days)")
fig.suptitle("Hedge Ratio: RL Agent vs BS Delta")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/hedge_ratio_traces.png", dpi=150)
print(f"Saved: {PLOT_DIR}/pnl_distribution.png, {PLOT_DIR}/hedge_ratio_traces.png")
