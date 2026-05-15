"""Evaluate trained RL agent vs delta hedge across volatility regimes."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from envs.option_hedging_env import OptionHedgingEnv
from utils.gbm_simulator import simulate_gbm, simulate_heston
from utils.black_scholes import bs_price, bs_delta
from utils.metrics import pnl_stats
from config import (S0, K, T_DAYS, R, TC_BPS, LAMBDA_VAR, N_EVAL_PATHS,
                    SIGMA_LOW, SIGMA_MED, SIGMA_HIGH, SEED, ALGO, MODEL_DIR, PLOT_DIR)

os.makedirs(PLOT_DIR, exist_ok=True)

from stable_baselines3 import SAC, DQN, PPO
algo_cls = {"SAC": SAC, "DQN": DQN, "PPO": PPO}[ALGO]
model = algo_cls.load(f"{MODEL_DIR}/best_model")

REGIMES = {
    "Low Vol (10%)": {"sigma": SIGMA_LOW, "mode": "gbm"},
    "Med Vol (20%)": {"sigma": SIGMA_MED, "mode": "gbm"},
    "High Vol (40%)": {"sigma": SIGMA_HIGH, "mode": "gbm"},
    "Heston": {"sigma": SIGMA_MED, "mode": "heston"},
}

def delta_hedge_paths(paths, sigma):
    pnls = []
    for path in paths:
        pnl = 0.0
        hedge = 0.0
        for t in range(T_DAYS):
            S_t, S_next = float(path[t]), float(path[t + 1])
            tau_t = max((T_DAYS - t) / 252, 1e-6)
            tau_next = max((T_DAYS - t - 1) / 252, 1e-6)
            target = bs_delta(S_t, K, tau_t, R, sigma)
            tc = abs(target - hedge) * S_t * TC_BPS / 10_000
            hedge = target
            opt_pnl = -(bs_price(S_next, K, tau_next, R, sigma) -
                        bs_price(S_t, K, tau_t, R, sigma))
            pnl += opt_pnl + hedge * (S_next - S_t) - tc
        pnls.append(pnl)
    return np.array(pnls)


all_rl, all_dh, regime_labels = [], [], []

for name, cfg in REGIMES.items():
    sigma = cfg["sigma"]
    if cfg["mode"] == "gbm":
        paths = simulate_gbm(S0, R, sigma, T_DAYS, T_DAYS, N_EVAL_PATHS, seed=SEED + 20_000)
    else:
        paths = simulate_heston(S0, sigma**2, R, 2.0, sigma**2, 0.3, -0.7,
                                T_DAYS, T_DAYS, N_EVAL_PATHS, seed=SEED + 20_000)

    env = OptionHedgingEnv(sigma=sigma, S0=S0, K=K, T_days=T_DAYS, r=R,
                           tc_bps=TC_BPS, lambda_var=LAMBDA_VAR,
                           n_paths_cache=N_EVAL_PATHS, seed=SEED + 20_000)
    env._paths = paths

    rl_pnl = []
    for ep in range(N_EVAL_PATHS):
        obs, _ = env.reset()
        ep_pnl = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            ep_pnl += info["step_pnl"]
            done = terminated or truncated
        rl_pnl.append(ep_pnl)

    dh_pnl = delta_hedge_paths(paths, sigma)

    all_rl.append(np.array(rl_pnl))
    all_dh.append(dh_pnl)
    regime_labels.append(name)

    rl_s = pnl_stats(np.array(rl_pnl))
    dh_s = pnl_stats(dh_pnl)
    print(f"\n{name}: RL mean={rl_s['mean']:.3f} std={rl_s['std']:.3f} | DH mean={dh_s['mean']:.3f} std={dh_s['std']:.3f}")

fig, axes = plt.subplots(1, len(REGIMES), figsize=(16, 5), sharey=True)
for i, (label, rl, dh) in enumerate(zip(regime_labels, all_rl, all_dh)):
    axes[i].boxplot([rl, dh], labels=["RL", "Delta\nHedge"], patch_artist=True,
                    boxprops=dict(facecolor="lightblue"))
    axes[i].set_title(label)
    axes[i].grid(True, alpha=0.3)
axes[0].set_ylabel("Total P&L per Episode")
fig.suptitle("P&L by Volatility Regime: RL vs Delta Hedge")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/regime_pnl_comparison.png", dpi=150)
print(f"Saved: {PLOT_DIR}/regime_pnl_comparison.png")
