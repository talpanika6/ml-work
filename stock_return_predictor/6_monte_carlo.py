"""Block-bootstrap Monte Carlo evaluation of strategy robustness."""
import os
import numpy as np
import matplotlib.pyplot as plt
from utils.metrics import sharpe_ratio
from config import N_MC_SIMS, MC_BLOCK_SIZE, SIGNAL_THRESHOLD, TRANSACTION_COST_BPS, SEED, BENCHMARK, TRAIN_CUTOFF
import pandas as pd

os.makedirs("plots", exist_ok=True)
np.random.seed(SEED)

rf_data = np.load("models/rf_test_predictions.npy")
actual_returns = rf_data[:, 0]
predicted_returns = rf_data[:, 1]

spy = pd.read_parquet(f"data/{BENCHMARK}_features.parquet")
spy_test = spy[spy.index >= TRAIN_CUTOFF]["log_return"].values[:len(actual_returns)]

signal = np.where(predicted_returns > SIGNAL_THRESHOLD, 1.0,
                  np.where(predicted_returns < -SIGNAL_THRESHOLD, -1.0, 0.0))


def block_bootstrap(returns: np.ndarray, block_size: int, n_sims: int) -> np.ndarray:
    n = len(returns)
    n_blocks = int(np.ceil(n / block_size))
    starts = np.random.randint(0, max(n - block_size, 1), size=(n_sims, n_blocks))
    sims = np.array([[returns[s:s + block_size] for s in row] for row in starts])
    sims = sims.reshape(n_sims, -1)[:, :n]
    return sims


def replay_strategy(boot_returns: np.ndarray, signals: np.ndarray) -> float:
    trades = np.abs(np.diff(signals, prepend=signals[0]))
    tc = trades * TRANSACTION_COST_BPS / 10_000
    pnl = signals * boot_returns - tc
    return sharpe_ratio(pnl)


print(f"Running {N_MC_SIMS} block-bootstrap simulations (block={MC_BLOCK_SIZE} days)...")

boot_actual = block_bootstrap(actual_returns, MC_BLOCK_SIZE, N_MC_SIMS)
boot_spy = block_bootstrap(spy_test, MC_BLOCK_SIZE, N_MC_SIMS)

rf_sharpes = np.array([replay_strategy(boot_actual[i], signal) for i in range(N_MC_SIMS)])
bah_sharpes = np.array([sharpe_ratio(boot_spy[i]) for i in range(N_MC_SIMS)])

actual_rf_sharpe = sharpe_ratio(signal * actual_returns - np.abs(np.diff(signal, prepend=signal[0])) * TRANSACTION_COST_BPS / 10_000)
actual_bah_sharpe = sharpe_ratio(spy_test)

pvalue = np.mean(bah_sharpes > rf_sharpes)
p5, p50, p95 = np.percentile(rf_sharpes, [5, 50, 95])

print(f"\nRF Strategy MC Sharpe: p5={p5:.3f}, median={p50:.3f}, p95={p95:.3f}")
print(f"Actual RF Sharpe: {actual_rf_sharpe:.3f}")
print(f"Actual B&H Sharpe: {actual_bah_sharpe:.3f}")
print(f"P-value (B&H beats RF): {pvalue:.3f}")

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(rf_sharpes, bins=60, alpha=0.6, label="RF Strategy (MC)", density=True)
ax.hist(bah_sharpes, bins=60, alpha=0.6, label="Buy & Hold SPY (MC)", density=True)
ax.axvline(actual_rf_sharpe, color="blue", linewidth=2, linestyle="--", label=f"Actual RF Sharpe ({actual_rf_sharpe:.2f})")
ax.axvline(actual_bah_sharpe, color="orange", linewidth=2, linestyle="--", label=f"Actual B&H Sharpe ({actual_bah_sharpe:.2f})")
ax.set_xlabel("Annualized Sharpe Ratio")
ax.set_ylabel("Density")
ax.set_title(f"Monte Carlo Sharpe Distribution (n={N_MC_SIMS}, block={MC_BLOCK_SIZE}d)\np-value (B&H > RF) = {pvalue:.3f}")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/mc_sharpe_distribution.png", dpi=150)
print("Saved: plots/mc_sharpe_distribution.png")
