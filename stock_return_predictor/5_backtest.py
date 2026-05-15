"""Backtest long/short strategies from RF and LSTM predictions."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.metrics import sharpe_ratio, max_drawdown, cagr
from config import TICKERS, BENCHMARK, TRAIN_CUTOFF, SIGNAL_THRESHOLD, TRANSACTION_COST_BPS

os.makedirs("plots", exist_ok=True)

# Load predictions (columns: [actual, predicted])
rf_data = np.load("models/rf_test_predictions.npy")
lstm_data = np.load("models/lstm_test_predictions.npy")

# Load benchmark returns for the test period
spy = pd.read_parquet(f"data/{BENCHMARK}_features.parquet")
spy_test = spy[spy.index >= TRAIN_CUTOFF]["log_return"].values


def run_backtest(actual: np.ndarray, predicted: np.ndarray,
                 threshold: float, tc_bps: float, label: str):
    signal = np.where(predicted > threshold, 1.0,
                      np.where(predicted < -threshold, -1.0, 0.0))
    trades = np.abs(np.diff(signal, prepend=signal[0]))
    tc = trades * tc_bps / 10_000

    daily_pnl = signal * actual - tc
    equity = np.cumprod(1 + daily_pnl)

    n = len(equity)
    spy_aligned = spy_test[:n] if len(spy_test) >= n else spy_test

    ann_sharpe = sharpe_ratio(daily_pnl)
    mdd = max_drawdown(equity)
    ann_cagr = cagr(equity)
    turnover = trades.mean()

    print(f"\n{label}:")
    print(f"  Sharpe     : {ann_sharpe:.3f}")
    print(f"  Max DD     : {mdd:.2%}")
    print(f"  CAGR       : {ann_cagr:.2%}")
    print(f"  Turnover   : {turnover:.3f}")
    return equity, daily_pnl


rf_equity, rf_pnl = run_backtest(rf_data[:, 0], rf_data[:, 1],
                                  SIGNAL_THRESHOLD, TRANSACTION_COST_BPS, "Random Forest")
lstm_equity, lstm_pnl = run_backtest(lstm_data[:, 0], lstm_data[:, 1],
                                      SIGNAL_THRESHOLD, TRANSACTION_COST_BPS, "LSTM")

n = min(len(rf_equity), len(lstm_equity), len(spy_test))
bah_equity = np.cumprod(1 + spy_test[:n])

print(f"\nBuy & Hold (SPY):")
print(f"  Sharpe : {sharpe_ratio(spy_test[:n]):.3f}")
print(f"  Max DD : {max_drawdown(bah_equity):.2%}")
print(f"  CAGR   : {cagr(bah_equity):.2%}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
ax1.plot(rf_equity[:n], label="RF Strategy")
ax1.plot(lstm_equity[:n], label="LSTM Strategy")
ax1.plot(bah_equity, label="Buy & Hold SPY", linestyle="--")
ax1.set_ylabel("Cumulative Return")
ax1.set_title("Equity Curves — Test Period")
ax1.legend()
ax1.grid(True, alpha=0.3)

peak = np.maximum.accumulate(rf_equity[:n])
drawdown = (rf_equity[:n] - peak) / np.where(peak == 0, 1, peak)
ax2.fill_between(range(n), drawdown, 0, alpha=0.4, color="red", label="RF Drawdown")
ax2.set_ylabel("Drawdown")
ax2.set_xlabel("Trading Days (Test Period)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("plots/equity_curves.png", dpi=150)
print("\nSaved: plots/equity_curves.png")
