import numpy as np
from scipy.stats import levene


def pnl_variance(pnl_series: np.ndarray) -> float:
    return float(np.var(pnl_series))


def total_tc(tc_series: np.ndarray) -> float:
    return float(np.sum(tc_series))


def hedging_error_vs_bs(hedge_ratios: np.ndarray, bs_deltas: np.ndarray) -> float:
    return float(np.mean(np.abs(hedge_ratios - bs_deltas)))


def pnl_stats(pnl_array: np.ndarray) -> dict:
    """pnl_array shape: (n_episodes,)"""
    return {
        "mean": float(np.mean(pnl_array)),
        "std": float(np.std(pnl_array)),
        "p5": float(np.percentile(pnl_array, 5)),
        "p95": float(np.percentile(pnl_array, 95)),
    }


def variance_levene_pvalue(pnl_rl: np.ndarray, pnl_delta: np.ndarray) -> float:
    _, p = levene(pnl_rl, pnl_delta)
    return float(p)
