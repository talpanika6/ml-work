import numpy as np
from scipy.stats import spearmanr


def sharpe_ratio(returns: np.ndarray, freq: int = 252) -> float:
    if returns.std() == 0:
        return 0.0
    return (returns.mean() / returns.std()) * np.sqrt(freq)


def max_drawdown(equity_curve: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - peak) / np.where(peak == 0, 1, peak)
    return float(drawdown.min())


def cagr(equity_curve: np.ndarray, freq: int = 252) -> float:
    n_periods = len(equity_curve)
    if n_periods < 2 or equity_curve[0] == 0:
        return 0.0
    years = n_periods / freq
    return float((equity_curve[-1] / equity_curve[0]) ** (1 / years) - 1)


def information_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    corr, _ = spearmanr(y_true, y_pred)
    return float(corr)


def hit_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    correct = np.sign(y_true) == np.sign(y_pred)
    return float(correct.mean())
