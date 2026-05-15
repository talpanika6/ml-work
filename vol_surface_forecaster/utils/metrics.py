import numpy as np


def surface_rmse(pred: np.ndarray, actual: np.ndarray) -> float:
    mask = ~(np.isnan(pred) | np.isnan(actual))
    if mask.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((pred[mask] - actual[mask]) ** 2)))


def rmse_by_bucket(pred: np.ndarray, actual: np.ndarray, axis: int) -> np.ndarray:
    """RMSE computed independently along one axis (0=moneyness, 1=tau)."""
    other = 1 - axis
    n = pred.shape[axis]
    rmses = np.zeros(n)
    for i in range(n):
        sl = [slice(None), slice(None)]
        sl[axis] = i
        sl = tuple(sl)
        rmses[i] = surface_rmse(pred[sl], actual[sl])
    return rmses


def skill_score(model_rmse: float, persistence_rmse: float) -> float:
    """1 means perfect; 0 means no better than persistence; negative means worse."""
    if persistence_rmse == 0:
        return 0.0
    return float(1 - model_rmse / persistence_rmse)
