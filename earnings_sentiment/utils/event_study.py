import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


def compute_market_model_params(stock_ret: np.ndarray,
                                 mkt_ret: np.ndarray,
                                 est_window: int) -> tuple[float, float]:
    """OLS: r_i = alpha + beta * r_m over estimation window."""
    y = stock_ret[:est_window]
    x = add_constant(mkt_ret[:est_window])
    if len(y) < 10:
        return 0.0, 1.0
    res = OLS(y, x).fit()
    alpha, beta = float(res.params[0]), float(res.params[1])
    return alpha, beta


def compute_car(stock_ret: np.ndarray, mkt_ret: np.ndarray,
                alpha: float, beta: float,
                start: int, end: int) -> float:
    """Cumulative Abnormal Return from day start to end (inclusive), relative to event day 0."""
    ar = stock_ret[start:end + 1] - (alpha + beta * mkt_ret[start:end + 1])
    return float(ar.sum())


def t_stat_car(cars: np.ndarray) -> float:
    """Cross-sectional t-statistic for mean CAR being nonzero."""
    n = len(cars)
    if n < 2:
        return 0.0
    return float(cars.mean() / (cars.std(ddof=1) / np.sqrt(n)))
