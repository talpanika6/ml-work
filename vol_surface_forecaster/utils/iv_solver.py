import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _bs_price(S: float, K: float, T: float, r: float, sigma: float,
              option_type: str = "call") -> float:
    if T <= 0 or sigma <= 0:
        return max(S - K, 0) if option_type == "call" else max(K - S, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def compute_iv(S: float, K: float, T: float, r: float, market_price: float,
               option_type: str = "call", tol: float = 1e-6,
               max_iter: int = 200) -> float | None:
    """Invert Black-Scholes via Brent's method. Returns None on failure."""
    if T < 1 / 365:   # < 1 calendar day: skip
        return None

    # Intrinsic value floor
    intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
    if market_price <= intrinsic:
        return None

    def objective(sigma):
        return _bs_price(S, K, T, r, sigma, option_type) - market_price

    try:
        iv = brentq(objective, 1e-5, 10.0, xtol=tol, maxiter=max_iter)
    except ValueError:
        return None

    if not (0.01 <= iv <= 3.0):
        return None
    return float(iv)
