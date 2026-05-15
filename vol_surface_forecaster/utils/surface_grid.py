import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator


def assemble_surface(iv_df: pd.DataFrame, moneyness_grid: np.ndarray,
                     tau_grid: np.ndarray) -> np.ndarray:
    """Interpolate scattered IV observations onto a uniform (moneyness, tau) grid.

    iv_df must have columns: moneyness, tau, implied_vol
    Returns array of shape (len(moneyness_grid), len(tau_grid)).
    """
    df = iv_df.dropna(subset=["implied_vol"])
    if len(df) < 4:
        return np.full((len(moneyness_grid), len(tau_grid)), np.nan)

    points = df[["moneyness", "tau"]].values
    values = df["implied_vol"].values

    # Normalize coordinates to similar scale for RBF
    m_scale = moneyness_grid.max() - moneyness_grid.min()
    t_scale = tau_grid.max() - tau_grid.min()
    points_norm = points / np.array([m_scale, t_scale])

    try:
        rbf = RBFInterpolator(points_norm, values, kernel="thin_plate_spline", smoothing=0.01)
        grid_m, grid_t = np.meshgrid(moneyness_grid, tau_grid, indexing="ij")
        query = np.column_stack([grid_m.ravel() / m_scale, grid_t.ravel() / t_scale])
        surface = rbf(query).reshape(len(moneyness_grid), len(tau_grid))
    except Exception:
        return np.full((len(moneyness_grid), len(tau_grid)), np.nan)

    return apply_arbitrage_filter(surface.astype(np.float32))


def apply_arbitrage_filter(surface: np.ndarray) -> np.ndarray:
    """Clamp IV surface to enforce calendar spread monotonicity (tau axis).

    IV for longer expiry should be >= IV for shorter expiry at the same moneyness.
    Violations are corrected by forward propagation of the maximum.
    """
    out = np.clip(surface, 0.01, 3.0)
    # Calendar spread: IV non-decreasing along tau axis (axis=1)
    for i in range(out.shape[0]):
        for j in range(1, out.shape[1]):
            if out[i, j] < out[i, j - 1]:
                out[i, j] = out[i, j - 1]
    return out
