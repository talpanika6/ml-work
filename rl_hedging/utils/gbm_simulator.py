import numpy as np


def simulate_gbm(S0: float, mu: float, sigma: float, T_days: int,
                 steps: int, n_paths: int, seed: int = 42) -> np.ndarray:
    """Returns array of shape (n_paths, steps+1)."""
    rng = np.random.default_rng(seed)
    dt = T_days / (252 * steps)
    Z = rng.standard_normal((n_paths, steps))
    log_ret = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
    paths = np.empty((n_paths, steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(np.cumsum(log_ret, axis=1))
    return paths.astype(np.float32)


def simulate_heston(S0: float, v0: float, mu: float, kappa: float, theta: float,
                    xi: float, rho: float, T_days: int, steps: int,
                    n_paths: int, seed: int = 42) -> np.ndarray:
    """Euler-Maruyama discretization of the Heston model.
    Returns shape (n_paths, steps+1).
    """
    rng = np.random.default_rng(seed)
    dt = T_days / (252 * steps)
    Z1 = rng.standard_normal((n_paths, steps))
    Z2 = rho * Z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal((n_paths, steps))

    S = np.empty((n_paths, steps + 1), dtype=np.float32)
    v = np.empty((n_paths, steps + 1), dtype=np.float32)
    S[:, 0] = S0
    v[:, 0] = v0

    for t in range(steps):
        v_pos = np.maximum(v[:, t], 0)
        dv = kappa * (theta - v_pos) * dt + xi * np.sqrt(v_pos * dt) * Z2[:, t]
        v[:, t + 1] = np.maximum(v[:, t] + dv, 0)
        dS = mu * dt + np.sqrt(v_pos * dt) * Z1[:, t]
        S[:, t + 1] = S[:, t] * np.exp(dS - 0.5 * v_pos * dt)

    return S
