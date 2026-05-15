"""Gymnasium environment for RL-based option hedging."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from utils.black_scholes import bs_price, bs_delta, bs_gamma
from utils.gbm_simulator import simulate_gbm


class OptionHedgingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, sigma: float = 0.20, S0: float = 100.0, K: float = 100.0,
                 T_days: int = 30, r: float = 0.05, tc_bps: float = 10.0,
                 lambda_var: float = 0.1, option_type: str = "call",
                 n_paths_cache: int = 10_000, seed: int = 42):
        super().__init__()
        self.sigma = sigma
        self.S0 = S0
        self.K = K
        self.T_days = T_days
        self.r = r
        self.tc_bps = tc_bps
        self.lambda_var = lambda_var
        self.option_type = option_type
        self._seed = seed

        # Observation: [S/S0, K/S0, tau, hedge_ratio, bs_delta, bs_gamma, realized_vol, moneyness]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        # Continuous action: target hedge ratio in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Pre-simulate a cache of paths for fast episode resets
        self._paths = simulate_gbm(S0=S0, mu=r, sigma=sigma,
                                   T_days=T_days, steps=T_days,
                                   n_paths=n_paths_cache, seed=seed)
        self._n_paths = n_paths_cache
        self._path_idx = 0
        self._path = None
        self._t = 0
        self._hedge_ratio = 0.0
        self._episode_returns = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._path_idx = self.np_random.integers(0, self._n_paths)
        self._path = self._paths[self._path_idx]
        self._t = 0
        self._hedge_ratio = 0.0
        self._episode_returns = []
        return self._get_obs(), {}

    def _tau(self) -> float:
        return max((self.T_days - self._t) / 252, 1e-6)

    def _get_obs(self) -> np.ndarray:
        S = float(self._path[self._t])
        tau = self._tau()
        delta = bs_delta(S, self.K, tau, self.r, self.sigma, self.option_type)
        gamma = bs_gamma(S, self.K, tau, self.r, self.sigma)

        # Realized vol: std of last 5 log-returns (annualized), or sigma if not enough history
        if self._t >= 5:
            log_rets = np.diff(np.log(self._path[max(0, self._t - 5):self._t + 1]))
            realized_vol = float(np.std(log_rets) * np.sqrt(252))
        else:
            realized_vol = self.sigma

        moneyness = S / self.K
        return np.array([S / self.S0, self.K / self.S0, tau,
                         self._hedge_ratio, delta, gamma,
                         realized_vol, moneyness], dtype=np.float32)

    def step(self, action: np.ndarray):
        S_t = float(self._path[self._t])
        tau_t = self._tau()
        opt_price_t = bs_price(S_t, self.K, tau_t, self.r, self.sigma, self.option_type)

        target_hedge = float(np.clip(action[0], -1.0, 1.0))
        delta_hedge = target_hedge - self._hedge_ratio
        tc = abs(delta_hedge) * S_t * self.tc_bps / 10_000

        self._hedge_ratio = target_hedge
        self._t += 1

        S_next = float(self._path[self._t])
        tau_next = self._tau()
        opt_price_next = bs_price(S_next, self.K, tau_next, self.r, self.sigma, self.option_type)

        # Short call: we lose when option value rises
        option_pnl = -(opt_price_next - opt_price_t)
        hedge_pnl = self._hedge_ratio * (S_next - S_t)
        step_pnl = option_pnl + hedge_pnl - tc

        reward = step_pnl - self.lambda_var * step_pnl ** 2
        self._episode_returns.append(step_pnl)

        terminated = self._t >= self.T_days
        obs = self._get_obs()
        info = {"step_pnl": step_pnl, "tc": tc, "option_pnl": option_pnl, "hedge_pnl": hedge_pnl}
        return obs, float(reward), terminated, False, info

    def render(self):
        S = float(self._path[self._t])
        print(f"t={self._t:2d} | S={S:.2f} | hedge={self._hedge_ratio:.3f} "
              f"| bs_delta={bs_delta(S, self.K, self._tau(), self.r, self.sigma):.3f}")
