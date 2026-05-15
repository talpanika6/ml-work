"""Sanity check the Gymnasium environment before training."""
import numpy as np
from envs.option_hedging_env import OptionHedgingEnv
from config import S0, K, T_DAYS, R, SIGMA_TRAIN, TC_BPS, LAMBDA_VAR, SEED

try:
    from stable_baselines3.common.env_checker import check_env
    has_sb3 = True
except ImportError:
    has_sb3 = False
    print("[WARN] stable-baselines3 not installed; skipping check_env.")

env = OptionHedgingEnv(sigma=SIGMA_TRAIN, S0=S0, K=K, T_days=T_DAYS, r=R,
                       tc_bps=TC_BPS, lambda_var=LAMBDA_VAR, seed=SEED)

print(f"Observation space : {env.observation_space}")
print(f"Action space      : {env.action_space}")

total_rewards = []
for ep in range(3):
    obs, _ = env.reset()
    ep_reward = 0.0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        done = terminated or truncated
    total_rewards.append(ep_reward)
    print(f"Episode {ep+1}: total_reward={ep_reward:.4f}, obs_shape={obs.shape}")

print(f"\nMean episode reward (random policy): {np.mean(total_rewards):.4f}")

if has_sb3:
    print("\nRunning SB3 env checker...")
    check_env(env, warn=True)
    print("check_env passed.")

print("Environment OK.")
