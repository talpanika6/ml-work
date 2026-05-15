"""Train SAC (or DQN) agent on the option hedging environment."""
import os
import numpy as np
from envs.option_hedging_env import OptionHedgingEnv
from config import (S0, K, T_DAYS, R, SIGMA_TRAIN, TC_BPS, LAMBDA_VAR, SEED,
                    ALGO, N_TRAIN_STEPS, SB3_POLICY, SB3_VERBOSE,
                    CHECKPOINT_FREQ, MODEL_DIR, LOG_DIR)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

from stable_baselines3 import SAC, DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from gymnasium.wrappers import NormalizeObservation, NormalizeReward

def make_env(seed_offset: int = 0):
    env = OptionHedgingEnv(sigma=SIGMA_TRAIN, S0=S0, K=K, T_days=T_DAYS, r=R,
                           tc_bps=TC_BPS, lambda_var=LAMBDA_VAR, seed=SEED + seed_offset)
    env = NormalizeObservation(env)
    env = Monitor(env)
    return env

train_env = make_env(0)
eval_env = make_env(999)

algo_cls = {"SAC": SAC, "DQN": DQN, "PPO": PPO}[ALGO]
model = algo_cls(SB3_POLICY, train_env, verbose=SB3_VERBOSE,
                 tensorboard_log=LOG_DIR, seed=SEED)

callbacks = [
    CheckpointCallback(save_freq=CHECKPOINT_FREQ, save_path=MODEL_DIR,
                       name_prefix=f"{ALGO.lower()}_hedger"),
    EvalCallback(eval_env, eval_freq=CHECKPOINT_FREQ, n_eval_episodes=50,
                 best_model_save_path=MODEL_DIR, log_path=LOG_DIR, verbose=1),
]

print(f"Training {ALGO} for {N_TRAIN_STEPS:,} steps...")
model.learn(total_timesteps=N_TRAIN_STEPS, callback=callbacks, progress_bar=True)

save_path = f"{MODEL_DIR}/{ALGO.lower()}_hedger_final"
model.save(save_path)
print(f"Saved: {save_path}.zip")
