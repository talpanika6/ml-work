SEED = 42

# Option parameters
S0 = 100.0        # initial stock price
K = 100.0         # strike (ATM)
T_DAYS = 30       # option life in trading days
R = 0.05          # risk-free rate (annualized)

# Volatility regimes (annualized)
SIGMA_LOW = 0.10
SIGMA_MED = 0.20
SIGMA_HIGH = 0.40
SIGMA_TRAIN = 0.20   # regime used during training

# Transaction costs
TC_BPS = 10       # basis points per unit of |delta change| * S

# Reward shaping
LAMBDA_VAR = 0.1  # penalty coefficient on squared step P&L (variance aversion)

# Environment
EPISODE_STEPS = 30          # number of daily steps per episode
N_EVAL_PATHS = 1000         # paths for evaluation

# RL algorithm: "SAC" (continuous actions) or "DQN" (discrete actions)
ALGO = "SAC"
N_TRAIN_STEPS = 500_000

# Action space
# SAC/PPO: continuous hedge ratio in [-1, 1]
# DQN: discrete, 21 steps from -1.0 to +1.0 in increments of 0.1
DISCRETE_ACTIONS = 21

# stable-baselines3 hyperparams (SAC defaults are usually good)
SB3_POLICY = "MlpPolicy"
SB3_VERBOSE = 1
CHECKPOINT_FREQ = 50_000

# Paths
MODEL_DIR = "models"
LOG_DIR = "logs"
PLOT_DIR = "plots"
