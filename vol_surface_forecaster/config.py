TICKERS = ["SPY"]   # SPY options: most liquid, best data quality
SEED = 42

# Surface grid
N_STRIKE_NODES = 15           # moneyness axis: 0.80 to 1.20
MONEYNESS_MIN = 0.80
MONEYNESS_MAX = 1.20
N_EXPIRY_NODES = 8            # tau axis in calendar days
TAU_GRID_DAYS = [7, 14, 30, 60, 90, 120, 180, 365]
SURFACE_DIM = N_STRIKE_NODES * N_EXPIRY_NODES   # 120 nodes per surface

# Options chain filters
MIN_VOLUME = 10
MIN_OPEN_INTEREST = 100
OPTION_TYPE = "call"          # use calls for IV inversion; "both" to use put-call avg
IV_MIN = 0.01
IV_MAX = 3.00                 # reject IV outside [1%, 300%]

# Risk-free rate (use constant for simplicity; replace with SOFR if desired)
R = 0.05

# IV inversion
IV_TOL = 1e-6
IV_MAX_ITER = 200

# Neural network
SEQ_LEN = 10                  # days of past surfaces fed as input
HIDDEN_DIM = 256
N_LAYERS = 2
DROPOUT = 0.1
LR = 1e-3
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 10                 # early stopping

# Train/test split (time-ordered, no shuffle)
TRAIN_FRAC = 0.80

# Paths
RAW_CHAINS_DIR = "data/raw_chains"
SURFACES_DIR = "data/surfaces"
MODEL_DIR = "models"
PLOT_DIR = "plots"
