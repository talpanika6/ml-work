TICKERS = ["AAPL", "MSFT", "AMZN", "JPM", "XOM", "GS", "META", "NVDA", "BAC", "CVX",
           "UNH", "JNJ", "PG", "HD", "MA", "V", "PFE", "ABBV", "MRK", "WMT"]
BENCHMARK = "SPY"
START_DATE = "2010-01-01"
END_DATE = "2024-12-31"
TRAIN_CUTOFF = "2021-12-31"   # hard wall: train < this date, test >= this date
VAL_MONTHS = 6                 # months before TRAIN_CUTOFF reserved for validation

SEED = 42

# Feature engineering
SEQ_LEN = 20          # lookback window for LSTM sequences
MA_WINDOWS = [5, 10, 20, 50]
LAG_DAYS = [1, 2, 3, 5, 10]
ROLLING_VOL_WINDOW = 20
RSI_PERIOD = 14
VOLUME_Z_WINDOW = 20

# Random Forest
RF_PARAMS = {
    "n_estimators": 500,
    "max_features": "sqrt",
    "min_samples_leaf": 5,
    "n_jobs": -1,
    "random_state": SEED,
}

# LSTM
LSTM_HIDDEN = 128
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_LR = 1e-3
LSTM_EPOCHS = 100
LSTM_BATCH = 64
LSTM_PATIENCE = 10    # early stopping

# Backtest
SIGNAL_THRESHOLD = 0.0002   # predicted return must exceed this to trade (tuned on val)
TRANSACTION_COST_BPS = 2    # half-spread cost per trade in basis points

# Monte Carlo
N_MC_SIMS = 1000
MC_BLOCK_SIZE = 10    # block bootstrap block length (days)
