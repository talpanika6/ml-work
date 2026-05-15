TICKERS = ["AAPL", "MSFT", "AMZN", "META", "GOOG", "JPM", "GS", "BAC", "XOM", "CVX"]
BENCHMARK = "SPY"
START_DATE = "2019-01-01"
END_DATE = "2024-12-31"

SEED = 42

# FinBERT
FINBERT_MODEL = "ProsusAI/finbert"
CHUNK_MAX_TOKENS = 512
CHUNK_OVERLAP = 50
FINBERT_BATCH_SIZE = 16

# LM Dictionary (download from https://sraf.nd.edu/loughranmcdonald/resources/)
LM_DICT_PATH = "data/LoughranMcDonald_MasterDictionary_2020.csv"

# Event study
EVENT_WINDOWS = [1, 2, 3, 5]          # CAR(0, N) windows in days
ESTIMATION_WINDOW = 120                 # trading days before event for market model

# Data sources
# Transcripts: HuggingFace dataset "lamini/earnings-calls-qa" + fallback scraping
HF_DATASET = "lamini/earnings-calls-qa"
TRANSCRIPT_DIR = "data/transcripts"
PRICES_DIR = "data/prices"
SCORES_DIR = "data/scores"

# Regression controls
MIN_EVENTS_PER_TICKER = 4  # require at least 4 events per ticker for the regression
