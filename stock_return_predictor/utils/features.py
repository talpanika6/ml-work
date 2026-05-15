import numpy as np
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import MA_WINDOWS, LAG_DAYS, ROLLING_VOL_WINDOW, RSI_PERIOD, VOLUME_Z_WINDOW


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_features(df: pd.DataFrame, vix: pd.Series | None = None) -> pd.DataFrame:
    """Engineer all features from OHLCV dataframe. Returns dataframe with target."""
    out = pd.DataFrame(index=df.index)

    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    out["log_return"] = log_ret

    for lag in LAG_DAYS:
        out[f"ret_lag_{lag}"] = log_ret.shift(lag)

    for window in MA_WINDOWS:
        ma = df["Close"].rolling(window).mean()
        out[f"ma_{window}_zscore"] = (df["Close"] - ma) / ma.replace(0, np.nan)

    out[f"rsi_{RSI_PERIOD}"] = _rsi(df["Close"], RSI_PERIOD)

    realized_vol = log_ret.rolling(ROLLING_VOL_WINDOW).std() * np.sqrt(252)
    out["realized_vol"] = realized_vol

    vol_z_mean = df["Volume"].rolling(VOLUME_Z_WINDOW).mean()
    vol_z_std = df["Volume"].rolling(VOLUME_Z_WINDOW).std()
    out["volume_zscore"] = (df["Volume"] - vol_z_mean) / vol_z_std.replace(0, np.nan)

    if vix is not None:
        out["vix"] = vix.reindex(df.index).ffill()

    # Target: next-day log return (shift -1, so last row becomes NaN and is dropped)
    out["target"] = log_ret.shift(-1)

    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out


def make_sequences(arr: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 2D feature array [T, F] to sequences [T-seq_len, seq_len, F] and targets [T-seq_len]."""
    X, y = [], []
    # Last column is the target
    features = arr[:, :-1]
    targets = arr[:, -1]
    for i in range(seq_len, len(arr)):
        X.append(features[i - seq_len:i])
        y.append(targets[i])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
