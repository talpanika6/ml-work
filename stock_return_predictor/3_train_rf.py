"""Train Random Forest on all tickers (time-series split, no shuffling)."""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from utils.metrics import sharpe_ratio, information_coefficient, hit_rate
from config import TICKERS, TRAIN_CUTOFF, RF_PARAMS, SEED

os.makedirs("models", exist_ok=True)
np.random.seed(SEED)

frames = []
for ticker in TICKERS:
    path = f"data/{ticker}_features.parquet"
    if not os.path.exists(path):
        continue
    df = pd.read_parquet(path)
    df["ticker"] = ticker
    frames.append(df)

data = pd.concat(frames).sort_index()
feature_cols = [c for c in data.columns if c not in ("target", "ticker")]
X = data[feature_cols].values.astype(np.float32)
y = data["target"].values.astype(np.float32)
dates = data.index

cutoff_mask = dates < TRAIN_CUTOFF
X_train, y_train = X[cutoff_mask], y[cutoff_mask]
X_test, y_test = X[~cutoff_mask], y[~cutoff_mask]

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

rf = RandomForestRegressor(**RF_PARAMS)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
ic = information_coefficient(y_test, y_pred)
hr = hit_rate(y_test, y_pred)

print(f"\nOut-of-sample results:")
print(f"  RMSE : {rmse:.6f}")
print(f"  IC   : {ic:.4f}")
print(f"  Hit  : {hr:.3%}")

joblib.dump(rf, "models/rf_model.pkl")
joblib.dump(scaler, "models/scaler_rf.pkl")
np.save("models/rf_test_predictions.npy", np.stack([y_test, y_pred], axis=1))
print("\nSaved: models/rf_model.pkl, models/scaler_rf.pkl, models/rf_test_predictions.npy")
