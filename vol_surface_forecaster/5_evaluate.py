"""Evaluate neural surface forecaster vs persistence baseline on the test set."""
import os
import sys
import importlib.util
import numpy as np
import pandas as pd
import joblib
import torch
from torch.utils.data import DataLoader
from utils.metrics import surface_rmse, rmse_by_bucket, skill_score

# Load classes from the numerically-prefixed module
_spec = importlib.util.spec_from_file_location("train_model", "4_train_model.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SurfaceLSTM = _mod.SurfaceLSTM
SurfaceDataset = _mod.SurfaceDataset
from config import (SEQ_LEN, SURFACE_DIM, HIDDEN_DIM, N_LAYERS, DROPOUT,
                    TRAIN_FRAC, N_STRIKE_NODES, N_EXPIRY_NODES, TAU_GRID_DAYS,
                    MONEYNESS_MIN, MONEYNESS_MAX, SURFACES_DIR, MODEL_DIR)

device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")

surfaces = np.load(f"{SURFACES_DIR}/surfaces.npy")
n_days = len(surfaces)
flat = surfaces.reshape(n_days, -1).astype(np.float32)
col_means = np.nanmean(flat, axis=0)
flat[np.isnan(flat)] = np.take(col_means, np.where(np.isnan(flat))[1])

split_idx = int(n_days * TRAIN_FRAC)
test_flat = flat[split_idx:]

scaler = joblib.load(f"{MODEL_DIR}/surface_normalizer.pkl")
test_norm = scaler.transform(test_flat)

model = SurfaceLSTM(SURFACE_DIM, HIDDEN_DIM, N_LAYERS, DROPOUT).to(device)
model.load_state_dict(torch.load(f"{MODEL_DIR}/surface_lstm.pt", map_location=device))
model.eval()

test_ds = SurfaceDataset(test_norm, SEQ_LEN)
test_dl = DataLoader(test_ds, batch_size=64)

preds_norm, actuals_norm = [], []
with torch.no_grad():
    for xb, yb in test_dl:
        preds_norm.append(model(xb.to(device)).cpu().numpy())
        actuals_norm.append(yb.numpy())

preds_norm = np.concatenate(preds_norm)
actuals_norm = np.concatenate(actuals_norm)

# Inverse-transform to original IV scale
preds = scaler.inverse_transform(preds_norm).reshape(-1, N_STRIKE_NODES, N_EXPIRY_NODES)
actuals = scaler.inverse_transform(actuals_norm).reshape(-1, N_STRIKE_NODES, N_EXPIRY_NODES)

# Persistence baseline: predict t = t-1
persistence = test_flat[SEQ_LEN - 1:-1].reshape(-1, N_STRIKE_NODES, N_EXPIRY_NODES)

model_rmse = surface_rmse(preds.flatten(), actuals.flatten())
pers_rmse = surface_rmse(persistence.flatten(), actuals.flatten())
ss = skill_score(model_rmse, pers_rmse)

print(f"Overall RMSE — Model: {model_rmse:.5f}, Persistence: {pers_rmse:.5f}, Skill: {ss:.4f}")

# RMSE by moneyness bucket
moneyness_rmse = rmse_by_bucket(preds.mean(0, keepdims=True).repeat(len(preds), 0),
                                 actuals, axis=0)
print("\nRMSE by moneyness bucket:")
import numpy as np
for i, m in enumerate(np.linspace(MONEYNESS_MIN, MONEYNESS_MAX, N_STRIKE_NODES)):
    print(f"  moneyness={m:.2f}: {rmse_by_bucket(preds, actuals, axis=0)[i]:.5f}")

print("\nRMSE by expiry bucket:")
for i, tau in enumerate(TAU_GRID_DAYS):
    print(f"  tau={tau:3d}d: {rmse_by_bucket(preds, actuals, axis=1)[i]:.5f}")

# Save results
dates = np.load(f"{SURFACES_DIR}/surface_dates.npy")
test_dates = dates[split_idx + SEQ_LEN:][:len(preds)]
results = pd.DataFrame({"date": test_dates,
                         "model_rmse": [surface_rmse(preds[i], actuals[i]) for i in range(len(preds))],
                         "persistence_rmse": [surface_rmse(persistence[i], actuals[i]) for i in range(len(preds))]})
results.to_parquet("data/eval_results.parquet", index=False)
print("\nSaved: data/eval_results.parquet")
