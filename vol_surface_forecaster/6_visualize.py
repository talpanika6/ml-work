"""Visualize IV surfaces: 3D interactive plot, ATM term structure, vol skew."""
import os
import importlib.util
import numpy as np
import joblib
import torch
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
from torch.utils.data import DataLoader

_spec = importlib.util.spec_from_file_location("train_model", "4_train_model.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SurfaceLSTM = _mod.SurfaceLSTM
SurfaceDataset = _mod.SurfaceDataset
from config import (SEQ_LEN, SURFACE_DIM, HIDDEN_DIM, N_LAYERS, DROPOUT, TRAIN_FRAC,
                    N_STRIKE_NODES, N_EXPIRY_NODES, TAU_GRID_DAYS,
                    MONEYNESS_MIN, MONEYNESS_MAX, SURFACES_DIR, MODEL_DIR, PLOT_DIR)

os.makedirs(PLOT_DIR, exist_ok=True)

device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")

surfaces = np.load(f"{SURFACES_DIR}/surfaces.npy")
dates = np.load(f"{SURFACES_DIR}/surface_dates.npy")
n_days = len(surfaces)
flat = surfaces.reshape(n_days, -1).astype(np.float32)
col_means = np.nanmean(flat, axis=0)
flat[np.isnan(flat)] = np.take(col_means, np.where(np.isnan(flat))[1])

split_idx = int(n_days * TRAIN_FRAC)
test_flat = flat[split_idx:]
test_dates = dates[split_idx:]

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

preds = scaler.inverse_transform(np.concatenate(preds_norm)).reshape(-1, N_STRIKE_NODES, N_EXPIRY_NODES)
actuals = scaler.inverse_transform(np.concatenate(actuals_norm)).reshape(-1, N_STRIKE_NODES, N_EXPIRY_NODES)

moneyness = np.linspace(MONEYNESS_MIN, MONEYNESS_MAX, N_STRIKE_NODES)
taus = np.array(TAU_GRID_DAYS)
atm_idx = np.argmin(np.abs(moneyness - 1.0))
tau_30_idx = np.argmin(np.abs(taus - 30))

# Pick 3 representative dates
sample_indices = [0, len(preds) // 2, len(preds) - 1]

for i in sample_indices:
    date_label = test_dates[SEQ_LEN + i] if SEQ_LEN + i < len(test_dates) else f"sample_{i}"
    actual_surf = actuals[i]
    pred_surf = preds[i]

    # 3D surface (actual)
    fig = go.Figure()
    fig.add_trace(go.Surface(x=taus, y=moneyness, z=actual_surf,
                              colorscale="Viridis", name="Actual", opacity=0.8))
    fig.add_trace(go.Surface(x=taus, y=moneyness, z=pred_surf,
                              colorscale="Reds", name="Predicted", opacity=0.6))
    fig.update_layout(title=f"IV Surface — {date_label}",
                      scene=dict(xaxis_title="Days to Expiry",
                                 yaxis_title="Moneyness (S/K)",
                                 zaxis_title="Implied Volatility"))
    html_path = f"{PLOT_DIR}/vol_surface_{date_label}.html"
    fig.write_html(html_path)
    try:
        pio.write_image(fig, f"{PLOT_DIR}/vol_surface_{date_label}.png", scale=2)
    except Exception:
        pass   # kaleido may not be installed
    print(f"  Saved: {html_path}")

# ATM term structure (all test dates, mean)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(taus, actuals[:, atm_idx, :].mean(0), label="Actual (mean)", marker="o")
ax.plot(taus, preds[:, atm_idx, :].mean(0), label="Predicted (mean)", linestyle="--", marker="s")
ax.set_xlabel("Days to Expiry")
ax.set_ylabel("ATM Implied Volatility")
ax.set_title("ATM Term Structure — Predicted vs Actual (Test Set Average)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/atm_term_structure.png", dpi=150)

# Volatility skew at 30-day expiry
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(moneyness, actuals[:, :, tau_30_idx].mean(0), label="Actual (mean)", marker="o")
ax.plot(moneyness, preds[:, :, tau_30_idx].mean(0), label="Predicted (mean)", linestyle="--", marker="s")
ax.set_xlabel("Moneyness (S/K)")
ax.set_ylabel("Implied Volatility")
ax.set_title("Volatility Skew at 30-Day Expiry — Predicted vs Actual")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/vol_skew_30d.png", dpi=150)

print(f"Saved: {PLOT_DIR}/atm_term_structure.png, {PLOT_DIR}/vol_skew_30d.png")
