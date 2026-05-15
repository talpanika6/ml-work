"""Train LSTM surface forecaster: predict next-day IV surface from past SEQ_LEN surfaces."""
import os
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from config import (SEQ_LEN, SURFACE_DIM, HIDDEN_DIM, N_LAYERS, DROPOUT,
                    LR, BATCH_SIZE, EPOCHS, PATIENCE, TRAIN_FRAC, SEED,
                    SURFACES_DIR, MODEL_DIR)

os.makedirs(MODEL_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class SurfaceDataset(Dataset):
    def __init__(self, surfaces: np.ndarray, seq_len: int):
        self.X = torch.tensor(surfaces[:-1], dtype=torch.float32)  # input sequences
        self.y = torch.tensor(surfaces[1:], dtype=torch.float32)   # next-day targets
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.y) - self.seq_len)

    def __getitem__(self, idx):
        return self.X[idx:idx + self.seq_len], self.y[idx + self.seq_len - 1]


class SurfaceLSTM(nn.Module):
    def __init__(self, surface_dim: int, hidden_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(surface_dim, hidden_dim, n_layers,
                            batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, surface_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, surface_dim)
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])  # (batch, surface_dim)


surfaces = np.load(f"{SURFACES_DIR}/surfaces.npy")
n_days = len(surfaces)
flat = surfaces.reshape(n_days, -1).astype(np.float32)

# Fill any remaining NaN with column means
col_means = np.nanmean(flat, axis=0)
nan_mask = np.isnan(flat)
flat[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

# Time-ordered split
split_idx = int(n_days * TRAIN_FRAC)
train_flat = flat[:split_idx]
test_flat = flat[split_idx:]

scaler = StandardScaler()
train_norm = scaler.fit_transform(train_flat)
test_norm = scaler.transform(test_flat)

train_ds = SurfaceDataset(train_norm, SEQ_LEN)
test_ds = SurfaceDataset(test_norm, SEQ_LEN)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE)

print(f"Train samples: {len(train_ds)}, Test samples: {len(test_ds)}")

model = SurfaceLSTM(SURFACE_DIM, HIDDEN_DIM, N_LAYERS, DROPOUT).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
criterion = nn.MSELoss()

best_val = float("inf")
patience_count = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(yb)
    train_loss /= max(len(train_ds), 1)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in test_dl:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += criterion(model(xb), yb).item() * len(yb)
    val_loss /= max(len(test_ds), 1)
    scheduler.step(val_loss)

    if val_loss < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), f"{MODEL_DIR}/surface_lstm.pt")
        patience_count = 0
    else:
        patience_count += 1

    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d} | train={train_loss:.6f} | val={val_loss:.6f}")

    if patience_count >= PATIENCE:
        print(f"  Early stopping at epoch {epoch}")
        break

joblib.dump(scaler, f"{MODEL_DIR}/surface_normalizer.pkl")
print(f"Saved: {MODEL_DIR}/surface_lstm.pt, {MODEL_DIR}/surface_normalizer.pkl")
