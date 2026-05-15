"""Train LSTM return predictor (PyTorch)."""
import os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.features import make_sequences
from config import (TICKERS, TRAIN_CUTOFF, VAL_MONTHS, SEQ_LEN,
                    LSTM_HIDDEN, LSTM_LAYERS, LSTM_DROPOUT,
                    LSTM_LR, LSTM_EPOCHS, LSTM_BATCH, LSTM_PATIENCE, SEED)

os.makedirs("models", exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class ReturnDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMPredictor(nn.Module):
    def __init__(self, input_size: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers,
                            batch_first=True, dropout=dropout if layers > 1 else 0)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1]).squeeze(-1)


# Load and merge all tickers
frames = []
for ticker in TICKERS:
    path = f"data/{ticker}_features.parquet"
    if not os.path.exists(path):
        continue
    df = pd.read_parquet(path)
    frames.append(df)

data = pd.concat(frames).sort_index()
feature_cols = [c for c in data.columns if c not in ("target", "ticker")]

# Time-based splits
val_cutoff = pd.Timestamp(TRAIN_CUTOFF) - pd.DateOffset(months=VAL_MONTHS)
train_mask = data.index < val_cutoff
val_mask = (data.index >= val_cutoff) & (data.index < TRAIN_CUTOFF)
test_mask = data.index >= TRAIN_CUTOFF

scaler = StandardScaler()
all_feat = data[feature_cols].values.astype(np.float32)
all_target = data["target"].values.astype(np.float32)
combined = np.column_stack([all_feat, all_target])

scaler_feat = StandardScaler()
train_feat = scaler_feat.fit_transform(combined[train_mask, :-1])
combined_train = np.column_stack([train_feat, combined[train_mask, -1]])
combined_val = np.column_stack([scaler_feat.transform(combined[val_mask, :-1]), combined[val_mask, -1]])
combined_test = np.column_stack([scaler_feat.transform(combined[test_mask, :-1]), combined[test_mask, -1]])

X_tr, y_tr = make_sequences(combined_train, SEQ_LEN)
X_val, y_val = make_sequences(combined_val, SEQ_LEN)
X_te, y_te = make_sequences(combined_test, SEQ_LEN)

print(f"Sequences — Train: {X_tr.shape}, Val: {X_val.shape}, Test: {X_te.shape}")

train_dl = DataLoader(ReturnDataset(X_tr, y_tr), batch_size=LSTM_BATCH, shuffle=True)
val_dl = DataLoader(ReturnDataset(X_val, y_val), batch_size=LSTM_BATCH)

model = LSTMPredictor(X_tr.shape[2], LSTM_HIDDEN, LSTM_LAYERS, LSTM_DROPOUT).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LSTM_LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=LSTM_EPOCHS)
criterion = nn.MSELoss()

best_val_loss = float("inf")
patience_count = 0

for epoch in range(1, LSTM_EPOCHS + 1):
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
    train_loss /= len(train_dl.dataset)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_dl:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += criterion(model(xb), yb).item() * len(yb)
    val_loss /= len(val_dl.dataset)
    scheduler.step()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "models/lstm_model.pt")
        patience_count = 0
    else:
        patience_count += 1

    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

    if patience_count >= LSTM_PATIENCE:
        print(f"  Early stopping at epoch {epoch}")
        break

# Evaluate on test set
model.load_state_dict(torch.load("models/lstm_model.pt", map_location=device))
model.eval()
test_dl = DataLoader(ReturnDataset(X_te, y_te), batch_size=256)
preds, actuals = [], []
with torch.no_grad():
    for xb, yb in test_dl:
        preds.append(model(xb.to(device)).cpu().numpy())
        actuals.append(yb.numpy())
preds = np.concatenate(preds)
actuals = np.concatenate(actuals)

rmse = np.sqrt(np.mean((actuals - preds) ** 2))
print(f"\nTest RMSE: {rmse:.6f}")

joblib.dump(scaler_feat, "models/scaler_lstm.pkl")
np.save("models/lstm_test_predictions.npy", np.stack([actuals, preds], axis=1))
print("Saved: models/lstm_model.pt, models/scaler_lstm.pkl, models/lstm_test_predictions.npy")
