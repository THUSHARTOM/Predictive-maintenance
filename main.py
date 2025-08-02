import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json

# ---------------- config ----------------
WINDOW  = 24     # hours of history
HORIZON = 20     # steps to predict
BATCH   = 64
EPOCHS  = 120
LR      = 1e-4
# ---------------------------------------

class LSTMForecastMulti(nn.Module):
    """LSTM -> last hidden -> Linear -> vector of length HORIZON."""
    def __init__(self, input_size=1, hidden_size=64, num_layers=1, horizon=HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)        # [B, T, H]
        out    = out[:, -1, :]       # [B, H]
        return self.fc(out)          # [B, HORIZON]

class TempDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()
    def __len__(self):  return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

def create_dataset_multistep(series, window=WINDOW, horizon=HORIZON):
    """series: 1D pandas Series (already normalized)."""
    data = series.values.astype(np.float32)
    N = len(data) - window - horizon + 1
    X = np.zeros((N, window, 1), dtype=np.float32)
    y = np.zeros((N, horizon),   dtype=np.float32)
    for i in range(N):
        X[i, :, 0] = data[i:i+window]
        y[i, :]    = data[i+window:i+window+horizon]
    return X, y

def train():
    # ---- load & preprocess (Kelvin -> °C) ----
    df = pd.read_csv("temperature.csv", parse_dates=["Date"], dayfirst=True)
    df.set_index("Date", inplace=True)
    v_rawK = df["Portland"].dropna().astype(np.float32)
    v_c = v_rawK - 273.15

    # regular hourly index
    full_idx = pd.date_range(v_c.index.min(), v_c.index.max(), freq="H")
    v_c = v_c.reindex(full_idx).ffill()

    # compute train/val split ON THE SERIES (time order)
    split_point = int(0.8 * len(v_c))
    train_series = v_c.iloc[:split_point]
    val_series   = v_c.iloc[split_point:]

    # normalize using TRAIN stats only
    mean, std = train_series.mean(), train_series.std()
    v_norm = (v_c - mean) / std

    # build (X, y) from the WHOLE normalized series, then split by windows
    X, y = create_dataset_multistep(v_norm, window=WINDOW, horizon=HORIZON)
    split_windows = int(0.8 * len(y))
    X_train, X_val = X[:split_windows], X[split_windows:]
    y_train, y_val = y[:split_windows], y[split_windows:]

    train_ds = TempDataset(X_train, y_train)
    val_ds   = TempDataset(X_val,   y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False)

    # ---- model / opt / loss ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = LSTMForecastMulti(input_size=1, hidden_size=64, num_layers=1, horizon=HORIZON).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    lossfn = nn.MSELoss()

    best_val = float("inf")
    patience, bad = 10, 0  # early stopping

    for epoch in range(1, EPOCHS + 1):
        # train
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = lossfn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item()
        tr_loss /= max(1, len(train_loader))

        # validate
        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_loss += lossfn(model(xb), yb).item()
        va_loss /= max(1, len(val_loader))

        print(f"Epoch {epoch:3d}/{EPOCHS}  Train MSE: {tr_loss:.4f}  Val MSE: {va_loss:.4f}")

        # early stop
        if va_loss + 1e-6 < best_val:
            best_val, bad = va_loss, 0
            torch.save(model.state_dict(), "lstm_multi.pth")
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break

    # save stats and config
    with open("norm_stats.json", "w") as f:
        json.dump({"mean": float(mean), "std": float(std), "window": WINDOW, "horizon": HORIZON}, f)
    print("Saved best model to lstm_multi.pth and stats to norm_stats.json")

if __name__ == "__main__":
    train()
