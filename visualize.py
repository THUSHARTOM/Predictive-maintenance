import json
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import torch
import pandas as pd

from main import LSTMForecastMulti  # from the file above

# 1) load stats & config
with open("norm_stats.json", "r") as f:
    stats = json.load(f)
mean = stats["mean"]; std = stats["std"]
WINDOW  = stats["window"]
HORIZON = stats["horizon"]

# 2) load & preprocess (Kelvin -> °C)
df = pd.read_csv("temperature.csv", parse_dates=["Date"], dayfirst=True)
df.set_index("Date", inplace=True)
v_rawK = df["Vancouver"].dropna().astype(np.float32)
v_c = v_rawK - 273.15
full_idx = pd.date_range(v_c.index.min(), v_c.index.max(), freq="H")
v_c = v_c.reindex(full_idx).ffill().values.astype(np.float32)

# 3) normalize using TRAIN stats
normed = (v_c - mean) / std

# 4) choose a test slice and get one-shot forecast
test_start = int(0.8 * len(normed))
test_norm  = normed[test_start:]
test_raw   = v_c[test_start:]

start_idx = 100  # within the test split
hist_norm = test_norm[start_idx : start_idx + WINDOW]            # input window (normalized)
gt_raw    = test_raw[start_idx + WINDOW : start_idx + WINDOW + HORIZON]  # ground truth (raw °C)

# 5) load model and predict the full horizon once
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = LSTMForecastMulti(input_size=1, hidden_size=64, num_layers=1, horizon=HORIZON).to(device)
model.load_state_dict(torch.load("lstm_multi.pth", map_location=device))
model.eval()

x_inp = torch.from_numpy(hist_norm.astype(np.float32)).view(1, WINDOW, 1).to(device)
with torch.no_grad():
    pred_norm = model(x_inp).cpu().numpy().reshape(-1)  # shape [HORIZON]
pred_raw = pred_norm * std + mean

# 6) animation setup (reveal the precomputed forecast progressively)
fig, ax = plt.subplots(figsize=(12, 5))
line_hist,   = ax.plot(np.arange(WINDOW), test_raw[start_idx:start_idx+WINDOW],
                       label="History (Actual)", color="gray")
line_actual, = ax.plot([], [], label="Future (Actual)", color="blue")
line_pred,   = ax.plot([], [], label="Future (Predicted)", color="orange", linestyle="--")
sc_pred      = ax.scatter([], [], color="red",   marker="x", s=80, label="Pred")
sc_truth     = ax.scatter([], [], color="green", marker="o", s=80, label="Truth")

ax.set_xlim(0, WINDOW + HORIZON)
ax.set_ylim(min(v_c) - 2, max(v_c) + 2)
ax.set_xlabel("Timestep (relative)")
ax.set_ylabel("Temperature (°C)")
ax.set_title("LSTM One-shot 20-step Forecast")
ax.grid(True); ax.legend()

def init():
    line_actual.set_data([], [])
    line_pred.set_data([], [])
    sc_pred.set_offsets(np.empty((0,2)))
    sc_truth.set_offsets(np.empty((0,2)))
    return line_actual, line_pred, sc_pred, sc_truth

def update(frame):
    # x-axis indices for the future part
    fx = np.arange(WINDOW, WINDOW + frame + 1)
    # up to 'frame' inclusive
    fa = gt_raw[:frame+1]
    fp = pred_raw[:frame+1]

    line_actual.set_data(fx, fa)
    line_pred.set_data(fx, fp)

    if frame >= 0:
        sc_pred.set_offsets([[WINDOW + frame, fp[-1]]])
        sc_truth.set_offsets([[WINDOW + frame, fa[-1]]])

    return line_actual, line_pred, sc_pred, sc_truth

ani = animation.FuncAnimation(fig, update, frames=HORIZON-1,
                              init_func=init, interval=500, blit=False, repeat=False)

plt.tight_layout()
plt.show()
