import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import torch

from data_prep import TempDataset
from training import TempLSTM

# --- Load model and device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TempLSTM().to(device)
model.load_state_dict(torch.load("lstm_model.pth", weights_only=True))
model.eval()

# --- Load and normalize data
data = np.load("temperature_data.npy")
mean, std = data.mean(), data.std()
data = (data - mean) / std

seq_length = 60
num_future = 20
test_data = data[int(0.8 * len(data)):]
start_idx = 100

# --- Prepare initial series
initial_input = test_data[start_idx : start_idx + seq_length].tolist()
actual_future = test_data[start_idx + seq_length : start_idx + seq_length + num_future]
predicted_series = initial_input.copy()

# --- Set up figure
fig, ax = plt.subplots(figsize=(12, 5))
line_actual,    = ax.plot([], [], label="Actual",    color="blue")
line_predicted, = ax.plot([], [], label="Predicted", color="orange", linestyle="--")
scatter_pred    = ax.scatter([], [], color="red",    marker="x", s=100, label="Prediction")
scatter_true    = ax.scatter([], [], color="green",  marker="o", s=100, label="Ground Truth")

ax.set_xlim(0, seq_length + num_future)
ax.set_ylim(-3, 3)
ax.set_xlabel("Timestep (relative)")
ax.set_ylabel("Normalized Temperature")
ax.set_title("LSTM Prediction Animation")
ax.grid(True)
ax.legend()

def init():
    empty = np.empty((0, 2))
    line_actual.set_data([], [])
    line_predicted.set_data([], [])
    scatter_pred.set_offsets(empty)
    scatter_true.set_offsets(empty)
    return line_actual, line_predicted, scatter_pred, scatter_true

def update(frame):
    # 1) Predict next point
    inp = predicted_series[-seq_length:]
    t = torch.tensor(inp, dtype=torch.float32).view(1, seq_length, 1).to(device)
    with torch.no_grad():
        pred = model(t).cpu().item()
    predicted_series.append(pred)

    # 2) Build X and Y arrays
    x = np.arange(len(predicted_series))
    y_pred = np.array(predicted_series)
    y_act  = np.array(initial_input + actual_future[:frame+1].tolist())

    # 3) Truncate to same length
    L = min(len(x), len(y_act), len(y_pred))
    x, y_act, y_pred = x[:L], y_act[:L], y_pred[:L]

    # 4) Update lines
    line_actual.set_data(x, y_act)
    line_predicted.set_data(x, y_pred)

    # 5) Update scatters
    if frame < len(actual_future):
        scatter_pred.set_offsets([[seq_length + frame, pred]])
        scatter_true.set_offsets([[seq_length + frame, actual_future[frame]]])
    else:
        empty = np.empty((0, 2))
        scatter_pred.set_offsets(empty)
        scatter_true.set_offsets(empty)

    return line_actual, line_predicted, scatter_pred, scatter_true

ani = animation.FuncAnimation(
    fig,
    update,
    frames= num_future,
    init_func= init,
    interval=500,
    blit=False,        # you can switch this to True once init_func is working
    repeat=False
)

plt.tight_layout()
plt.show()
