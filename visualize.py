import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt

from data_prep import TempDataset
from training import train, TempLSTM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
assert torch.cuda.is_available(), "CUDA not available!"

data = np.load("temperature_data.npy")

# Normalize
data = (data - np.mean(data)) / np.std(data)

seq_length = 60  # 5 mins history
test_data = data[int(0.8 * len(data)):]
test_dataset = TempDataset(test_data, seq_length)

start_idx = 100
input_seq = torch.tensor(test_data[start_idx : start_idx + seq_length], dtype=torch.float32)
target_value = torch.tensor(test_data[start_idx + seq_length], dtype=torch.float32)

input_tensor = torch.tensor(input_seq, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)


# Predict
model = TempLSTM().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
model.load_state_dict(torch.load("lstm_model.pth"))
model.to(device)
model.eval()
with torch.no_grad():
    predicted = model(input_tensor).cpu().item()

# Plot the sequence used for prediction
x_axis = np.arange(len(input_seq) + 1)  # includes predicted point

# Extend the input sequence with the predicted point for plotting
predicted_series = list(input_seq) + [predicted]
actual_series = list(input_seq) + [target_value]

plt.figure(figsize=(12, 5))
plt.plot(x_axis, actual_series, label="Actual", color="blue")
plt.plot(x_axis, predicted_series, label="Predicted", color="orange", linestyle="--")

# Mark the prediction point
plt.scatter(len(input_seq), predicted, color="red", marker="x", s=100, label="Prediction")
plt.scatter(len(input_seq), target_value, color="green", marker="o", s=100, label="Ground Truth")

plt.title("Temperature Prediction at Specific Time")
plt.xlabel("Timestep (relative)")
plt.ylabel("Normalized Temperature")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
