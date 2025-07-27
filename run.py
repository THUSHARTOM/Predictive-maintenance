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

# Generate synthetic data
np.random.seed(0)
t = np.arange(0, 1036800 * 5, 5)
data = 20 + 10 * np.sin(2 * np.pi * t / 86400) + np.random.normal(scale=0.5, size=len(t))  # daily cycle + noise
np.save("temperature_data.npy", data)


# Normalize
data = (data - np.mean(data)) / np.std(data)

# Split
train_data = data[:int(0.8 * len(data))]
test_data = data[int(0.8 * len(data)):]
print("Data generated and normalized.")

# Create datasets
seq_length = 60  # 5 mins history
train_dataset = TempDataset(train_data, seq_length)
test_dataset = TempDataset(test_data, seq_length)

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# Init model
model = TempLSTM().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Train
train(model, train_loader, criterion, optimizer, epochs=10)
