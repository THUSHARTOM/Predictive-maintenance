# Predictive Maintenance – LSTM-based Temperature Forecasting

A lightweight PyTorch-based project for modeling and forecasting temperature time series using LSTM networks. This showcases synthetic temperature generation, training, inference, visualization, and animated multi-step predictions.

---

## 🚀 Project Overview

This repository implements a prototype for **predictive maintenance using temperature data**, featuring:

- Synthetic temperature series generation (daily sinusoidal variations with noise)
- Normalization and persistence of generated data for easy reuse
- An LSTM-based PyTorch model to predict the next temperature value based on a history window
- GPU-enabled training and inference
- Visualization tools: static plotting and animated multi-step predictions with error highlights

---

## ⚙️ Requirements

Python 3.10+, tested on Windows. Use a GPU if available for faster training.

| Package         | Version       |
|----------------|----------------|
| `torch`        | ≥ 2.3.0 (CUDA 12.1 build) |
| `torchvision`  | compatible with `torch` |
| `numpy`        | ≥ 1.23 |
| `matplotlib`   | ≥ 3.6 |
| `scipy` (optional for future extension) |

Install via:

```bash
pip install torch torchvision numpy matplotlib
```

# 🧪 Getting Started
## 1. Generate or load synthetic data

In training script
`
if os.path.exists("temperature_data.npy"):
    data = np.load("temperature_data.npy")
else:
    data = generate_synthetic_temp(...)
    np.save("temperature_data.npy", data)
`

## 2. Train the model
train/train.py
`
python train.py --epochs 10 --seq_length 60
`
After training
`
torch.save(model.state_dict(), "lstm_model.pth")
`

## 3. Run static visualization (one-step forecast)

python visualize.py
This displays a plot of the past sequence, prediction, and ground truth at a specific time.

## 4. Run animated multi-step forecast

python anim_visualize.py
This further forecasts 10 future steps, updates the input sequence recursively, and animates predictions vs. actual values every 0.5 seconds.

# 🔧 Extending the Project
Add validation split & early stopping: track validation loss to avoid overfitting.

Improve forecasting:

- Add time-of-day features (sin/cos)
- Increase LSTM capacity or use GRU/BiLSTM
- Implement scheduled sampling or direct multi-step output to prevent drift in chained prediction
- Save inference results: output predicted values to CSV or plot real unnormalized temperatures (denormalizing using stored mean/std).
