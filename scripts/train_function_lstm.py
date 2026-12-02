
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Configuration
SEED = 42
EPOCHS = 5
BATCH_SIZE = 256
HIDDEN_SIZE = 32
LEARNING_RATE = 0.001

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

DATA = Path("data/function_workloads/function_ml_windows.csv")
RESULTS = Path("results/function_workloads")
RESULTS.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)

# Load existing sliding windows
df = pd.read_csv(DATA)
df = df.sort_values(["app", "func", "target_window"])

# Same chronological split as Random Forest
train_parts = []
test_parts = []

for _, group in df.groupby(["app", "func"]):
    split = int(len(group) * 0.8)
    train_parts.append(group.iloc[:split])
    test_parts.append(group.iloc[split:])

train = pd.concat(train_parts)
test = pd.concat(test_parts)

train = train.sort_values("target_window").reset_index(drop=True)
test = test.sort_values("target_window").reset_index(drop=True)

# Preserve chronological sequence
lag_cols = [f"lag_{i}" for i in range(24, 0, -1)]

# Log transformation reduces the effect of extreme spikes
def prepare(data):
    X = np.log1p(data[lag_cols].to_numpy(dtype=np.float32))
    y = np.log1p(data["target"].to_numpy(dtype=np.float32))

    return (
        torch.tensor(X).unsqueeze(-1),
        torch.tensor(y).unsqueeze(-1)
    )

X_train, y_train = prepare(train)
X_test, y_test = prepare(test)

loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Training samples:", len(train))
print("Testing samples:", len(test))

# LSTM forecasting model
class WorkloadLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=HIDDEN_SIZE,
            batch_first=True
        )

        self.output = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1, :])

model = WorkloadLSTM().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.MSELoss()

# Train model
start = time.perf_counter()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for X, y in loader:
        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        prediction = model(X)
        loss = criterion(prediction, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(X)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {total_loss / len(train):.4f}",
        flush=True
    )

training_time = time.perf_counter() - start

# Evaluate on unseen test data
model.eval()
predictions = []

start = time.perf_counter()

with torch.no_grad():
    for X in X_test.split(BATCH_SIZE):
        output = model(X.to(DEVICE))
        predictions.extend(output.cpu().numpy().flatten())

inference_time = time.perf_counter() - start

predicted = np.maximum(
    np.expm1(np.asarray(predictions, dtype=np.float64)),
    0
)

actual = test["target"].to_numpy()

# Compare against simple forecasting baselines
results = []

groups = {
    "All samples": np.ones(len(test), dtype=bool),
    "Active samples": actual > 0,
    "Idle samples": actual == 0,
    "Sudden activation": (test["lag_1"].to_numpy() == 0) & (actual > 0),
    "High demand": actual >= 100
}

forecasts = {
    "LSTM": predicted,
    "Last value": test["lag_1"].to_numpy(),
    "Zero baseline": np.zeros(len(test))
}

for group, mask in groups.items():
    if not mask.any():
        continue

    for name, forecast in forecasts.items():
        results.append({
            "workload": group,
            "samples": int(mask.sum()),
            "model": name,
            "MAE": mean_absolute_error(actual[mask], forecast[mask]),
            "RMSE": np.sqrt(
                mean_squared_error(actual[mask], forecast[mask])
            )
        })

summary = pd.DataFrame(results)

# Save predictions and experimental results
test["prediction_label"] = predicted

test.to_csv(
    RESULTS / "lstm_predictions.csv",
    index=False
)

summary.to_csv(
    RESULTS / "lstm_evaluation.csv",
    index=False
)

torch.save(
    model.cpu().state_dict(),
    RESULTS / "lstm_model.pt"
)

pd.DataFrame([{
    "device": str(DEVICE),
    "seed": SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "hidden_size": HIDDEN_SIZE,
    "learning_rate": LEARNING_RATE,
    "training_seconds": training_time,
    "inference_seconds": inference_time
}]).to_csv(RESULTS / "lstm_experiment_config.csv", index=False)

print("\nLSTM EVALUATION")
print(summary.to_string(index=False))
print("\nTraining time:", round(training_time, 2), "seconds")
print("Inference time:", round(inference_time, 4), "seconds")
print("\nResults saved to:", RESULTS)
