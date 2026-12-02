
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

DATA = Path("data/function_workloads")
RESULTS = Path("results/function_workloads")

SEED = 42
HISTORY = 24
BATCH_SIZE = 1024

# Load existing feature-engineered data
df = pd.read_csv(DATA / "function_tsfresh.csv")

df = df.sort_values(["app", "func", "target_window"])

train_parts = []

for _, group in df.groupby(["app", "func"]):
    split = int(len(group) * 0.8)
    train_parts.append(group.iloc[:split])

train = pd.concat(train_parts)

features = [
    c for c in df.columns
    if c not in ["app", "func", "target_window", "target"]
]

lag_cols = [f"lag_{i}" for i in range(24, 0, -1)]

# Load verified Databricks aggregated dataset
raw = pd.read_csv(
    DATA / "azure_2021_function_level_5min.csv"
)

workloads = raw.pivot(
    index="window",
    columns=["app", "func"],
    values="invocations"
).sort_index()

assert not workloads.isna().any().any()
assert np.all(np.diff(workloads.index) == 1)

counts = workloads.to_numpy(dtype=np.float64)
windows = workloads.index.to_numpy()

old_predictions = pd.read_csv(
    RESULTS / "lstm_predictions.csv"
)

test_start = old_predictions["target_window"].min()
start_index = np.searchsorted(windows, test_start)

assert train["target_window"].max() < test_start

print("Training samples:", len(train))
print("Test start:", test_start)
print("Functions:", counts.shape[1])
print("Test windows:", len(windows) - start_index)

# Reproduce historical feature calculations
def build_features(x):
    f = pd.DataFrame({
        "history_mean": x.mean(axis=1),
        "history_std": x.std(axis=1),
        "history_max": x.max(axis=1),
        "history_sum": x.sum(axis=1),
        "history_nonzero": (x > 0).sum(axis=1)
    })

    for i, col in enumerate(lag_cols):
        f[col] = x[:, i]

    f["invocations__sum_values"] = x.sum(axis=1)
    f["invocations__median"] = np.median(x, axis=1)
    f["invocations__mean"] = x.mean(axis=1)
    f["invocations__length"] = x.shape[1]
    f["invocations__standard_deviation"] = x.std(axis=1)
    f["invocations__variance"] = x.var(axis=1)
    f["invocations__root_mean_square"] = np.sqrt(
        (x ** 2).mean(axis=1)
    )
    f["invocations__maximum"] = x.max(axis=1)
    f["invocations__absolute_maximum"] = np.abs(x).max(axis=1)
    f["invocations__minimum"] = x.min(axis=1)

    return f

# Verify feature compatibility before training
sample = train.sample(
    n=min(2000, len(train)),
    random_state=SEED
)

sample_x = sample[lag_cols].to_numpy()
recreated = build_features(sample_x)

# Check whether original history_std uses sample std
if not np.allclose(
    recreated["history_std"],
    sample["history_std"]
):
    STD_DDOF = 1
else:
    STD_DDOF = 0

recreated["history_std"] = sample_x.std(
    axis=1, ddof=STD_DDOF
)

for col in features:
    assert np.allclose(
        recreated[col].to_numpy(),
        sample[col].to_numpy(),
        rtol=1e-5,
        atol=1e-6
    ), f"Feature mismatch: {col}"

print("All historical features verified.")

# Refit Random Forest using historical training data
print("Training Random Forest...", flush=True)

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=SEED,
    n_jobs=-1
)

start = time.perf_counter()

rf.fit(train[features], train["target"])

rf_training_time = time.perf_counter() - start

joblib.dump(
    rf,
    RESULTS / "continuous_rf_model.joblib",
    compress=3
)

print("RF training seconds:", round(rf_training_time, 2))

# Load previously trained LSTM
class WorkloadLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=32,
            batch_first=True
        )
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1, :])

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

lstm = WorkloadLSTM()

lstm.load_state_dict(
    torch.load(
        RESULTS / "lstm_model.pt",
        map_location="cpu",
        weights_only=True
    )
)

lstm = lstm.to(device)
lstm.eval()

# Generate consecutive five-minute forecasts
rf_predictions = []
lstm_predictions = []
actuals = []

rf_seconds = 0
lstm_seconds = 0

for t in range(start_index, len(windows)):

    # Only use the preceding 24 observations
    history = counts[t-HISTORY:t].T

    X = build_features(history)

    X["history_std"] = history.std(
        axis=1, ddof=STD_DDOF
    )

    start = time.perf_counter()

    rf_pred = np.maximum(
        rf.predict(X[features]), 0
    )

    rf_seconds += time.perf_counter() - start

    start = time.perf_counter()

    X_lstm = torch.tensor(
        np.log1p(history).astype(np.float32)
    ).unsqueeze(-1).to(device)

    with torch.no_grad():
        output = lstm(X_lstm).cpu().numpy().flatten()

    lstm_pred = np.maximum(
        np.expm1(output.astype(np.float64)), 0
    )

    lstm_seconds += time.perf_counter() - start

    rf_predictions.append(rf_pred)
    lstm_predictions.append(lstm_pred)
    actuals.append(counts[t])

    if (t - start_index + 1) % 100 == 0:
        print(
            "Completed windows:",
            t - start_index + 1,
            flush=True
        )

# Save continuous predictions
function_keys = workloads.columns.to_frame(index=False)

n_windows = len(windows) - start_index
n_functions = counts.shape[1]

output = pd.DataFrame({
    "window": np.repeat(windows[start_index:], n_functions),
    "app": np.tile(function_keys["app"], n_windows),
    "func": np.tile(function_keys["func"], n_windows),
    "actual": np.asarray(actuals).flatten(),
    "rf_prediction": np.asarray(rf_predictions).flatten(),
    "lstm_prediction": np.asarray(lstm_predictions).flatten()
})

assert len(output) == n_windows * n_functions
assert not output.duplicated(["app", "func", "window"]).any()
assert not output.isna().any().any()

output.to_csv(
    RESULTS / "continuous_forecasts.csv",
    index=False
)

# Evaluate forecasting performance
metrics = []

for model, col, seconds in [
    ("Random Forest", "rf_prediction", rf_seconds),
    ("LSTM", "lstm_prediction", lstm_seconds)
]:
    for group, subset in [
        ("All", output),
        ("Active", output[output["actual"] > 0]),
        ("Idle", output[output["actual"] == 0])
    ]:
        metrics.append({
            "model": model,
            "workload": group,
            "samples": len(subset),
            "MAE": mean_absolute_error(
                subset["actual"], subset[col]
            ),
            "RMSE": np.sqrt(mean_squared_error(
                subset["actual"], subset[col]
            )),
            "avg_inference_ms_per_window":
                seconds * 1000 / n_windows
        })

summary = pd.DataFrame(metrics)

summary.to_csv(
    RESULTS / "continuous_forecast_evaluation.csv",
    index=False
)

print("\nCONTINUOUS FORECAST EVALUATION")
print(summary.to_string(index=False))
print("\nTotal forecast records:", len(output))
print("Results saved successfully.")
