
from pathlib import Path
import numpy as np
import pandas as pd

INPUT = Path("data/function_workloads/azure_2021_function_level_5min.csv")
OUTPUT = Path("data/function_workloads/function_ml_windows.csv")

HISTORY = 24       # 120 minutes of past observations
STRIDE = 12        # Move forward 60 minutes
HORIZON = 1        # Predict next 5-minute invocation count

df = pd.read_csv(INPUT)
df = df.sort_values(["app", "func", "window"])

rows = []

for (app, func), group in df.groupby(["app", "func"]):
    group = group.sort_values("window")
    counts = group["invocations"].to_numpy()
    windows = group["window"].to_numpy()

    for end in range(HISTORY, len(counts) - HORIZON + 1, STRIDE):
        history = counts[end - HISTORY:end]
        future = counts[end:end + HORIZON]

        row = {
            "app": app,
            "func": func,
            "target_window": int(windows[end]),
            "target": int(future.sum()),
            "history_mean": float(np.mean(history)),
            "history_std": float(np.std(history)),
            "history_max": int(np.max(history)),
            "history_sum": int(np.sum(history)),
            "history_nonzero": int(np.count_nonzero(history)),
        }

        for i, value in enumerate(history):
            row[f"lag_{HISTORY - i}"] = int(value)

        rows.append(row)

result = pd.DataFrame(rows)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)

print("ML dataset shape:", result.shape)
print("Applications:", result["app"].nunique())
print("Target:", "Next 5-minute invocation count")
print(result.head(3).to_string(index=False))
print("Saved to:", OUTPUT)
