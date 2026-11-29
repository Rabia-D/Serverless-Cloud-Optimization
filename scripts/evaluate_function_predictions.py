from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

RESULTS = Path("results/function_workloads")

df = pd.read_csv(RESULTS / "pycaret_predictions.csv")

# Separate workloads by invocation behavior
groups = {
    "All samples": df,
    "Active samples": df[df["target"] > 0],
    "Idle samples": df[df["target"] == 0],
    "Sudden activation": df[
        (df["lag_1"] == 0) & (df["target"] > 0)
    ],
    "High demand": df[df["target"] >= 100]
}

results = []

# Compare prediction errors for each workload group
for name, group in groups.items():

    if len(group) == 0:
        continue

    actual = group["target"]

    predictions = {
        "Random Forest": group["prediction_label"],
        "Last value": group["lag_1"],
        "Zero baseline": np.zeros(len(group))
    }

    for model, pred in predictions.items():

        results.append({
            "workload": name,
            "samples": len(group),
            "model": model,
            "MAE": mean_absolute_error(actual, pred),
            "RMSE": np.sqrt(
                mean_squared_error(actual, pred)
            )
        })

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS / "workload_evaluation.csv",
    index=False
)

print(summary.to_string(index=False))
print("\nWorkload evaluation saved.")