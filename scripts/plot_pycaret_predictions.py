
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Load saved PyCaret predictions
df = pd.read_csv(
    "results/random_workloads/pycaret_predictions.csv"
)

actual = pd.to_numeric(df["target"], errors="raise")
predicted = pd.to_numeric(
    df["prediction_label"], errors="raise"
).clip(lower=0)

output_dir = Path("figures/pycaret")
output_dir.mkdir(parents=True, exist_ok=True)

# Figure 1: Actual vs predicted values
plt.figure(figsize=(11, 5))
plt.plot(actual.to_numpy(), label="Actual", linewidth=1.5)
plt.plot(
    predicted.to_numpy(),
    label="Random Forest Prediction",
    linewidth=1.5,
    alpha=0.8,
)
plt.xlabel("Test sample index")
plt.ylabel("Invocations per 5-minute window")
plt.title("Random Forest: Actual vs Predicted Invocations")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "actual_vs_predicted.png", dpi=300)
plt.close()

# Figure 2: Scatter plot
plt.figure(figsize=(6, 6))
plt.scatter(actual, predicted, alpha=0.4, s=15)
maximum = max(actual.max(), predicted.max(), 1)
plt.plot([0, maximum], [0, maximum], "k--")
plt.xlabel("Actual Invocations")
plt.ylabel("Predicted Invocations")
plt.title("Random Forest Prediction Accuracy")
plt.tight_layout()
plt.savefig(output_dir / "prediction_scatter.png", dpi=300)
plt.close()

# Figure 3: Prediction errors
errors = actual - predicted

plt.figure(figsize=(9, 5))
plt.hist(errors, bins=50)
plt.xlabel("Prediction Error (Actual - Predicted)")
plt.ylabel("Number of Samples")
plt.title("Random Forest Prediction Error Distribution")
plt.tight_layout()
plt.savefig(output_dir / "prediction_errors.png", dpi=300)
plt.close()

# Evaluate inactive and active workloads separately
inactive = actual == 0
active = actual > 0

print("Total test samples:", len(df))
print("Inactive samples:", inactive.sum())
print("Active samples:", active.sum())
print("Overall MAE:", round(np.abs(errors).mean(), 4))

if active.any():
    print(
        "Active-only MAE:",
        round(np.abs(errors[active]).mean(), 4)
    )

print("Figures saved to:", output_dir)

