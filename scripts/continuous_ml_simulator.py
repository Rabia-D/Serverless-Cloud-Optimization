
from pathlib import Path
import time
import numpy as np
import pandas as pd

DATA = Path("data/function_workloads")
RESULTS = Path("results/function_workloads")

CAPACITIES = [10, 20, 40, 80]
IDLE_TIMEOUT = 3
COLD_START_PENALTY_MS = 500

# Load Databricks aggregated workload
df = pd.read_csv(
    DATA / "azure_2021_function_level_5min.csv"
)

workloads = df.pivot(
    index="window",
    columns=["app", "func"],
    values="invocations"
).sort_index()

counts = workloads.to_numpy()
windows = workloads.index.to_numpy()

# Load continuous forecasts
path = RESULTS / "continuous_forecasts.csv"

if not path.exists():
    path = RESULTS / "continuous_forecasts.csv.gz"

forecasts = pd.read_csv(path)

test_start = forecasts["window"].min()
start_index = np.searchsorted(windows, test_start)
test_windows = windows[start_index:]

# Align forecasts with workload matrix
def prediction_matrix(column):
    matrix = forecasts.pivot(
        index="window",
        columns=["app", "func"],
        values=column
    ).reindex(
        index=test_windows,
        columns=workloads.columns
    )

    assert not matrix.isna().any().any()

    return matrix.to_numpy()

rf = prediction_matrix("rf_prediction")
lstm = prediction_matrix("lstm_prediction")

actual = prediction_matrix("actual")

assert np.array_equal(actual, counts[start_index:])
assert np.all(np.diff(windows) == 1)
assert np.isfinite(rf).all()
assert np.isfinite(lstm).all()
assert (rf >= 0).all()
assert (lstm >= 0).all()

print("Forecast alignment verified.")
print("Functions:", counts.shape[1])
print("Evaluation windows:", len(test_windows))

# Shared simulation environment
def simulate(policy, capacity):

    n_functions = counts.shape[1]

    warm = np.zeros(n_functions, dtype=bool)
    idle_age = np.zeros(n_functions, dtype=int)

    total_active = 0
    total_cold = 0
    total_warm = 0
    total_idle_warm = 0
    decision_seconds = 0

    for t in range(start_index, len(windows)):

        k = t - start_index
        start = time.perf_counter()

        # Expire idle environments
        warm &= idle_age < IDLE_TIMEOUT

        # Allocation scores use historical information only
        scores = None

        if policy == "Recent activity":
            scores = counts[t-24:t].sum(axis=0)

        elif policy == "Random Forest":
            scores = rf[k]

        elif policy == "LSTM":
            scores = lstm[k]

        # Proactive resource allocation
        if scores is not None:

            eligible = np.flatnonzero(scores > 0)

            ranked = eligible[
                np.argsort(
                    -scores[eligible],
                    kind="stable"
                )
            ]

            previous_warm = warm.copy()

            warm[:] = False
            warm[ranked[:capacity]] = True

            idle_age[warm & ~previous_warm] = 0

        assert warm.sum() <= capacity

        decision_seconds += time.perf_counter() - start

        # Reveal actual workload after allocation
        active = counts[t] > 0
        cold = active & ~warm

        total_active += active.sum()
        total_cold += cold.sum()
        total_warm += warm.sum()
        total_idle_warm += (warm & ~active).sum()

        # Update resource state after execution
        start = time.perf_counter()

        idle_age[warm & ~active] += 1
        idle_age[active] = 0

        candidates = np.flatnonzero(
            (warm & (idle_age < IDLE_TIMEOUT)) | active
        )

        ranked = sorted(
            candidates,
            key=lambda i: (
                not active[i],
                idle_age[i],
                -counts[t, i],
                i
            )
        )

        warm[:] = False
        warm[ranked[:capacity]] = True

        assert warm.sum() <= capacity

        decision_seconds += time.perf_counter() - start

    n_windows = len(test_windows)

    assert total_cold <= total_active
    assert total_warm <= n_windows * capacity
    assert total_idle_warm <= total_warm

    return {
        "policy": policy,
        "capacity": capacity,
        "idle_timeout_minutes": IDLE_TIMEOUT * 5,
        "evaluation_windows": n_windows,
        "active_function_windows": total_active,
        "simulated_cold_starts": total_cold,
        "cold_start_rate": total_cold / max(total_active, 1),
        "avg_warm_functions": total_warm / n_windows,
        "warm_capacity_utilization":
            total_warm / (n_windows * capacity),
        "idle_warm_rate":
            total_idle_warm / max(total_warm, 1),
        "estimated_penalty_ms":
            total_cold * COLD_START_PENALTY_MS,
        "allocation_overhead_ms":
            decision_seconds * 1000 / n_windows
    }

# Compare all policies
results = []

policies = [
    "Reactive",
    "Recent activity",
    "Random Forest",
    "LSTM"
]

for capacity in CAPACITIES:
    for policy in policies:

        print(
            f"Running {policy}, capacity={capacity}",
            flush=True
        )

        results.append(simulate(policy, capacity))

summary = pd.DataFrame(results)

# Verify previous baseline results are reproduced
previous = pd.read_csv(
    RESULTS / "continuous_baseline_results.csv"
)

baseline = summary[
    summary["policy"].isin(
        ["Reactive", "Recent activity"]
    )
]

comparison = baseline.merge(
    previous,
    on=["policy", "capacity"],
    suffixes=("_new", "_old"),
    validate="one_to_one"
)

assert len(comparison) == 8

assert np.array_equal(
    comparison["simulated_cold_starts_new"],
    comparison["simulated_cold_starts_old"]
)

print("\nPrevious baseline cold-start counts reproduced.")

# Add measured forecasting overhead separately
evaluation = pd.read_csv(
    RESULTS / "continuous_forecast_evaluation.csv"
)

inference = evaluation[
    evaluation["workload"] == "All"
].set_index("model")[
    "avg_inference_ms_per_window"
].to_dict()

summary["forecast_overhead_ms"] = (
    summary["policy"].map(inference).fillna(0)
)

summary["combined_measured_overhead_ms"] = (
    summary["allocation_overhead_ms"]
    + summary["forecast_overhead_ms"]
)

summary.to_csv(
    RESULTS / "continuous_ml_policy_results.csv",
    index=False
)

print("\nCONTINUOUS ML/DL POLICY RESULTS")

print(summary[[
    "policy",
    "capacity",
    "simulated_cold_starts",
    "cold_start_rate",
    "avg_warm_functions",
    "idle_warm_rate",
    "combined_measured_overhead_ms"
]].to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nResults saved successfully.")
