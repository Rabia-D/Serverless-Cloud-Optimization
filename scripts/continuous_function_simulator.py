
from pathlib import Path
import time
import numpy as np
import pandas as pd

DATA = Path(
    "data/function_workloads/azure_2021_function_level_5min.csv"
)
RESULTS = Path("results/function_workloads")

CAPACITIES = [10, 20, 40, 80]
IDLE_TIMEOUT = 3  # 15 minutes
COLD_START_PENALTY_MS = 500

# Load existing function-level workload data
df = pd.read_csv(DATA)

assert not df.duplicated(
    ["app", "func", "window"]
).any()

# Create a chronological workload matrix
workloads = df.pivot(
    index="window",
    columns=["app", "func"],
    values="invocations"
).sort_index()

assert not workloads.isna().any().any()
assert np.all(np.diff(workloads.index) == 1)

counts = workloads.to_numpy()
windows = workloads.index.to_numpy()

# Use the existing held-out forecasting period
predictions = pd.read_csv(
    RESULTS / "lstm_predictions.csv"
)

test_start = predictions["target_window"].min()
start_index = np.searchsorted(windows, test_start)

print("Functions:", counts.shape[1])
print("Total windows:", len(windows))
print("Test start:", test_start)
print("Continuous test windows:", len(windows) - start_index)

# Shared stateful simulation environment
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

        start = time.perf_counter()

        # Only use observations before the current window
        history = counts[max(0, t - 24):t]
        recent = history.sum(axis=0)

        # Expire idle warm environments
        warm &= idle_age < IDLE_TIMEOUT

        if policy == "Recent activity":

            eligible = np.flatnonzero(recent > 0)

            ranked = eligible[
                np.argsort(
                    -recent[eligible],
                    kind="stable"
                )
            ]

            selected = ranked[:capacity]

            previous_warm = warm.copy()
            warm[:] = False
            warm[selected] = True

            # Newly prewarmed environments
            idle_age[warm & ~previous_warm] = 0

        assert warm.sum() <= capacity

        decision_seconds += time.perf_counter() - start

        # Reveal actual workload after the decision
        active = counts[t] > 0
        cold = active & ~warm

        total_active += active.sum()
        total_cold += cold.sum()
        total_warm += warm.sum()
        total_idle_warm += (warm & ~active).sum()

        # Update environment state after execution
        idle_age[warm & ~active] += 1
        idle_age[active] = 0

        # Executed functions become candidates for retention
        candidates = np.flatnonzero(
            (warm & (idle_age < IDLE_TIMEOUT)) | active
        )

        # Prioritize functions active in the current window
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

    n_windows = len(windows) - start_index

    return {
        "policy": policy,
        "capacity": capacity,
        "idle_timeout_minutes": IDLE_TIMEOUT * 5,
        "evaluation_windows": n_windows,
        "active_function_windows": total_active,
        "simulated_cold_starts": total_cold,
        "cold_start_rate": total_cold / max(total_active, 1),
        "avg_warm_functions": total_warm / n_windows,
        "warm_capacity_utilization": (
            total_warm / (n_windows * capacity)
        ),
        "idle_warm_rate": (
            total_idle_warm / max(total_warm, 1)
        ),
        "estimated_penalty_ms": (
            total_cold * COLD_START_PENALTY_MS
        ),
        "decision_overhead_ms": (
            decision_seconds * 1000 / n_windows
        )
    }

# Run baseline experiments
results = []

for capacity in CAPACITIES:
    for policy in ["Reactive", "Recent activity"]:

        print(
            f"Running {policy}, capacity={capacity}",
            flush=True
        )

        results.append(simulate(policy, capacity))

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS / "continuous_baseline_results.csv",
    index=False
)

print("\nCONTINUOUS SIMULATION RESULTS")

print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nResults saved successfully.")
