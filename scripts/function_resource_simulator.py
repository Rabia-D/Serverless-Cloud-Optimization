from pathlib import Path
import pandas as pd

# Load existing function-level predictions and workload data
RESULTS = Path("results/function_workloads")

df = pd.read_csv(RESULTS / "pycaret_predictions.csv")

workloads = pd.read_csv(
    "data/function_workloads/azure_2021_function_level_5min.csv"
)

# Experimental resource limits
CAPACITIES = [10, 20, 40, 80]
COLD_START_PENALTY_MS = 500

# Check for duplicate function-window records
assert not df.duplicated(
    ["app", "func", "target_window"]
).any()

# Use only historical data for the static policy
test_start = df["target_window"].min()

historical = workloads[
    workloads["window"] < test_start
]

static_scores = (
    historical.groupby(["app", "func"])["invocations"]
    .sum()
    .reset_index(name="static_score")
)

df = df.merge(
    static_scores,
    on=["app", "func"],
    how="left",
    validate="many_to_one"
)

df["static_score"] = df["static_score"].fillna(0)

# Compare four resource allocation policies
policies = {
    "Static": "static_score",
    "Recent activity": "history_sum",
    "Last value": "lag_1",
    "Random Forest": "prediction_label"
}

results = []

for capacity in CAPACITIES:
    for policy, score_column in policies.items():

        total_active = 0
        total_cold = 0
        total_warm = 0
        total_idle_warm = 0
        total_invocations = 0
        warm_invocations = 0

        for window, group in df.groupby("target_window"):

            group = group.copy()

            # Rank functions using information available
            # before the target window
            ranked = group.sort_values(
                [score_column, "app", "func"],
                ascending=[False, True, True]
            )

            selected = ranked.head(capacity)

            group["warm"] = group.index.isin(
                selected.index
            )

            active = group["target"] > 0

            # One cold-start proxy per active function
            # that was not selected for prewarming
            cold = active & ~group["warm"]

            idle_warm = ~active & group["warm"]

            total_active += active.sum()
            total_cold += cold.sum()
            total_warm += group["warm"].sum()
            total_idle_warm += idle_warm.sum()

            total_invocations += group["target"].sum()

            warm_invocations += group.loc[
                group["warm"], "target"
            ].sum()

        windows = df["target_window"].nunique()

        results.append({
            "policy": policy,
            "capacity": capacity,
            "active_function_windows": total_active,
            "simulated_cold_starts": total_cold,
            "cold_start_rate": total_cold / total_active,
            "avg_warm_functions": total_warm / windows,
            "idle_warm_rate": total_idle_warm / total_warm,
            "invocation_coverage": (
                warm_invocations / total_invocations
            ),
            "estimated_penalty_ms": (
                total_cold * COLD_START_PENALTY_MS
            )
        })

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS / "function_policy_comparison.csv",
    index=False
)

print("\nFUNCTION-LEVEL RESOURCE ALLOCATION")
print("Functions:", df[["app", "func"]].drop_duplicates().shape[0])
print("Evaluation windows:", df["target_window"].nunique())

print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nResults saved to:")
print(RESULTS / "function_policy_comparison.csv")