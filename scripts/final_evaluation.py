
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS = Path("results/function_workloads")

files = [
    "continuous_ml_policy_results.csv",
    "lstm_matched_budget_results.csv",
    "continuous_llm_results.csv",
    "continuous_llm_constrained_results.csv",
    "continuous_rl_results.csv",
    "continuous_rl_v2_results.csv"
]

frames = []

for filename in files:
    df = pd.read_csv(RESULTS / filename)
    df["source_file"] = filename
    frames.append(df)
    print(f"Loaded {filename}: {len(df)} configurations")

results = pd.concat(frames, ignore_index=True)

# Validate common evaluation conditions
assert (results["evaluation_windows"] == 804).all()
assert (results["active_function_windows"] == 24199).all()

# Validate metric consistency
assert np.allclose(
    results["cold_start_rate"],
    results["simulated_cold_starts"] /
    results["active_function_windows"]
)

assert results["cold_start_rate"].between(0, 1).all()
assert results["idle_warm_rate"].between(0, 1).all()

assert (
    results["avg_warm_functions"] <= results["capacity"]
).all()

assert np.allclose(
    results["estimated_penalty_ms"],
    results["simulated_cold_starts"] * 500
)

# Standardized presentation metrics
results["cold_start_percent"] = (
    results["cold_start_rate"] * 100
)

results["idle_warm_percent"] = (
    results["idle_warm_rate"] * 100
)

results["warm_reduction_vs_80_percent"] = (
    (80 - results["avg_warm_functions"]) / 80 * 100
)

# Save comprehensive results
results.to_csv(
    RESULTS / "final_all_policy_results.csv",
    index=False
)

# Select primary research configurations
primary = results[
    (
        (results["source_file"] ==
         "continuous_ml_policy_results.csv") &
        (results["capacity"] == 80)
    ) |
    (
        results["source_file"].isin([
            "continuous_llm_results.csv",
            "continuous_llm_constrained_results.csv",
            "continuous_rl_results.csv"
        ])
    ) |
    (
        results["policy"] ==
        "Q-learning V2 (weight=5)"
    )
].copy()

columns = [
    "policy",
    "capacity",
    "simulated_cold_starts",
    "cold_start_percent",
    "avg_warm_functions",
    "idle_warm_percent",
    "warm_reduction_vs_80_percent",
    "estimated_penalty_ms"
]

primary[columns].to_csv(
    RESULTS / "final_primary_comparison.csv",
    index=False
)

print("\nAll metric consistency checks passed.")
print("Total configurations:", len(results))

print("\nFINAL PRIMARY COMPARISON")
print(primary[columns].round(4).to_string(index=False))

print("\nResults saved successfully.")
