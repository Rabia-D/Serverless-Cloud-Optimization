
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd

from llm_reasoning_constrained import get_llm_decision

DATA = Path("data/function_workloads")
RESULTS = Path("results/function_workloads")

CAPACITY = 80
IDLE_TIMEOUT = 3
DECISION_INTERVAL = 72
COLD_START_PENALTY_MS = 500

CACHE = RESULTS / "llm_constrained_decisions.jsonl"

# Load existing workload data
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

# Load existing LSTM predictions
path = RESULTS / "continuous_forecasts.csv"

if not path.exists():
    path = RESULTS / "continuous_forecasts.csv.gz"

forecasts = pd.read_csv(path)

test_start = forecasts["window"].min()
start_index = np.searchsorted(windows, test_start)
test_windows = windows[start_index:]

lstm = forecasts.pivot(
    index="window",
    columns=["app", "func"],
    values="lstm_prediction"
).reindex(
    index=test_windows,
    columns=workloads.columns
).to_numpy()

assert np.isfinite(lstm).all()
assert (lstm >= 0).all()
assert np.all(np.diff(windows) == 1)

# Load cached decisions for reproducibility
cached = {}

if CACHE.exists():
    with CACHE.open() as file:
        for line in file:
            record = json.loads(line)
            cached[record["window"]] = record

n_functions = counts.shape[1]

warm = np.zeros(n_functions, dtype=bool)
idle_age = np.zeros(n_functions, dtype=int)

budget = CAPACITY

total_active = 0
total_cold = 0
total_warm = 0
total_idle_warm = 0

llm_seconds = 0
allocation_seconds = 0
api_calls = 0
fallbacks = 0

history = []
decisions = []

print("Functions:", n_functions)
print("Test windows:", len(test_windows))
print("Maximum capacity:", CAPACITY)

for k, t in enumerate(range(start_index, len(windows))):

    # Expire idle environments
    warm &= idle_age < IDLE_TIMEOUT

    scores = lstm[k]

    # Request reasoning every six simulated hours
    if k % DECISION_INTERVAL == 0:

        recent = history[-DECISION_INTERVAL:]

        recent_active = sum(r["active"] for r in recent)
        recent_cold = sum(r["cold"] for r in recent)
        recent_warm = sum(r["warm"] for r in recent)
        recent_idle = sum(r["idle_warm"] for r in recent)

        state = {
            "total_functions": n_functions,
            "maximum_capacity": CAPACITY,
            "target_cold_start_rate": 0.05,
            "current_warm_functions": int(warm.sum()),
            "previous_budget": budget,
            "predicted_total_invocations": float(scores.sum()),
            "predicted_active_functions": int(
                (scores >= 0.5).sum()
            ),
            "recent_cold_start_rate":
                recent_cold / recent_active
                if recent_active else None,
            "recent_idle_warm_rate":
                recent_idle / recent_warm
                if recent_warm else None,
            "recent_average_active_functions":
                recent_active / len(recent)
                if recent else None
        }

        window = int(windows[t])

        if window in cached:

            record = cached[window]

            assert record["state"] == state, (
                "Cached state mismatch"
            )

        else:

            try:
                api_calls += 1

                decision = get_llm_decision(state)

                record = {
                    "window": window,
                    "state": state,
                    "status": "success",
                    **decision
                }

            except Exception as error:

                print(
                    "LLM request failed:",
                    type(error).__name__
                )

                record = {
                    "window": window,
                    "state": state,
                    "status": "fallback",
                    "warm_budget": budget,
                    "reasoning": "Retain previous budget.",
                    "latency_seconds": 0
                }

            with CACHE.open("a") as file:
                file.write(json.dumps(record) + "\n")

        budget = record["warm_budget"]

        assert 1 <= budget <= CAPACITY

        llm_seconds += record["latency_seconds"]

        if record["status"] == "fallback":
            fallbacks += 1

        decisions.append(record)

        print(
            f"Window {window} | "
            f"LLM budget: {budget} | "
            f"Status: {record['status']}",
            flush=True
        )

    # Allocate resources using LSTM predictions
    start = time.perf_counter()

    eligible = np.flatnonzero(scores > 0)

    ranked = eligible[
        np.argsort(-scores[eligible], kind="stable")
    ]

    previous_warm = warm.copy()

    warm[:] = False
    warm[ranked[:budget]] = True

    idle_age[warm & ~previous_warm] = 0

    assert warm.sum() <= budget

    allocation_seconds += time.perf_counter() - start

    # Reveal actual workload after allocation
    active = counts[t] > 0
    cold = active & ~warm

    active_count = int(active.sum())
    cold_count = int(cold.sum())
    warm_count = int(warm.sum())
    idle_count = int((warm & ~active).sum())

    total_active += active_count
    total_cold += cold_count
    total_warm += warm_count
    total_idle_warm += idle_count

    history.append({
        "window": int(windows[t]),
        "budget": budget,
        "active": active_count,
        "cold": cold_count,
        "warm": warm_count,
        "idle_warm": idle_count
    })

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
    warm[ranked[:budget]] = True

    assert warm.sum() <= budget

    allocation_seconds += time.perf_counter() - start

# Evaluate LLM-assisted policy
n_windows = len(test_windows)

evaluation = pd.read_csv(
    RESULTS / "continuous_forecast_evaluation.csv"
)

forecast_ms = float(
    evaluation.loc[
        (evaluation["model"] == "LSTM") &
        (evaluation["workload"] == "All"),
        "avg_inference_ms_per_window"
    ].iloc[0]
)

summary = pd.DataFrame([{
    "policy": "LSTM + Gemini (constrained)",
    "capacity": CAPACITY,
    "evaluation_windows": n_windows,
    "active_function_windows": total_active,
    "simulated_cold_starts": total_cold,
    "cold_start_rate": total_cold / total_active,
    "avg_warm_functions": total_warm / n_windows,
    "warm_capacity_utilization":
        total_warm / (n_windows * CAPACITY),
    "idle_warm_rate":
        total_idle_warm / max(total_warm, 1),
    "estimated_penalty_ms":
        total_cold * COLD_START_PENALTY_MS,
    "llm_decisions": len(decisions),
    "new_api_calls": api_calls,
    "fallbacks": fallbacks,
    "llm_total_seconds": llm_seconds,
    "llm_amortized_ms_per_window":
        llm_seconds * 1000 / n_windows,
    "forecast_overhead_ms": forecast_ms,
    "allocation_overhead_ms":
        allocation_seconds * 1000 / n_windows,
    "combined_measured_overhead_ms":
        forecast_ms +
        (allocation_seconds + llm_seconds)
        * 1000 / n_windows
}])

summary.to_csv(
    RESULTS / "continuous_llm_constrained_results.csv",
    index=False
)

pd.DataFrame(history).to_csv(
    RESULTS / "continuous_llm_constrained_details.csv",
    index=False
)

print("\nLLM-ASSISTED SIMULATION RESULTS")
print(summary.T.to_string(header=False))

print("\nResults saved successfully.")
