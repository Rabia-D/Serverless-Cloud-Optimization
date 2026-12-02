
from pathlib import Path
import numpy as np
import pandas as pd
import time

# Load the actual simulation function without
# rerunning the full experiments.
source = Path(
    "scripts/continuous_ml_simulator.py"
).read_text()

function_source = source.split(
    "def simulate(policy, capacity):"
)[1].split("# Compare all policies")[0]

env = {
    "np": np,
    "time": time,
    "IDLE_TIMEOUT": 3,
    "COLD_START_PENALTY_MS": 500
}

exec(
    "def simulate(policy, capacity):" + function_source,
    env
)

def run_test(workload, policy, capacity, predictions=None):

    counts = np.array(workload)

    env.update({
        "counts": counts,
        "windows": np.arange(len(counts)),
        "start_index": 0,
        "test_windows": np.arange(len(counts)),
        "lstm": np.array(predictions)
            if predictions is not None else None
    })

    return env["simulate"](policy, capacity)

tests = []

# Test 1: Empty workload
r = run_test([[0, 0], [0, 0]], "Reactive", 2)
assert r["simulated_cold_starts"] == 0
assert r["avg_warm_functions"] == 0
tests.append("Empty workload")

# Test 2: Repeated invocation remains warm
r = run_test([[1], [1], [1]], "Reactive", 1)
assert r["simulated_cold_starts"] == 1
tests.append("Warm resource retention")

# Test 3: Resource expires after three idle windows
r = run_test(
    [[1], [0], [0], [0], [1]],
    "Reactive", 1
)
assert r["simulated_cold_starts"] == 2
tests.append("Idle timeout expiration")

# Test 4: Capacity restriction
r = run_test(
    [[1, 1, 1], [1, 1, 1]],
    "Reactive", 1
)
assert r["simulated_cold_starts"] == 5
assert r["avg_warm_functions"] <= 1
tests.append("Capacity enforcement")

# Test 5: Perfect proactive predictions
r = run_test(
    [[1, 0], [0, 1]],
    "LSTM", 1,
    [[1, 0], [0, 1]]
)
assert r["simulated_cold_starts"] == 0
tests.append("Correct proactive allocation")

# Test 6: Incorrect predictions
r = run_test(
    [[1, 0], [0, 1]],
    "LSTM", 1,
    [[0, 1], [1, 0]]
)
assert r["simulated_cold_starts"] == 2
assert r["idle_warm_rate"] == 1
tests.append("Incorrect prediction handling")

# Test 7: Cold-start penalty calculation
assert r["estimated_penalty_ms"] == 1000
tests.append("Cold-start penalty calculation")

# Test 8: Multiple invocations in one function-window
r = run_test([[100]], "Reactive", 1)
assert r["simulated_cold_starts"] == 1
assert r["active_function_windows"] == 1
tests.append("Function-window counting")

# Save validation results
report = pd.DataFrame({
    "test": tests,
    "status": ["PASS"] * len(tests)
})

report.to_csv(
    "results/function_workloads/simulator_validation.csv",
    index=False
)

print(report.to_string(index=False))
print(f"\nAll {len(tests)} simulator tests passed.")
