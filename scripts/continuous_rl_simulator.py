
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd

DATA = Path("data/function_workloads")
RESULTS = Path("results/function_workloads")

SEED = 42
EPISODES = 50
ALPHA = 0.1
GAMMA = 0.95

CAPACITY = 80
TEST_START = 3228
HISTORY = 24
COLD_WEIGHT = 5.0
IDLE_WEIGHT = 1.0

ACTIONS = np.arange(10, 81, 10)

rng = np.random.default_rng(SEED)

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

assert np.all(np.diff(windows) == 1)
assert not workloads.isna().any().any()

split = np.searchsorted(windows, TEST_START)

active = counts > 0
active_counts = active.sum(axis=1)

# State: recent average number of active functions
def get_state(t):
    recent = active_counts[t-HISTORY:t].mean()

    return int(np.digitize(
        recent,
        [10, 20, 30, 40, 50, 60, 70]
    ))

# Q-table: eight states and eight actions
Q = np.zeros((8, len(ACTIONS)))

# Historical ranking uses only past observations
rankings = {}

for t in range(HISTORY, len(windows)):
    scores = counts[t-HISTORY:t].sum(axis=0)

    eligible = np.flatnonzero(scores > 0)

    rankings[t] = eligible[
        np.argsort(-scores[eligible], kind="stable")
    ]

# Simulated environment
def environment_step(t, budget):

    selected = rankings[t][:budget]

    warm_count = len(selected)

    warm_active = int(active[t, selected].sum())

    cold_count = int(active_counts[t] - warm_active)

    idle_count = warm_count - warm_active

    reward = -(
        COLD_WEIGHT * cold_count
        + IDLE_WEIGHT * idle_count
    )

    assert warm_count <= budget
    assert cold_count >= 0
    assert idle_count >= 0

    return reward, cold_count, warm_count, idle_count

# Train exclusively on historical windows
training_log = []

start = time.perf_counter()

for episode in range(EPISODES):

    epsilon = max(
        0.05,
        1.0 * (0.92 ** episode)
    )

    episode_reward = 0

    for t in range(HISTORY, split):

        state = get_state(t)

        if rng.random() < epsilon:
            action = int(rng.integers(len(ACTIONS)))
        else:
            action = int(np.argmax(Q[state]))

        budget = int(ACTIONS[action])

        reward, _, _, _ = environment_step(
            t, budget
        )

        # No bootstrap beyond the training period
        if t == split - 1:
            target = reward
        else:
            next_state = get_state(t + 1)

            target = (
                reward
                + GAMMA * np.max(Q[next_state])
            )

        Q[state, action] += ALPHA * (
            target - Q[state, action]
        )

        episode_reward += reward

    training_log.append({
        "episode": episode + 1,
        "epsilon": epsilon,
        "reward": episode_reward
    })

    if (episode + 1) % 10 == 0:
        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Reward: {episode_reward:.2f}",
            flush=True
        )

training_seconds = time.perf_counter() - start

# Freeze learned policy
frozen_Q = Q.copy()

np.save(
    RESULTS / "rl_q_table.npy",
    frozen_Q
)

pd.DataFrame(training_log).to_csv(
    RESULTS / "rl_training_log.csv",
    index=False
)

# Evaluate on held-out test windows
total_active = 0
total_cold = 0
total_warm = 0
total_idle = 0
decision_seconds = 0

details = []

for t in range(split, len(windows)):

    start = time.perf_counter()

    state = get_state(t)

    action = int(np.argmax(frozen_Q[state]))

    budget = int(ACTIONS[action])

    selected = rankings[t][:budget]

    decision_seconds += time.perf_counter() - start

    reward, cold, warm, idle = environment_step(
        t, budget
    )

    total_active += int(active_counts[t])
    total_cold += cold
    total_warm += warm
    total_idle += idle

    details.append({
        "window": int(windows[t]),
        "state": state,
        "budget": budget,
        "active": int(active_counts[t]),
        "cold": cold,
        "warm": warm,
        "idle_warm": idle,
        "reward": reward
    })

assert np.array_equal(Q, frozen_Q)

n_windows = len(windows) - split

summary = pd.DataFrame([{
    "policy": "Q-learning",
    "capacity": CAPACITY,
    "evaluation_windows": n_windows,
    "active_function_windows": total_active,
    "simulated_cold_starts": total_cold,
    "cold_start_rate": total_cold / total_active,
    "avg_warm_functions": total_warm / n_windows,
    "warm_capacity_utilization":
        total_warm / (n_windows * CAPACITY),
    "idle_warm_rate":
        total_idle / max(total_warm, 1),
    "estimated_penalty_ms": total_cold * 500,
    "training_seconds": training_seconds,
    "decision_overhead_ms":
        decision_seconds * 1000 / n_windows
}])

summary.to_csv(
    RESULTS / "continuous_rl_results.csv",
    index=False
)

pd.DataFrame(details).to_csv(
    RESULTS / "continuous_rl_details.csv",
    index=False
)

config = {
    "seed": SEED,
    "episodes": EPISODES,
    "learning_rate": ALPHA,
    "discount_factor": GAMMA,
    "cold_weight": COLD_WEIGHT,
    "idle_weight": IDLE_WEIGHT,
    "actions": ACTIONS.tolist(),
    "test_start": TEST_START,
    "history": HISTORY
}

with open(
    RESULTS / "rl_experiment_config.json", "w"
) as file:
    json.dump(config, file, indent=2)

print("\nLEARNED RESOURCE POLICY")

for state in range(8):
    print(
        "State:", state,
        "| Budget:",
        ACTIONS[np.argmax(frozen_Q[state])]
    )

print("\nRL SIMULATION RESULTS")
print(summary.T.to_string(header=False))

print("\nResults saved successfully.")
