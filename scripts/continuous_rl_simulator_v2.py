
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
IDLE_TIMEOUT = 3

ACTIONS = np.arange(10, 81, 10)
COLD_WEIGHTS = [2, 5, 10]

# Load workload data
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
n_functions = counts.shape[1]

# Calculate historical workload states
recent = np.zeros(len(windows))

for t in range(HISTORY, len(windows)):
    recent[t] = active_counts[t-HISTORY:t].mean()

# Thresholds derived exclusively from training data
thresholds = np.quantile(
    recent[HISTORY:split],
    [0.2, 0.4, 0.6, 0.8]
)

demand_states = np.digitize(recent, thresholds)

# Historical rankings
rankings = {}

for t in range(HISTORY, len(windows)):
    scores = counts[t-HISTORY:t].sum(axis=0)

    eligible = np.flatnonzero(scores > 0)

    rankings[t] = eligible[
        np.argsort(-scores[eligible], kind="stable")
    ]

# State combines workload demand and warm occupancy
def get_state(t, warm):

    demand = int(demand_states[t])

    occupancy = int(np.digitize(
        warm.sum(), [20, 40, 60]
    ))

    return demand * 4 + occupancy


# Stateful resource allocation environment
def environment_step(t, budget, warm, idle_age):

    warm &= idle_age < IDLE_TIMEOUT

    previous_warm = warm.copy()

    selected = rankings[t][:budget]

    warm[:] = False
    warm[selected] = True

    idle_age[warm & ~previous_warm] = 0

    # Observe actual workload after allocation
    current_active = active[t]

    cold = int((current_active & ~warm).sum())
    warm_count = int(warm.sum())
    idle = int((warm & ~current_active).sum())

    assert warm_count <= budget

    # Update retained resources
    idle_age[warm & ~current_active] += 1
    idle_age[current_active] = 0

    candidates = np.flatnonzero(
        (warm & (idle_age < IDLE_TIMEOUT))
        | current_active
    )

    ranked = sorted(
        candidates,
        key=lambda i: (
            not current_active[i],
            idle_age[i],
            -counts[t, i],
            i
        )
    )

    warm[:] = False
    warm[ranked[:budget]] = True

    assert warm.sum() <= budget

    return cold, warm_count, idle


# Train Q-learning agent
def train(cold_weight):

    rng = np.random.default_rng(SEED)

    Q = np.zeros((20, len(ACTIONS)))
    visits = np.zeros(20, dtype=int)

    training_log = []

    start = time.perf_counter()

    for episode in range(EPISODES):

        warm = np.zeros(n_functions, dtype=bool)
        idle_age = np.zeros(n_functions, dtype=int)

        epsilon = max(0.05, 0.92 ** episode)

        episode_reward = 0

        for t in range(HISTORY, split):

            state = get_state(t, warm)
            visits[state] += 1

            if rng.random() < epsilon:
                action = int(rng.integers(len(ACTIONS)))
            else:
                action = int(np.argmax(Q[state]))

            budget = int(ACTIONS[action])

            cold, occupied, idle = environment_step(
                t, budget, warm, idle_age
            )

            reward = -(cold_weight * cold + idle)

            if t == split - 1:
                target = reward
            else:
                next_state = get_state(t + 1, warm)

                target = (
                    reward
                    + GAMMA * np.max(Q[next_state])
                )

            Q[state, action] += ALPHA * (
                target - Q[state, action]
            )

            episode_reward += reward

        training_log.append({
            "cold_weight": cold_weight,
            "episode": episode + 1,
            "epsilon": epsilon,
            "reward": episode_reward
        })

        if (episode + 1) % 10 == 0:
            print(
                f"Weight {cold_weight} | "
                f"Episode {episode + 1}/{EPISODES} | "
                f"Reward {episode_reward:.2f}",
                flush=True
            )

    training_seconds = time.perf_counter() - start

    return Q, visits, training_log, training_seconds


# Evaluate learned or fixed-budget policies
def evaluate(
    policy,
    Q=None,
    visits=None,
    fixed_budget=None,
    cold_weight=None,
    training_seconds=0
):

    warm = np.zeros(n_functions, dtype=bool)
    idle_age = np.zeros(n_functions, dtype=int)

    total_active = 0
    total_cold = 0
    total_warm = 0
    total_idle = 0
    decision_seconds = 0
    unseen_states = 0

    details = []

    for t in range(split, len(windows)):

        start = time.perf_counter()

        state = get_state(t, warm)

        if Q is not None:

            if visits[state] == 0:
                budget = CAPACITY
                unseen_states += 1
            else:
                budget = int(
                    ACTIONS[np.argmax(Q[state])]
                )

        else:
            budget = fixed_budget

        cold, occupied, idle = environment_step(
            t, budget, warm, idle_age
        )

        decision_seconds += time.perf_counter() - start

        total_active += int(active_counts[t])
        total_cold += cold
        total_warm += occupied
        total_idle += idle

        details.append({
            "policy": policy,
            "window": int(windows[t]),
            "state": state,
            "budget": budget,
            "active": int(active_counts[t]),
            "cold": cold,
            "warm": occupied,
            "idle_warm": idle
        })

    n_windows = len(windows) - split

    summary = {
        "policy": policy,
        "capacity": CAPACITY,
        "cold_weight": cold_weight,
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
        "simulation_overhead_ms":
            decision_seconds * 1000 / n_windows,
        "unseen_state_windows": unseen_states
    }

    return summary, details


# Run reward sensitivity experiments
summaries = []
all_details = []
all_training = []
state_visits = []

print("Training thresholds:", thresholds)
print("Training windows:", split - HISTORY)
print("Testing windows:", len(windows) - split)

for weight in COLD_WEIGHTS:

    Q, visits, log, seconds = train(weight)

    np.save(
        RESULTS / f"rl_v2_q_table_weight_{weight}.npy",
        Q
    )

    summary, details = evaluate(
        policy=f"Q-learning V2 (weight={weight})",
        Q=Q,
        visits=visits,
        cold_weight=weight,
        training_seconds=seconds
    )

    summaries.append(summary)
    all_details.extend(details)
    all_training.extend(log)

    for state in range(20):
        state_visits.append({
            "cold_weight": weight,
            "state": state,
            "training_visits": int(visits[state]),
            "learned_budget": int(
                ACTIONS[np.argmax(Q[state])]
            ) if visits[state] else None
        })


# Fixed-budget controls
for budget in ACTIONS:

    summary, details = evaluate(
        policy=f"Fixed historical ({budget})",
        fixed_budget=int(budget)
    )

    summaries.append(summary)
    all_details.extend(details)


# Save results
results = pd.DataFrame(summaries)

results.to_csv(
    RESULTS / "continuous_rl_v2_results.csv",
    index=False
)

pd.DataFrame(all_details).to_csv(
    RESULTS / "continuous_rl_v2_details.csv",
    index=False
)

pd.DataFrame(all_training).to_csv(
    RESULTS / "rl_v2_training_log.csv",
    index=False
)

pd.DataFrame(state_visits).to_csv(
    RESULTS / "rl_v2_state_visits.csv",
    index=False
)

config = {
    "seed": SEED,
    "episodes": EPISODES,
    "learning_rate": ALPHA,
    "discount_factor": GAMMA,
    "cold_weights": COLD_WEIGHTS,
    "idle_weight": 1,
    "actions": ACTIONS.tolist(),
    "demand_thresholds": thresholds.tolist(),
    "occupancy_thresholds": [20, 40, 60],
    "test_start": TEST_START,
    "history": HISTORY,
    "idle_timeout": IDLE_TIMEOUT
}

with open(
    RESULTS / "rl_v2_experiment_config.json", "w"
) as file:
    json.dump(config, file, indent=2)

print("\nFINAL RL V2 COMPARISON")

print(results[[
    "policy",
    "cold_start_rate",
    "avg_warm_functions",
    "idle_warm_rate",
    "unseen_state_windows"
]].to_string(index=False))

print("\nResults saved successfully.")
