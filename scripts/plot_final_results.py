
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = Path("results/function_workloads")
FIGURES = Path("figures/final")
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False
})

forecast = pd.read_csv(
    RESULTS / "continuous_forecast_evaluation.csv"
)
primary = pd.read_csv(
    RESULTS / "final_primary_comparison.csv"
)
all_results = pd.read_csv(
    RESULTS / "final_all_policy_results.csv"
)

def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / f"{name}.png", dpi=300,
                bbox_inches="tight")
    plt.savefig(FIGURES / f"{name}.pdf",
                bbox_inches="tight")
    plt.close()
    print(f"Saved {name}")

# FIGURE 1: Forecasting accuracy

overall = forecast[forecast["workload"] == "All"]

overall.set_index("model")[["MAE", "RMSE"]].plot(
    kind="bar", figsize=(7, 5), rot=0
)

plt.ylabel("Prediction error (invocations)")
plt.title("Continuous Workload Forecasting Accuracy")
plt.grid(axis="y", alpha=0.2)
save("01_forecasting_accuracy")

# Short policy labels

labels = {
    "Reactive": "Reactive",
    "Recent activity": "Recent activity",
    "Random Forest": "Random Forest",
    "LSTM": "LSTM",
    "LSTM + Gemini": "LSTM + LLM",
    "LSTM + Gemini (constrained)": "LSTM + LLM (target)",
    "Q-learning": "Q-learning V1",
    "Q-learning V2 (weight=5)": "Q-learning V2"
}

primary["label"] = primary["policy"].map(labels)

# FIGURE 2: Cold-start comparison

df = primary.sort_values("cold_start_percent")

plt.figure(figsize=(9, 5))
bars = plt.barh(df["label"], df["cold_start_percent"])

plt.bar_label(bars, fmt="%.2f%%", padding=4)
plt.axvline(5, linestyle="--", color="gray",
            label="Experimental 5% target")
plt.xlim(0, df["cold_start_percent"].max() * 1.2)
plt.xlabel("Simulated cold-start rate (%)")
plt.title("Comparative Resource Allocation Performance")
plt.gca().invert_yaxis()
plt.legend()
save("02_cold_start_comparison")

# FIGURE 3: Resource-performance trade-off

plt.figure(figsize=(9, 6))

for policy, group in primary.groupby("label"):
    plt.scatter(
        group["avg_warm_functions"],
        group["cold_start_percent"],
        s=80,
        label=policy
    )

matched = all_results[
    all_results["source_file"] ==
    "lstm_matched_budget_results.csv"
].sort_values("avg_warm_functions")

plt.plot(
    matched["avg_warm_functions"],
    matched["cold_start_percent"],
    marker="o", linestyle="--",
    color="gray", label="Fixed-budget LSTM"
)

plt.axhline(5, linestyle=":", color="gray")
plt.xlabel("Average warm functions")
plt.ylabel("Simulated cold-start rate (%)")
plt.title("Cold-Start and Resource Occupancy Trade-off")
plt.legend(fontsize=8)
plt.grid(alpha=0.2)
save("03_resource_tradeoff")

# FIGURE 4: Capacity sensitivity

ml = all_results[
    all_results["source_file"] ==
    "continuous_ml_policy_results.csv"
]

plt.figure(figsize=(8, 5))

for policy, group in ml.groupby("policy"):
    group = group.sort_values("capacity")
    plt.plot(
        group["capacity"],
        group["cold_start_percent"],
        marker="o", label=policy
    )

plt.xlabel("Maximum warm capacity (functions)")
plt.ylabel("Simulated cold-start rate (%)")
plt.title("Resource Capacity Sensitivity")
plt.xticks([10, 20, 40, 80])
plt.legend()
plt.grid(alpha=0.2)
save("04_capacity_sensitivity")

# FIGURE 5: LLM budget adaptation

plt.figure(figsize=(9, 5))

for filename, label in [
    ("continuous_llm_details.csv", "Unconstrained LLM"),
    ("continuous_llm_constrained_details.csv",
     "LLM with 5% target")
]:
    df = pd.read_csv(RESULTS / filename)
    hours = (df["window"] - df["window"].min()) * 5 / 60

    plt.step(hours, df["budget"],
             where="post", label=label)

plt.xlabel("Evaluation time (hours)")
plt.ylabel("Selected warm budget")
plt.title("LLM-Assisted Resource Budget Adaptation")
plt.ylim(0, 85)
plt.legend()
plt.grid(alpha=0.2)
save("05_llm_budget_adaptation")

# FIGURE 6: RL training performance

rl1 = pd.read_csv(RESULTS / "rl_training_log.csv")
rl2 = pd.read_csv(RESULTS / "rl_v2_training_log.csv")
rl2 = rl2[rl2["cold_weight"] == 5]

plt.figure(figsize=(8, 5))

plt.plot(rl1["episode"], rl1["reward"],
         label="Q-learning V1", alpha=0.8)

plt.plot(rl2["episode"], rl2["reward"],
         label="Q-learning V2 (weight=5)", alpha=0.8)

plt.xlabel("Training episode")
plt.ylabel("Cumulative episode reward")
plt.title("Reinforcement Learning Training Performance")
plt.legend()
plt.grid(alpha=0.2)
save("06_rl_training")

# FIGURE 7: RL reward sensitivity

rl = pd.read_csv(
    RESULTS / "continuous_rl_v2_results.csv"
)

rl = rl[rl["cold_weight"].notna()]
rl = rl.sort_values("cold_weight")

plt.figure(figsize=(7, 5))

for _, row in rl.iterrows():
    plt.scatter(
        row["avg_warm_functions"],
        row["cold_start_rate"] * 100,
        s=100,
        label=f"Cold-start weight {int(row['cold_weight'])}"
    )

plt.xlabel("Average warm functions")
plt.ylabel("Simulated cold-start rate (%)")
plt.title("Q-learning Reward Sensitivity")
plt.legend()
plt.grid(alpha=0.2)
save("07_rl_reward_sensitivity")

print("\nAll seven final figures generated successfully.")
