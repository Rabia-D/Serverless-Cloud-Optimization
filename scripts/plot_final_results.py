from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

RESULTS = Path("results/function_workloads")
FIGURES = Path("figures/final")
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white"
})

# Consistent colours across all figures
COLORS = {
    "Reactive": "#64748B",
    "Recent activity": "#334155",
    "Random Forest": "#0072B2",
    "LSTM": "#56B4E9",
    "LSTM + LLM": "#9467BD",
    "LSTM + LLM (target)": "#CC79A7",
    "Q-learning V1": "#009E73",
    "Q-learning V2": "#E69F00"
}

MARKERS = {
    "Reactive": "s",
    "Recent activity": "D",
    "Random Forest": "^",
    "LSTM": "o",
    "LSTM + LLM": "P",
    "LSTM + LLM (target)": "X",
    "Q-learning V1": "v",
    "Q-learning V2": "*"
}

LABELS = {
    "Reactive": "Reactive",
    "Recent activity": "Recent activity",
    "Random Forest": "Random Forest",
    "LSTM": "LSTM",
    "LSTM + Gemini": "LSTM + LLM",
    "LSTM + Gemini (constrained)": "LSTM + LLM (target)",
    "Q-learning": "Q-learning V1",
    "Q-learning V2 (weight=5)": "Q-learning V2"
}

forecast = pd.read_csv(
    RESULTS / "continuous_forecast_evaluation.csv"
)

primary = pd.read_csv(
    RESULTS / "final_primary_comparison.csv"
)

all_results = pd.read_csv(
    RESULTS / "final_all_policy_results.csv"
)

primary["label"] = primary["policy"].map(LABELS)

assert primary["label"].notna().all(), "Unknown policy label"
assert len(primary) == 8, "Expected eight primary policies"
assert primary["capacity"].eq(80).all()
assert all_results["evaluation_windows"].eq(804).all()
assert all_results["active_function_windows"].eq(24199).all()

assert primary["cold_start_percent"].between(0, 100).all()
assert (
    primary["avg_warm_functions"] <= primary["capacity"]
).all()

def save(fig, name, note):
    fig.text(
        0.5, 0.025, note,
        ha="center", va="bottom",
        fontsize=9, color="#475569"
    )
    fig.tight_layout(rect=[0, 0.10, 1, 0.94])
    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300, bbox_inches="tight"
    )
    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Saved {name}")

def percent_axis(ax, axis="y"):
    if axis == "y":
        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )
    else:
        ax.xaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )

def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)


# ==================================================
# FIGURE 1: Forecasting accuracy by workload category
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))

categories = ["All", "Active", "Idle"]
models = ["Random Forest", "LSTM"]
x = np.arange(len(categories))
width = 0.34

for ax, metric, title in zip(
    axes,
    ["MAE", "RMSE"],
    ["(a) Mean absolute error",
     "(b) Root mean squared error"]
):
    for i, model in enumerate(models):
        values = (
            forecast[forecast["model"] == model]
            .set_index("workload")
            .reindex(categories)[metric]
        )

        assert values.notna().all()

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width=width,
            color=COLORS[model],
            label=model,
            edgecolor="white"
        )

        ax.bar_label(
            bars, fmt="%.2f",
            padding=3, fontsize=9
        )

    ax.set_xticks(x, categories)
    ax.set_xlabel("Workload category")
    ax.set_ylabel(f"{metric} (invocations)")
    ax.set_title(title)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    grid(ax)

axes[0].legend(loc="upper left")

fig.suptitle("Continuous Workload Forecasting Accuracy")

save(
    fig,
    "01_forecasting_accuracy",
    "340,896 function-windows; 24,199 active and "
    "316,697 idle observations.\n"
    "Five-minute prediction horizon. Lower error is better."
)


# ==================================================
# FIGURE 2: Primary cold-start comparison
# ==================================================

df = primary.sort_values("cold_start_percent")

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    df["label"],
    df["cold_start_percent"],
    color=[COLORS[p] for p in df["label"]],
    height=0.65
)

for bar, value in zip(bars, df["cold_start_percent"]):
    label_x = max(value + 0.2, 5.25) if 4.5 < value < 5 else value + 0.2
    ax.text(
        label_x,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.2f}%",
        va="center",
        fontsize=10
    )

ax.axvline(
    5, linestyle="--",
    color="#475569",
    linewidth=1.4,
    label="Exploratory 5% LLM target"
)

ax.set_xlim(0, df["cold_start_percent"].max() * 1.30)
ax.set_xlabel("Simulated cold-start rate (%)")
ax.set_ylabel("Resource allocation policy")
ax.invert_yaxis()
percent_axis(ax, "x")
ax.grid(axis="x", alpha=0.18)
ax.set_axisbelow(True)
ax.legend(loc="upper right")

fig.suptitle("Cold-Start Performance by Allocation Policy")

save(
    fig,
    "02_cold_start_comparison",
    "Maximum capacity: 80 function slots; 804 evaluation windows.\n"
    "Cold-start rate = cold function-windows / "
    "24,199 active function-windows."
)


# ==================================================
# FIGURE 3: Cold-start and resource occupancy trade-off
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6.5))

for _, row in primary.iterrows():
    label = row["label"]

    ax.scatter(
        row["avg_warm_functions"],
        row["cold_start_percent"],
        color=COLORS[label],
        marker=MARKERS[label],
        s=110,
        edgecolor="black",
        linewidth=0.5,
        label=label,
        zorder=4
    )

matched = all_results[
    all_results["source_file"] ==
    "lstm_matched_budget_results.csv"
].sort_values("avg_warm_functions")

assert len(matched) == 5

ax.plot(
    matched["avg_warm_functions"],
    matched["cold_start_percent"],
    marker="o",
    markerfacecolor="white",
    linestyle="--",
    color="#0072B2",
    linewidth=1.5,
    label="Fixed-budget LSTM",
    zorder=2
)

ax.axhline(
    5, linestyle=":",
    color="#64748B",
    label="Exploratory 5% target"
)

ax.annotate(
    "Preferred direction",
    xy=(8, 1),
    xytext=(23, 9),
    arrowprops=dict(
        arrowstyle="->",
        color="#475569"
    ),
    fontsize=10
)

ax.set_xlim(0, 85)
ax.set_ylim(0, 33)
ax.set_xlabel("Average warm-function occupancy (functions)")
ax.set_ylabel("Simulated cold-start rate (%)")
percent_axis(ax)
ax.grid(alpha=0.18)

ax.legend(
    loc="upper right",
    ncol=2,
    fontsize=8
)

fig.suptitle("Cold-Start Prevention vs. Resource Occupancy")

save(
    fig,
    "03_resource_tradeoff",
    "Common evaluation workload: 804 windows and "
    "24,199 active function-windows.\n"
    "Lower values on both axes are preferable. "
    "Occupancy is a resource proxy, not measured monetary cost."
)


# ==================================================
# FIGURE 4: Resource capacity sensitivity
# ==================================================

ml = all_results[
    all_results["source_file"] ==
    "continuous_ml_policy_results.csv"
]

fig, ax = plt.subplots(figsize=(8.5, 5.8))

for policy, group in ml.groupby("policy"):
    group = group.sort_values("capacity")

    assert group["capacity"].tolist() == [10, 20, 40, 80]

    ax.plot(
        group["capacity"],
        group["cold_start_percent"],
        color=COLORS[policy],
        marker=MARKERS[policy],
        linestyle="--" if policy in [
            "Reactive", "Recent activity"
        ] else "-",
        linewidth=2,
        markersize=7,
        label=policy
    )

ax.set_xlabel("Maximum warm capacity (function slots)")
ax.set_ylabel("Simulated cold-start rate (%)")
ax.set_xticks([10, 20, 40, 80])
ax.set_xlim(5, 85)
ax.set_ylim(0, 100)
percent_axis(ax)
grid(ax)
ax.legend()

fig.suptitle("Effect of Resource Capacity on Cold Starts")

save(
    fig,
    "04_capacity_sensitivity",
    "Same chronological test workload; 15-minute idle timeout.\n"
    "Capacity represents simulated function slots, "
    "not physical Azure hardware."
)


# ==================================================
# FIGURE 5: LLM adaptive resource budgets
# ==================================================

fig, ax = plt.subplots(figsize=(10, 5.5))

for filename, label, color, style in [
    (
        "continuous_llm_details.csv",
        "Unconstrained LLM",
        COLORS["LSTM + LLM"],
        "-"
    ),
    (
        "continuous_llm_constrained_details.csv",
        "LLM with 5% target",
        COLORS["LSTM + LLM (target)"],
        "--"
    )
]:
    df = pd.read_csv(RESULTS / filename)
    df = df.sort_values("window")

    assert len(df) == 804
    assert df["budget"].between(1, 80).all()

    hours = (
        df["window"] - df["window"].min()
    ) * 5 / 60

    # Extend final budget to the end of the last window
    hours = np.append(hours.to_numpy(), 67)
    budgets = np.append(
        df["budget"].to_numpy(),
        df["budget"].iloc[-1]
    )

    ax.step(
        hours,
        budgets,
        where="post",
        linewidth=2,
        linestyle=style,
        color=color,
        label=label
    )

ax.axhline(
    80, color="#64748B",
    linestyle=":",
    label="Maximum capacity (80)"
)


ax.scatter(
    30, 21,
    marker="x",
    color="#7F1D1D",
    s=65,
    zorder=5
)

ax.annotate(
    "API failure: previous budget retained",
    xy=(30, 21),
    xytext=(32, 10),
    arrowprops=dict(
        arrowstyle="->",
        color="#475569"
    ),
    fontsize=9
)

ax.set_xlabel("Elapsed evaluation time (hours)")
ax.set_ylabel("Selected warm budget (function slots)")
ax.set_xlim(0, 67)
ax.set_ylim(0, 88)
ax.set_xticks(np.arange(0, 67, 6))
grid(ax)
ax.legend(loc="lower right")

fig.suptitle("LLM-Assisted Resource Budget Adaptation")

save(
    fig,
    "05_llm_budget_adaptation",
    "12 scheduled budget decisions per configuration; "
    "one decision every six simulated hours.\n"
    "The 5% target is a prompt objective, "
    "not a guaranteed service-level agreement."
)


# ==================================================
# FIGURE 6: Reinforcement learning training
# ==================================================

rl1 = pd.read_csv(RESULTS / "rl_training_log.csv")
rl2 = pd.read_csv(RESULTS / "rl_v2_training_log.csv")
rl2 = rl2[rl2["cold_weight"] == 5]

fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))

for ax, df, label, color in [
    (
        axes[0], rl1,
        "(a) Q-learning V1",
        COLORS["Q-learning V1"]
    ),
    (
        axes[1], rl2,
        "(b) Q-learning V2",
        COLORS["Q-learning V2"]
    )
]:
    df = df.sort_values("episode")

    assert len(df) == 50

    ax.plot(
        df["episode"],
        df["reward"],
        color=color,
        alpha=0.45,
        linewidth=1.2,
        label="Episode reward"
    )

    rolling = df["reward"].rolling(5).mean()

    ax.plot(
        df["episode"],
        rolling,
        color=color,
        linewidth=2.2,
        label="5-episode moving average"
    )

    ax.set_title(label)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Cumulative episode reward")
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.ticklabel_format(
        style="plain", axis="y"
    )
    grid(ax)
    ax.legend(fontsize=8)

fig.suptitle("Reinforcement Learning Training Behaviour")

save(
    fig,
    "06_rl_training",
    "50 episodes; 3,204 training windows per episode; "
    "cold-start penalty weight = 5.\n"
    "Higher reward is preferable within each version. "
    "Different environments prevent direct reward comparison."
)


# ==================================================
# FIGURE 7: RL reward sensitivity and fixed controls
# ==================================================

rl = pd.read_csv(
    RESULTS / "continuous_rl_v2_results.csv"
)

adaptive = rl[
    rl["cold_weight"].notna()
].sort_values("cold_weight")

fixed = rl[
    rl["cold_weight"].isna()
].sort_values("avg_warm_functions")

assert set(adaptive["cold_weight"]) == {2, 5, 10}
assert len(fixed) == 8

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    fixed["avg_warm_functions"],
    fixed["cold_start_rate"] * 100,
    marker="o",
    markerfacecolor="white",
    linestyle="--",
    color="#64748B",
    linewidth=1.5,
    label="Fixed historical budgets"
)

weight_colors = {
    2: "#0072B2",
    5: "#009E73",
    10: "#E69F00"
}

for _, row in adaptive.iterrows():
    weight = int(row["cold_weight"])

    ax.scatter(
        row["avg_warm_functions"],
        row["cold_start_rate"] * 100,
        color=weight_colors[weight],
        marker="D",
        s=110,
        edgecolor="black",
        linewidth=0.5,
        label=f"Q-learning V2: weight {weight}",
        zorder=4
    )

ax.set_xlabel("Average warm-function occupancy (functions)")
ax.set_ylabel("Simulated cold-start rate (%)")
ax.set_xlim(0, 85)
ax.set_ylim(0, 85)
percent_axis(ax)
ax.grid(alpha=0.18)
ax.legend(loc="upper right")

fig.suptitle("RL Reward Sensitivity vs. Fixed Historical Allocation")

save(
    fig,
    "07_rl_reward_sensitivity",
    "Reward = -(cold-start weight × cold starts + idle warm slots).\n"
    "Weights: 2, 5 and 10; fixed budgets: 10–80 slots. "
    "Same V2 evaluation environment."
)


# ==================================================
# FIGURE 8: Measured computational overhead
# ==================================================

timing = all_results[
    (all_results["capacity"] == 80) &
    (all_results["policy"].isin(LABELS))
].copy()

assert len(timing) == 8

local = timing[
    timing["combined_measured_overhead_ms"].notna()
].copy()

local["label"] = local["policy"].map(LABELS)

assert len(local) == 6

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 6),
    gridspec_kw={"width_ratios": [1.8, 1]}
)

ax = axes[0]

y = np.arange(len(local))
left = np.zeros(len(local))

for column, label, color in [
    (
        "forecast_overhead_ms",
        "Forecast inference",
        "#0072B2"
    ),
    (
        "allocation_overhead_ms",
        "Allocation",
        "#64748B"
    ),
    (
        "llm_amortized_ms_per_window",
        "Amortized LLM API",
        "#9467BD"
    )
]:
    values = local[column].fillna(0).to_numpy()

    ax.barh(
        y, values,
        left=left,
        color=color,
        label=label,
        height=0.6
    )

    left += values

assert np.allclose(
    left,
    local["combined_measured_overhead_ms"]
)

for i, value in enumerate(left):
    ax.text(
        value + 0.8, i,
        f"{value:.3f}",
        va="center",
        fontsize=9
    )

ax.set_yticks(y, local["label"])
ax.invert_yaxis()
ax.set_xlim(0, max(left) * 1.22)
ax.set_xlabel("Measured overhead (ms/window)")
ax.set_title("(a) Forecasting and allocation")
ax.grid(axis="x", alpha=0.18)
ax.set_axisbelow(True)
ax.legend(loc="upper right", fontsize=8)

# RL timings have different measurement boundaries
ax = axes[1]

v1 = timing[
    timing["policy"] == "Q-learning"
]["decision_overhead_ms"].iloc[0]

v2 = timing[
    timing["policy"] == "Q-learning V2 (weight=5)"
]["simulation_overhead_ms"].iloc[0]

bars = ax.bar(
    ["V1 decision", "V2 simulation"],
    [v1, v2],
    color=["#009E73", "#E69F00"],
    width=0.5
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=4
)

ax.set_ylim(0, max(v1, v2) * 1.35)
ax.set_xlabel("RL timing measurement")
ax.set_ylabel("Measured overhead (ms/window)")
ax.set_title("(b) RL-specific timings")
grid(ax)

fig.suptitle("Computational Overhead of Resource Management")

save(
    fig,
    "08_decision_overhead",
    "Maximum capacity: 80 function slots. "
    "LLM API response times are amortized across evaluation windows.\n"
    "Failed API latency and RL training time are excluded. "
    "Timing boundaries differ; values are not end-to-end latency."
)

print("\\nAll eight final figures generated successfully.")


# ==================================================
# FIGURE 9: Corrected ML model selection
# ==================================================

cv = pd.read_csv(
    "results/verification/timestamp_cv/pycaret_model_comparison.csv"
).sort_values("MAE")

names = {
    "rf": "Random Forest",
    "et": "Extra Trees",
    "gbr": "Gradient Boosting",
    "dt": "Decision Tree",
    "lr": "Linear Regression",
    "ridge": "Ridge Regression"
}

cv["label"] = cv["Unnamed: 0"].map(names)

assert len(cv) == 6
assert cv["label"].notna().all()

fig, axes = plt.subplots(1, 3, figsize=(13, 5))

for ax, metric, heading in zip(
    axes,
    ["MAE", "RMSE", "R2"],
    ["(a) MAE", "(b) RMSE", "(c) R²"]
):
    bars = ax.barh(
        cv["label"],
        cv[metric],
        color=[
            "#0072B2" if m == "rf" else "#94A3B8"
            for m in cv["Unnamed: 0"]
        ],
        height=0.6
    )

    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.invert_yaxis()
    ax.set_title(heading)
    ax.set_xlabel({"MAE": "MAE (invocations)", "RMSE": "RMSE (invocations)", "R2": "R²"}[metric])
    ax.margins(x=0.25)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)

fig.suptitle("Traditional Machine Learning Model Selection")

save(
    fig,
    "09_ml_model_selection",
    "Three chronological, timestamp-separated cross-validation folds.\n"
    "Random Forest selected using MAE; lower MAE and RMSE "
    "and higher R² are preferable."
)


# ==================================================
# FIGURE 10: Dynamic allocation behaviour
# ==================================================

policies = {
    "LSTM + LLM": pd.read_csv(
        RESULTS / "continuous_llm_details.csv"
    ),
    "LSTM + LLM (target)": pd.read_csv(
        RESULTS / "continuous_llm_constrained_details.csv"
    ),
    "Q-learning V1": pd.read_csv(
        RESULTS / "continuous_rl_details.csv"
    ),
    "Q-learning V2": pd.read_csv(
        RESULTS / "continuous_rl_v2_details.csv"
    ).query("policy == 'Q-learning V2 (weight=5)'")
}

fig, axes = plt.subplots(
    3, 1, figsize=(11, 9), sharex=True
)

reference = policies["LSTM + LLM"].sort_values("window")

for label, df in policies.items():
    df = df.sort_values("window").copy()

    assert len(df) == 804
    assert np.array_equal(
        df["window"], reference["window"]
    )
    assert np.array_equal(
        df["active"], reference["active"]
    )

    df["hour"] = (df["window"] - 3228) // 12

    hourly = df.groupby("hour").agg(
        active=("active", "sum"),
        cold=("cold", "sum"),
        warm=("warm", "mean"),
        idle=("idle_warm", "mean")
    )

    hourly["cold_rate"] = (
        hourly["cold"] / hourly["active"] * 100
    )

    for ax, metric in zip(
        axes, ["warm", "cold_rate", "idle"]
    ):
        ax.plot(
            hourly.index + 0.5,
            hourly[metric],
            color=COLORS[label],
            linewidth=1.5,
            label=label
        )

demand = reference.groupby(
    (reference["window"] - 3228) // 12
)["active"].mean()

axes[0].plot(
    demand.index + 0.5,
    demand,
    color="black",
    linestyle="--",
    linewidth=1.3,
    label="Active demand"
)

axes[0].set_title("(a) Warm occupancy and workload demand")
axes[0].set_ylabel("Mean warm and active functions")
axes[0].legend(ncol=3, fontsize=8)

axes[1].set_title("(b) Cold-start performance")
axes[1].set_ylabel("Cold-start rate (%)")
axes[1].axhline(5, linestyle=":", color="gray", label="Exploratory 5% LLM target")
axes[1].legend(loc="upper right", fontsize=8)
percent_axis(axes[1])

axes[2].set_title("(c) Idle warm resources")
axes[2].set_ylabel("Mean idle warm functions")
axes[2].set_xlabel("Elapsed evaluation time (hours)")

for ax in axes:
    ax.set_xlim(0, 67)
    ax.set_ylim(bottom=0)
    grid(ax)

fig.suptitle("Temporal Behaviour of Adaptive Allocation Policies")

save(
    fig,
    "10_dynamic_allocation",
    "Hourly aggregation of 804 five-minute evaluation windows.\n"
    "Occupancy and demand are hourly means; cold-start rates "
    "use hourly cold and active totals."
)

print("All ten figures generated successfully.")
