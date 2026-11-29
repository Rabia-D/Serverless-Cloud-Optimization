from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Load aggregated function-level data
df = pd.read_csv(
    "data/function_workloads/azure_2021_function_level_5min.csv"
)

output = Path("figures/function_workloads")
output.mkdir(parents=True, exist_ok=True)

# Top 10 functions by total invocations
top = (
    df.groupby(["app", "func"])["invocations"]
    .sum()
    .nlargest(10)
)

plt.figure(figsize=(10, 5))
plt.bar(
    [f"F{i+1}" for i in range(len(top))],
    top.values
)
plt.title("Top 10 Functions by Total Invocations")
plt.xlabel("Function")
plt.ylabel("Total invocations over 14 days")
plt.tight_layout()
plt.savefig(output / "top_10_functions.png", dpi=150)
plt.close()

# Randomly select five functions
pairs = df[["app", "func"]].drop_duplicates()
samples = pairs.sample(n=5, random_state=42)

for i, (_, row) in enumerate(samples.iterrows(), start=1):

    series = df[
        (df["app"] == row["app"]) &
        (df["func"] == row["func"])
    ].sort_values("window")

    plt.figure(figsize=(12, 4))
    plt.plot(
        series["window"] * 5 / 60,
        series["invocations"]
    )

    plt.title(f"Function Sample {i}: Invocation Activity")
    plt.xlabel("Hours since trace start")
    plt.ylabel("Invocations per 5-minute interval")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / f"function_sample_{i}.png",
        dpi=150
    )
    plt.close()

# Active and idle workload distribution
active = (df["invocations"] > 0).sum()
idle = (df["invocations"] == 0).sum()

plt.figure(figsize=(6, 6))
plt.pie(
    [active, idle],
    labels=["Active", "Idle"],
    autopct="%1.2f%%"
)
plt.title("Function-Level Workload Distribution")
plt.tight_layout()
plt.savefig(output / "workload_distribution.png", dpi=150)
plt.close()

print("All function workload graphs saved to:", output)