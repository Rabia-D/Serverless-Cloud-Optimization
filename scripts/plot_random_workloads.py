
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Load randomly selected application time series
data_path = Path("data/random_workloads/azure_2021_random_apps_5min.csv")
df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)
print("Number of applications:", df["app"].nunique())
print("Columns:", df.columns.tolist())

# Plot the first five sampled applications
apps = df["app"].drop_duplicates().head(5)

output_dir = Path("figures/random_workloads")
output_dir.mkdir(parents=True, exist_ok=True)

for i, app in enumerate(apps, start=1):
    series = df[df["app"] == app].sort_values("window")

    plt.figure(figsize=(12, 4))
    plt.plot(
        series["window"] * 5 / 60,
        series["invocations"],
        linewidth=1
    )

    plt.title(f"Random Sample {i}: Azure 2021 Invocation Activity")
    plt.xlabel("Hours since trace start")
    plt.ylabel("Invocations per 5-minute interval")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / f"random_series_{i}.png",
        dpi=150
    )
    plt.close()

    print(
        f"Sample {i}: app={app}, "
        f"total invocations={series['invocations'].sum():,}, "
        f"active intervals={(series['invocations'] > 0).sum():,}"
    )

print("Plots saved to:", output_dir)
