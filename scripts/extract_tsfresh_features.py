
from pathlib import Path
import pandas as pd
from tsfresh import extract_features
from tsfresh.feature_extraction import MinimalFCParameters
from tsfresh.utilities.dataframe_functions import impute

INPUT = Path("data/random_workloads/random_apps_ml_windows.csv")
OUTPUT = Path("data/random_workloads/random_apps_tsfresh.csv")

df = pd.read_csv(INPUT)

# Convert the 24 lag columns into long-format time series
lag_columns = [f"lag_{i}" for i in range(24, 0, -1)]

long_df = df[lag_columns].copy()
long_df["sample_id"] = range(len(df))

long_df = long_df.melt(
    id_vars="sample_id",
    value_vars=lag_columns,
    var_name="lag",
    value_name="invocations"
)

# Preserve chronological order within each history window
long_df["time"] = 24 - long_df["lag"].str.replace("lag_", "").astype(int)
long_df = long_df.sort_values(["sample_id", "time"])

print("Extracting tsfresh features...")

features = extract_features(
    long_df[["sample_id", "time", "invocations"]],
    column_id="sample_id",
    column_sort="time",
    default_fc_parameters=MinimalFCParameters(),
    n_jobs=0,
    disable_progressbar=False
)

impute(features)

# Join extracted features with original ML dataset
features = features.reindex(range(len(df))).reset_index(drop=True)

result = pd.concat(
    [df.reset_index(drop=True), features],
    axis=1
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)

print("Final dataset shape:", result.shape)
print("Extracted features:", features.shape[1])
print("Saved to:", OUTPUT)
