
from pathlib import Path
import pandas as pd
from pycaret.regression import setup, compare_models, predict_model, pull, plot_model
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, BaseCrossValidator

DATA = Path("data/function_workloads/function_tsfresh.csv")
RESULTS = Path("results/verification/timestamp_cv")
RESULTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

# Chronological split, separately for each app-function pair
df = df.sort_values(["app", "func", "target_window"]).copy()

train_parts = []
test_parts = []

for pair, group in df.groupby(["app", "func"]):
    split = int(len(group) * 0.8)
    train_parts.append(group.iloc[:split])
    test_parts.append(group.iloc[split:])

train = pd.concat(train_parts).reset_index(drop=True)
test = pd.concat(test_parts).reset_index(drop=True)

# Exclude identifiers and time index from model features
drop_cols = ["app", "func", "target_window"]
train = train.sort_values("target_window").reset_index(drop=True)
test = test.sort_values("target_window").reset_index(drop=True)
train_ml = train.drop(columns=drop_cols)
test_ml = test.drop(columns=drop_cols)

print("Training samples:", len(train_ml))
print("Testing samples:", len(test_ml))

timestamps = np.sort(train.target_window.unique())
folds = []

for tr, va in TimeSeriesSplit(n_splits=3).split(timestamps):
    tr_rows = np.flatnonzero(
        train.target_window.isin(timestamps[tr])
    )
    va_rows = np.flatnonzero(
        train.target_window.isin(timestamps[va])
    )

    assert train.iloc[tr_rows].target_window.max() < train.iloc[va_rows].target_window.min()

    folds.append((tr_rows, va_rows))

class TimestampCV(BaseCrossValidator):
    def __init__(self, folds):
        self.folds = folds

    def split(self, X, y=None, groups=None):
        for tr, va in self.folds:
            yield tr, va

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.folds)

setup(
    data=train_ml,
    test_data=test_ml,
    target="target",
    index=False,
    session_id=42,
    fold_strategy=TimestampCV(folds),
    fold=3,
    data_split_shuffle=False,
    fold_shuffle=False,
    verbose=False
)

best = compare_models(
    include=["lr", "ridge", "dt", "rf", "et", "gbr"],
    sort="MAE",
    n_select=1,
    errors="raise"
)

comparison = pull()
comparison.to_csv(RESULTS / "pycaret_model_comparison.csv")

predictions = predict_model(best, data=test_ml)

predicted = predictions["prediction_label"].to_numpy()
actual = predictions["target"].to_numpy()

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))

print("\nBest model:", type(best).__name__)
print("Test MAE:", round(mae, 4))
print("Test RMSE:", round(rmse, 4))

predictions[["app", "func", "target_window"]] = test[["app", "func", "target_window"]]
predictions.to_csv(RESULTS / "pycaret_predictions.csv", index=False)

print("\nSaved results to:", RESULTS)


