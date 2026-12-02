
from pathlib import Path
import pandas as pd

path = Path("scripts/continuous_ml_simulator.py")
source = path.read_text()

source = source.split("for capacity in CAPACITIES:")[0]
exec(compile(source, str(path), "exec"))

budgets = [25, 30, 35, 50, 60]

results = [
    simulate("LSTM", budget)
    for budget in budgets
]

summary = pd.DataFrame(results)

summary.to_csv(
    "results/function_workloads/lstm_matched_budget_results.csv",
    index=False
)

print(summary.to_string(index=False))
