# Research Experiment Log

## Common Experimental Configuration

- Dataset: Azure Functions 2021
- Functions: 424
- Aggregation interval: 5 minutes
- Historical observation window: 24 intervals
- Forecast horizon: 1 interval
- Test start: Window 3228
- Continuous evaluation windows: 804
- Active evaluation function-windows: 24,199
- Assumed cold-start penalty: 500 ms
- Primary random seed: 42

All output filenames below are located in
`results/function_workloads/` unless otherwise specified.

## Experiment 1: ML Benchmarking

- Date: November 27, 2026
- Script: `scripts/train_function_pycaret.py`
- Models: Linear Regression, Ridge, Decision Tree,
  Random Forest, Extra Trees, Gradient Boosting
- Training samples: 113,208
- Testing samples: 28,408
- Cross-validation: 3 chronological folds
- Selected model: Random Forest
- Test MAE: 1.2695
- Test RMSE: 19.9048

Outputs:
- `pycaret_model_comparison.csv`
- `pycaret_predictions.csv`

## Experiment 2: LSTM Forecasting

- Date: December 2, 2026
- Script: `scripts/train_function_lstm.py`
- Seed: 42
- Epochs: 5
- Batch size: 256
- Hidden size: 32
- Learning rate: 0.001
- Device: Apple MPS
- Test MAE: 1.014134
- Test RMSE: 19.251371

Outputs:
- `lstm_experiment_config.csv`
- `lstm_evaluation.csv`
- `lstm_predictions.csv`
- `lstm_model.pt`

## Experiment 3: Continuous Forecasting

- Date: December 2, 2026
- Script: `scripts/generate_continuous_forecasts.py`
- Models: Random Forest and LSTM
- Evaluation records: 340,896
- Random Forest MAE: 0.902726
- LSTM MAE: 0.618831

Outputs:
- `continuous_forecasts.csv.gz`
- `continuous_forecast_evaluation.csv`
- `continuous_rf_model.joblib`

## Experiment 4: Continuous Resource Allocation

- Date: December 2, 2026
- Scripts:
  - `scripts/continuous_function_simulator.py`
  - `scripts/continuous_ml_simulator.py`
- Policies: Reactive, Recent Activity, Random Forest, LSTM
- Capacities: 10, 20, 40, 80
- Idle timeout: 15 minutes
- Best cold-start rate at capacity 80: LSTM, 3.03%

Outputs:
- `continuous_baseline_results.csv`
- `continuous_ml_policy_results.csv`

## Experiment 5: LLM-Assisted Reasoning

- Date: December 2, 2026
- Scripts:
  - `scripts/continuous_llm_simulator.py`
  - `scripts/continuous_llm_constrained.py`
- Model: gemini-3.5-flash-lite
- Temperature: 0
- Maximum capacity: 80
- Decision interval: 72 windows (6 hours)
- Configurations: Unconstrained and 5% cold-start target
- Unconstrained cold-start rate: 17.38%
- Constrained cold-start rate: 5.14%

The constrained target was introduced after the
unconstrained experiment as an exploratory improvement.

Outputs:
- `llm_decisions.jsonl`
- `llm_constrained_decisions.jsonl`
- `continuous_llm_results.csv`
- `continuous_llm_details.csv`
- `continuous_llm_constrained_results.csv`
- `continuous_llm_constrained_details.csv`

Both experiments were subsequently reproduced using
cached decisions with zero new API calls.

## Experiment 6: Q-Learning V1

- Date: December 2, 2026
- Script: `scripts/continuous_rl_simulator.py`
- Seed: 42
- Episodes: 50
- Learning rate: 0.1
- Discount factor: 0.95
- Cold-start weight: 5
- Idle-resource weight: 1
- Actions: 10 to 80 in increments of 10
- Cold-start rate: 5.95%

Outputs:
- `rl_experiment_config.json`
- `rl_q_table.npy`
- `rl_training_log.csv`
- `continuous_rl_results.csv`
- `continuous_rl_details.csv`

## Experiment 7: Q-Learning V2 and Reward Sensitivity

- Date: December 2, 2026
- Script: `scripts/continuous_rl_simulator_v2.py`
- Seed: 42
- Episodes: 50
- Learning rate: 0.1
- Discount factor: 0.95
- Cold-start weights: 2, 5, 10
- Idle-resource weight: 1
- Occupancy thresholds: 20, 40, 60
- Idle timeout: 3 windows
- Primary weight: 5
- Primary cold-start rate: 8.58%

Outputs:
- `rl_v2_experiment_config.json`
- `rl_v2_training_log.csv`
- `rl_v2_state_visits.csv`
- `rl_v2_q_table_weight_2.npy`
- `rl_v2_q_table_weight_5.npy`
- `rl_v2_q_table_weight_10.npy`
- `continuous_rl_v2_results.csv`
- `continuous_rl_v2_details.csv`

## Experiment 8: Matched-Budget LSTM

- Date: December 2, 2026
- Script: `scripts/lstm_matched_budget.py`
- Fixed budgets: 25, 30, 35, 50, 60
- Purpose: Compare fixed-budget forecasting against
  adaptive LLM resource allocation.

Output:
- `lstm_matched_budget_results.csv`

## Experiment 9: Final Evaluation and Validation

- Date: December 2, 2026
- Scripts:
  - `scripts/final_evaluation.py`
  - `scripts/plot_final_results.py`
  - `scripts/validate_simulator.py`
- Consolidated configurations: 35
- Primary comparison policies: 8
- Core simulator tests passed: 8
- Final figures: 7, in PNG and PDF formats

Outputs:
- `final_all_policy_results.csv`
- `final_primary_comparison.csv`
- `simulator_validation.csv`
- `figures/final/`

## Reproducibility Verification

- Forecast alignment verified against actual workloads.
- Previous baseline cold-start counts reproduced.
- Eight controlled core simulator tests passed.
- Both LLM experiments reproduced without API calls.
- Forecasting accuracy reproduced at reported precision.
- setuptools pinned to 80.9.0 for tsfresh compatibility.
- Original committed experimental results preserved.

Complete reproduction from a fresh environment has
not yet been verified. Timing measurements may vary
between runs and hardware configurations.

## Earlier Exploratory Experiments

Application-level forecasting, random application
sampling, Dask aggregation, OR-Tools allocation,
and capacity and idle-timeout sensitivity experiments
are documented in the weekly research and progress
reports. These experiments informed the final
function-level methodology.


## December 5: Additional Verification

- Verified historical features across 141,616 samples.
- Confirmed chronological holdout separation.
- Corrected cross-validation to eliminate shared boundary timestamps.
- All three corrected folds had zero timestamp overlap.
- Random Forest remained the lowest-MAE model.
- Corrected Random Forest CV MAE: 1.2684.
- Corrected Extra Trees CV MAE: 1.2718.
- Extra Trees achieved lower CV RMSE.
- Verified metrics across 340,896 continuous predictions.
- All eight core simulator tests passed.
- Verified summary metrics for 14 LLM, RL and fixed historical configurations.

Verification script: scripts/verify_timestamp_cv.py

Corrected outputs: results/verification/timestamp_cv/

Original experimental results were preserved.
Complete fresh-environment and real-world validation remain unverified.
