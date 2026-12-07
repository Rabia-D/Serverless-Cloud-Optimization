
# Research Experiment Log

## Common Experimental Configuration

- Dataset: Azure Functions 2021
- Functions: 424
- Aggregation interval: 5 minutes
- Historical observation window: 24 intervals (2 hours)
- Forecast horizon: 1 interval (5 minutes)
- Test start: Window 3228
- Continuous evaluation windows: 804 (67 hours)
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
- Original cross-validation: 3 chronological folds
- Selected model: Random Forest
- Test MAE: 1.2695
- Test RMSE: 19.9048

The original benchmark was subsequently reviewed and
corrected to ensure strict timestamp separation between
cross-validation folds. Random Forest remained the
selected model based on MAE.

See the December 5 additional verification section
for the corrected cross-validation results.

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
- Active records: 24,199
- Idle records: 316,697

| Model | MAE | RMSE |
|---|---:|---:|
| Random Forest | 0.902726 | 14.076667 |
| LSTM | 0.618831 | 14.208455 |

LSTM achieved lower overall MAE, while Random Forest
achieved lower overall RMSE and better forecasting
accuracy during active workload intervals.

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

### Results at Maximum Capacity 80

| Policy | Simulated cold starts | Cold-start rate | Average warm functions |
|---|---:|---:|---:|
| Reactive | 1,819 | 7.52% | 36.47 |
| Recent Activity | 793 | 3.28% | 65.39 |
| Random Forest | 1,133 | 4.68% | 80.00 |
| LSTM | 733 | 3.03% | 80.00 |

LSTM reduced simulated cold starts by 59.70% compared
with reactive allocation at the same maximum capacity,
but with higher average occupancy.

At equal occupancy, LSTM produced 35.30% fewer
simulated cold starts than Random Forest.

Recent-activity allocation maintained 18.26% fewer
warm functions than LSTM, with a cold-start rate
only 0.25 percentage points higher.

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

| Configuration | Cold-start rate | Average warm functions |
|---|---:|---:|
| Unconstrained Gemini | 17.38% | 30.03 |
| Target-based Gemini | 5.14% | 60.18 |

The constrained target was introduced after the
unconstrained experiment as an exploratory improvement.

Target-based Gemini reduced simulated cold starts
by 70.42% compared with unconstrained Gemini, while
approximately doubling average resource occupancy.
The experimental 5% cold-start target was not achieved.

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
- Average warm functions: 56.27

V1 uses historical workload demand to select adaptive
resource budgets in a simplified allocation environment
without persistent warm-state retention.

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
- Idle timeout: 3 windows (15 minutes)
- Primary weight: 5

### Reward Sensitivity Results

| Cold-start weight | Cold-start rate | Average warm functions |
|---|---:|---:|
| 2 | 24.78% | 31.95 |
| 5 | 8.58% | 50.73 |
| 10 | 12.74% | 46.41 |

A cold-start weight of 5 achieved the lowest cold-start
rate among the three evaluated V2 reward configurations.

### Fixed Historical Comparison

| Policy | Simulated cold starts | Cold-start rate | Average warm functions |
|---|---:|---:|---:|
| Q-learning V2 (weight = 5) | 2,077 | 8.58% | 50.73 |
| Fixed historical (50 slots) | 1,937 | 8.00% | 49.82 |

Fixed historical allocation produced 6.74% fewer
simulated cold starts while maintaining slightly
lower average occupancy.

V1 and V2 differ in both state representation and
simulation environment. Their performance differences
cannot be attributed to state representation alone.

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

### Fixed-Budget Results

| LSTM budget | Simulated cold starts | Cold-start rate |
|---|---:|---:|
| 25 | 7,050 | 29.13% |
| 30 | 4,635 | 19.15% |
| 35 | 2,973 | 12.29% |
| 50 | 1,470 | 6.07% |
| 60 | 1,008 | 4.17% |

### Matched-Occupancy Comparison

| Policy | Average warm functions | Cold-start rate |
|---|---:|---:|
| Fixed LSTM (30 slots) | 30.00 | 19.15% |
| Unconstrained Gemini | 30.03 | 17.38% |
| Fixed LSTM (60 slots) | 60.00 | 4.17% |
| Target-based Gemini | 60.18 | 5.14% |

At approximately 30 warm slots, Gemini reduced
simulated cold starts by 9.28% compared with
fixed-budget LSTM.

At approximately 60 warm slots, fixed-budget LSTM
achieved a lower cold-start rate than target-based
Gemini without external API reasoning.

These comparisons evaluate whether adaptive budget
selection improves cold-start prevention at comparable
average resource occupancy.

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

The final figure directory contains 10 numbered figure
sets in PNG and PDF formats. Selected figures are
included in the final research manuscript.

Outputs:
- `final_all_policy_results.csv`
- `final_primary_comparison.csv`
- `simulator_validation.csv`
- `figures/final/`

### Core Simulator Validation

| Test | Status |
|---|---|
| Empty workload | PASS |
| Warm resource retention | PASS |
| Idle timeout expiration | PASS |
| Capacity enforcement | PASS |
| Correct proactive allocation | PASS |
| Incorrect prediction handling | PASS |
| Cold-start penalty calculation | PASS |
| Function-window counting | PASS |

These tests validate the core simulator. The separate
LLM and reinforcement learning simulators have not
undergone the same eight controlled tests.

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
reports.

These experiments informed the final function-level
methodology.

## December 5: Additional Verification

- Verified historical features across 141,616 samples.
- Confirmed chronological holdout separation.
- Corrected cross-validation to eliminate shared boundary timestamps.
- All three corrected folds had zero timestamp overlap.
- Random Forest remained the lowest-MAE model.
- Corrected Random Forest CV MAE: 1.2684.
- Corrected Extra Trees CV MAE: 1.2718.
- Extra Trees achieved lower CV RMSE than Random Forest.
- Verified metrics across 340,896 continuous predictions.
- All eight core simulator tests passed.
- Verified summary metrics for 14 LLM, RL and fixed historical configurations.

Verification script:

`scripts/verify_timestamp_cv.py`

Corrected outputs:

`results/verification/timestamp_cv/`

Original experimental results were preserved.

Complete fresh-environment reproduction and real-world
validation remain unverified.

## Supporting Documentation

- [Research Overview](../README.md)
- [Reproducibility Guide](reproducibility.md)
- [Research Framework](research_framework.md)
- [Verification and Justification](verification_and_justification.md)
- [Experimental Results](../results/function_workloads/)
- [Final Figures](../figures/final/)
