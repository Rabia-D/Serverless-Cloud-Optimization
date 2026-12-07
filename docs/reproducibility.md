
# Reproducibility Guide

## 1. Overview

This guide documents the environment, dataset preparation,
execution commands, and experimental outputs used in the
CP493 serverless resource management research project.

The repository contains the original experimental results,
saved forecasts, cached LLM decisions, validation outputs,
and final comparative figures.

**Important:** Run experiments in a separate working copy
to avoid overwriting the original research outputs.

## 2. Environment

The original experiments used:

- Python 3.11.9
- macOS with Apple Silicon
- PyTorch MPS acceleration
- Databricks for dataset preprocessing

Dependencies are recorded in:

- `requirements.txt`
- `requirements-lock.txt`

Setuptools 80.9.0 is pinned for tsfresh compatibility.

## 3. Environment Setup

```sh
git clone https://github.com/Rabia-D/Serverless-Cloud-Optimization.git
cd Serverless-Cloud-Optimization

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## 4. Dataset Preparation

Dataset source:

[Microsoft Azure Functions Invocation Trace 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)

Download the Azure Functions 2021 invocation trace and
perform function-level aggregation using the Databricks
notebook:

`notebooks/01_Azure_2021_Function_Aggregation.ipynb`

Export the aggregated dataset to:

`data/function_workloads/azure_2021_function_level_5min.csv`

The full aggregated dataset is not tracked in Git.

### Expected Processed Dataset

| Characteristic | Value |
|---|---:|
| Total invocations | 1,980,951 |
| Applications | 119 |
| Functions | 424 |
| Observation period | 14 days |
| Aggregation interval | 5 minutes |
| Function-window records | 1,709,568 |
| Total temporal windows | 4,032 |
| Training-period windows | 3,228 |
| Evaluation windows | 804 |
| Active evaluation function-windows | 24,199 |

## 5. Feature Engineering and Forecasting

Run the following commands from the repository root:

```sh
python scripts/create_function_ml_windows.py
python scripts/extract_function_tsfresh.py
python scripts/train_function_pycaret.py
python scripts/verify_timestamp_cv.py
python scripts/train_function_lstm.py
python scripts/generate_continuous_forecasts.py
```

The timestamp-based verification uses three strictly
separated chronological folds.

Random Forest remains the selected traditional machine
learning model based on MAE.

Corrected cross-validation results are stored in:

`results/verification/timestamp_cv/`

The original benchmark results are preserved for
transparency.

## 6. Continuous Resource Allocation

```sh
python scripts/continuous_function_simulator.py
python scripts/continuous_ml_simulator.py
python scripts/lstm_matched_budget.py
```

These experiments evaluate:

- Reactive allocation
- Recent-activity allocation
- Random Forest allocation
- LSTM allocation
- Resource capacities of 10, 20, 40, and 80
- Additional fixed-budget LSTM configurations

The continuous evaluation uses 804 five-minute windows,
equivalent to 67 hours.

## 7. Cached LLM Experiments

The original LLM experiments used Gemini to select
adaptive warm-resource budgets based on LSTM forecasts
and recent simulation statistics.

Two configurations were evaluated:

- Unconstrained resource budget reasoning
- Reasoning with an experimental 5% cold-start target

### Reproducing Original LLM Results

Use the original saved forecasts and cached decisions,
rather than newly generated forecasts.

Required artifacts:

- `results/function_workloads/continuous_forecasts.csv.gz`
- `results/function_workloads/llm_decisions.jsonl`
- `results/function_workloads/llm_constrained_decisions.jsonl`

If forecasts were regenerated during Section 5, use a
separate working copy containing the original forecasts
for cached LLM replay.

The original aggregated workload CSV is also required.

Run:

```sh
env -u GEMINI_API_KEY -u GOOGLE_API_KEY python scripts/continuous_llm_simulator.py

env -u GEMINI_API_KEY -u GOOGLE_API_KEY python scripts/continuous_llm_constrained.py
```

Both cached LLM experiments previously reproduced their
original allocation metrics with zero new API calls.

Cached decisions require matching simulation states.
Regenerated forecasts may produce different states.

## 8. Reinforcement Learning

```sh
python scripts/continuous_rl_simulator.py
python scripts/continuous_rl_simulator_v2.py
```

The experiments evaluate:

- Q-learning V1
- Q-learning V2
- Cold-start reward weights of 2, 5, and 10
- Fixed historical allocation controls

The agents are trained on earlier workload intervals
and evaluated using frozen policies.

## 9. Validation and Final Evaluation

```sh
python scripts/validate_simulator.py
python scripts/final_evaluation.py
python scripts/plot_final_results.py
```

Eight controlled tests previously passed for the core
ML/DL simulator.

The separate LLM and RL simulators have not undergone
the same eight controlled tests.

## 10. Expected Outputs

The main experimental outputs are stored in:

`results/function_workloads/`

| File | Description |
|---|---|
| `continuous_forecast_evaluation.csv` | Forecasting accuracy and inference overhead |
| `continuous_ml_policy_results.csv` | Conventional and predictive allocation |
| `lstm_matched_budget_results.csv` | Fixed-budget LSTM comparisons |
| `continuous_llm_results.csv` | Unconstrained LLM results |
| `continuous_llm_constrained_results.csv` | Target-based LLM results |
| `continuous_rl_results.csv` | Q-learning V1 results |
| `continuous_rl_v2_results.csv` | Q-learning V2 and fixed historical controls |
| `final_all_policy_results.csv` | Consolidated experimental configurations |
| `final_primary_comparison.csv` | Primary policy comparison |
| `simulator_validation.csv` | Core simulator validation |

Ten numbered comparative figure sets are available in:

`figures/final/`

Figures are provided in both PDF and PNG formats.

## 11. Reproducibility Status and Limitations

- Eight controlled core simulator tests previously passed.
- Previous baseline cold-start counts were reproduced.
- Both cached LLM experiments reproduced their original
  allocation metrics without new API calls.
- Forecasting accuracy reproduced at reported precision
  using existing extracted features.
- Execution times may vary across hardware.
- Cached LLM decisions require matching simulation states.
- Cold starts and latency penalties are simulated.
- Warm-resource occupancy does not represent measured
  physical memory consumption or infrastructure costs.
- Fresh-environment installation and complete end-to-end
  reproduction remain unverified.
- Rerunning experiments may overwrite existing outputs.

## 12. Supporting Documentation

- [Research Overview](../README.md)
- [Experiment Log](experiment_log.md)
- [Research Framework](research_framework.md)
- [Verification and Justification](verification_and_justification.md)
- [Experimental Results](../results/function_workloads/)
- [Final Figures](../figures/final/)
