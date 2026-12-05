# Reproducibility Guide

## Environment

Original experiments used Python 3.11.9 on macOS with Apple Silicon and PyTorch MPS acceleration.

Dependencies are recorded in `requirements.txt` and `requirements-lock.txt`.

## Setup

```sh
git clone https://github.com/Rabia-D/Serverless-Cloud-Optimization.git
cd Serverless-Cloud-Optimization
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Preparation

Dataset source:
https://github.com/Azure/AzurePublicDataset

Download the Azure Functions 2021 invocation trace.

Use the Databricks notebook:
`notebooks/01_Azure_2021_Function_Aggregation.ipynb`

Export the aggregated dataset to:
`data/function_workloads/azure_2021_function_level_5min.csv`

Expected dataset:

- 1,980,951 invocations
- 119 applications
- 424 functions
- 1,709,568 function-window records
- 4,032 five-minute windows

## Feature Engineering and Forecasting

```sh
python scripts/create_function_ml_windows.py
python scripts/extract_function_tsfresh.py
python scripts/train_function_pycaret.py
python scripts/train_function_lstm.py
python scripts/generate_continuous_forecasts.py
```

## Continuous Resource Allocation

```sh
python scripts/continuous_function_simulator.py
python scripts/continuous_ml_simulator.py
python scripts/lstm_matched_budget.py
```

## Cached LLM Experiments

Preserve the original continuous forecasts and cached decision files:

- `results/function_workloads/continuous_forecasts.csv.gz`
- `results/function_workloads/llm_decisions.jsonl`
- `results/function_workloads/llm_constrained_decisions.jsonl`

Use the original forecasts for cached replay rather than regenerated predictions.

```sh
env -u GEMINI_API_KEY -u GOOGLE_API_KEY python scripts/continuous_llm_simulator.py
env -u GEMINI_API_KEY -u GOOGLE_API_KEY python scripts/continuous_llm_constrained.py
```

Both experiments reproduced their original allocation metrics with zero new API calls using saved forecasts and cached decisions.

## Reinforcement Learning

```sh
python scripts/continuous_rl_simulator.py
python scripts/continuous_rl_simulator_v2.py
```

## Final Evaluation and Figures

```sh
python scripts/validate_simulator.py
python scripts/final_evaluation.py
python scripts/plot_final_results.py
```

## Expected Outputs

- `results/function_workloads/final_all_policy_results.csv`
- `results/function_workloads/final_primary_comparison.csv`
- `results/function_workloads/simulator_validation.csv`
- `figures/final/`

## Reproducibility Notes

- Eight controlled core simulator tests passed.
- Both cached LLM experiments reproduced successfully.
- Forecasting accuracy reproduced at reported precision using existing extracted features.
- Execution times may vary across hardware.
- setuptools 80.9.0 is pinned for tsfresh compatibility.
- Fresh-environment installation and complete end-to-end reproduction remain unverified.
- Cached LLM decisions require matching simulation states.
- Rerunning experiments may overwrite existing outputs. Use a separate working copy to preserve original results.


## Timestamp-Based Cross-Validation

After generating historical features, run:

    python scripts/verify_timestamp_cv.py

The corrected benchmark uses three strictly separated timestamp-based folds.

Outputs: results/verification/timestamp_cv/

Random Forest remains the selected model under MAE.
Original benchmark results are preserved for transparency.
