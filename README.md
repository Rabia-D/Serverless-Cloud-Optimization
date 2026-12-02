# CP493: Intelligent Serverless Resource Management

**Undergraduate Directed Research | Faculty of Science, Wilfrid Laurier University**

**Research Supervisor:** Professor Mustafa Daraghmeh

**Project Board:** [CP493 Serverless Cloud Optimization](https://github.com/users/Rabia-D/projects/1)

## Research Overview

This research investigates intelligent resource management for serverless cloud computing using the Microsoft Azure Functions 2021 invocation trace.

The study compares machine learning, deep learning, LLM-assisted reasoning, and reinforcement learning to evaluate trade-offs between simulated cold-start frequency, resource utilization, and decision-making overhead.

## Research Questions

1. How effectively can ML/DL predict function-level workloads to support keep-warm and unload decisions?
2. Can LLM-assisted reasoning improve ML-based resource allocation decisions?
3. How do ML/DL, ML/DL + LLM, and RL compare in cold-start rates, resource utilization, and decision overhead?

## Dataset

**Primary Dataset:** Microsoft Azure Functions Invocation Trace 2021.

| Dataset characteristic | Value |
|---|---:|
| Total invocations | 1,980,951 |
| Applications | 119 |
| Functions | 424 |
| Observation period | 14 days |
| Aggregation interval | 5 minutes |
| Function-window records | 1,709,568 |
| Idle intervals | 93.92% |
| Training windows | 3,228 |
| Continuous evaluation windows | 804 |
| Active evaluation function-windows | 24,199 |

Function-level aggregation was performed using Databricks.

### Exploratory Experiments

- Top 10 highest-activity applications: 1,661,525 invocations.
- Random sample of 10 applications: 489,325 invocations.
- Dask aggregation validation.
- Preliminary OR-Tools resource allocation demonstration.
- Gradient Boosting forecasting and application-level simulation.
- Resource capacity and idle-timeout sensitivity analysis.

## Research Methodology

### Approach A: Machine Learning and Deep Learning

- Historical sliding-window features and tsfresh feature extraction.
- Benchmarking six regression models using PyCaret.
- Random Forest and LSTM workload forecasting.
- Prediction-based, capacity-constrained resource allocation.

### Approach B: LLM-Assisted Reasoning

- LSTM predictions provide estimated future invocation demand.
- Gemini interprets predicted demand and recent system performance.
- Structured responses determine adaptive warm-resource budgets.
- Decisions are made every 72 windows (six simulated hours).
- Unconstrained and explicit 5% cold-start target experiments are compared.

The LLM acts as a reasoning layer rather than a workload forecasting model.

### Approach C: Reinforcement Learning

- Tabular Q-learning with historical workload observations.
- Adaptive warm-resource budgets.
- Reward functions penalizing cold starts and idle warm resources.
- Two Q-learning implementations.
- Reward-weight sensitivity analysis using weights of 2, 5, and 10.
- Chronological training followed by frozen-policy evaluation.

## Experimental Results

### Continuous Workload Forecasting

| Model | MAE | RMSE |
|---|---:|---:|
| Random Forest | 0.9027 | 14.0767 |
| LSTM | 0.6188 | 14.2085 |

LSTM achieved lower overall MAE, while Random Forest achieved lower RMSE and better MAE during active workload periods.

### Comparative Resource Allocation

All primary configurations use the same continuous evaluation period and a maximum available capacity of 80 warm functions.

| Policy | Cold-start rate | Average warm functions |
|---|---:|---:|
| Reactive | 7.52% | 36.47 |
| Recent activity | 3.28% | 65.39 |
| Random Forest | 4.68% | 80.00 |
| LSTM | 3.03% | 80.00 |
| LSTM + Gemini | 17.38% | 30.03 |
| LSTM + Gemini (constrained) | 5.14% | 60.18 |
| Q-learning V1 | 5.95% | 56.27 |
| Q-learning V2 (weight = 5) | 8.58% | 50.73 |

### Key Findings

- LSTM achieved the lowest simulated cold-start rate among the primary configurations.
- Unconstrained LLM reasoning substantially reduced warm-resource occupancy but increased cold-start frequency.
- Introducing an explicit performance target reduced simulated cold starts by approximately 70.4% compared with unconstrained LLM reasoning.
- Constrained LLM reasoning achieved a 5.14% cold-start rate, narrowly missing the experimental 5% target.
- Fixed-budget LSTM achieved better performance than constrained Gemini at approximately matched resource occupancy.
- Reinforcement learning demonstrated adaptive allocation, although performance varied with state representation and reward configuration.

## Experimental Validation

- 35 experimental configurations consolidated.
- Common evaluation conditions and numerical metric consistency verified.
- Eight controlled tests passed for the core ML/DL simulator.
- Previous baseline cold-start counts reproduced.
- Seven final comparative figures generated in PNG and PDF formats.

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Simulated cold-start frequency
- Average warm-function occupancy
- Idle warm-resource rate
- Estimated cold-start latency penalties
- Forecasting and decision-making overhead

## Research Limitations

- Cold starts are simulated rather than directly observed in Azure.
- Warm-function occupancy is a proxy for memory consumption.
- The simulator assumes equal-sized resource slots and instantaneous proactive warming.
- Cold-start latency penalties use an assumed value of 500 milliseconds.
- Evaluation uses one 14-day invocation trace.
- LLM results represent individual experimental runs.
- RL evaluation uses a fixed random seed.
- The separate LLM and RL simulators have not undergone the same eight controlled tests as the ML/DL simulator.

## Tools and Technologies

- Python 3.11.9
- pandas and NumPy
- Databricks
- scikit-learn and PyCaret
- tsfresh
- PyTorch
- Google Gemini API
- NumPy-based tabular Q-learning
- Matplotlib
- Git and GitHub

Dask and Google OR-Tools were used during exploratory research.

## Repository Structure

- `data/` — Dataset-related files
- `docs/` — Research documentation
- `figures/` — Exploratory and experimental visualizations
- `figures/final/` — Final comparative research figures
- `models/` — Model-related files
- `notebooks/` — Databricks preprocessing notebook
- `results/` — Experimental outputs and validation results
- `scripts/` — Preprocessing, forecasting, simulation, and evaluation
- `requirements.txt` — Primary Python dependencies
## Reproduction Instructions

See [Reproducibility Guide](docs/reproducibility.md) for setup and execution commands.
