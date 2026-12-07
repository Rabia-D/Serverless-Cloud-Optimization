# CP493: Intelligent Serverless Resource Management

**Undergraduate Directed Research | Faculty of Science, Wilfrid Laurier University**

**Research Supervisor:** Professor Mustafa Daraghmeh

**Project Board:** [CP493 Serverless Cloud Optimization](https://github.com/users/Rabia-D/projects/1)

## Research Overview

This research investigates intelligent resource management for serverless cloud computing using the Microsoft Azure Functions 2021 invocation trace.

The study compares machine learning, deep learning, LLM-assisted reasoning, and reinforcement learning to evaluate trade-offs between simulated cold-start frequency, resource utilization, and decision-making overhead.

## Research Questions

1. How do predictive and adaptive allocation approaches compare for serverless resource management?
2. What are the trade-offs between simulated cold-start prevention, warm-resource occupancy, and computational overhead?
3. Does increased model complexity provide measurable benefits over simpler allocation policies?

## Dataset

**Primary Dataset:** [Microsoft Azure Functions Invocation Trace 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md).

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

All primary configurations use the same 804 five-minute evaluation windows (67 hours), containing 24,199 active function-windows, and a maximum available capacity of 80 warm-function slots. Actual average occupancy varies by policy. Cold-start rates are measured per active function-window, not per invocation.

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

- LSTM achieved the lowest simulated cold-start rate across all four evaluated capacities (10, 20, 40 and 80).
- At a maximum capacity of 80, LSTM produced 59.70% fewer simulated cold starts than reactive allocation, but maintained higher average occupancy.
- At equal occupancy, LSTM produced 35.30% fewer simulated cold starts and required 79.72% less measured computational overhead than Random Forest.
- Recent-activity allocation maintained 18.26% fewer warm functions and required approximately 98.7% less measured computational overhead than LSTM, with a cold-start rate only 0.25 percentage points higher (3.28% versus 3.03%).
- At approximately 30 warm slots, Gemini reduced simulated cold starts by 9.28% compared with fixed-budget LSTM. At approximately 60 slots, fixed-budget LSTM performed better (4.17% versus 5.14%).
- Target-based Gemini reduced cold starts by 70.42% compared with unconstrained Gemini while approximately doubling average occupancy. It narrowly missed the experimental 5% target.
- Fixed historical allocation at a budget of 50 produced 6.74% fewer simulated cold starts than Q-learning V2 (weight = 5), with slightly lower average occupancy.

The results suggest that effective allocation depends on both which functions are kept warm and how many warm slots are allocated. Additional AI complexity did not consistently outperform simpler policies under the evaluated conditions.

## Experimental Validation

- 35 experimental configurations consolidated.
- Common evaluation conditions and numerical metric consistency verified.
- Eight controlled tests passed for the core ML/DL simulator.
- Previous baseline cold-start counts reproduced.
- Ten numbered comparative figure sets generated in PNG and PDF formats; selected figures are included in the manuscript.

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
- Warm-function occupancy is a proxy for resource consumption, not a measurement of physical memory or infrastructure costs.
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
- `requirements-lock.txt` — Recorded dependency versions

## Reproduction Instructions

See the [Reproducibility Guide](docs/reproducibility.md) for environment setup, dataset preparation and execution commands. The full function-level workload CSV is not tracked in Git; use the Azure dataset and Databricks preprocessing workflow to prepare it before running the experiments.

Additional documentation:

- [Experiment log](docs/experiment_log.md)
- [Verification and methodological justification](docs/verification_and_justification.md)
- [Research framework](docs/research_framework.md)
- [Final figures](figures/final/)
- [Experimental results](results/function_workloads/)

The saved outputs and documented validation checks support the reported results. A complete end-to-end reproduction from a fresh environment has not yet been verified.
