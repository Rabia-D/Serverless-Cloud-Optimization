# CP493: Intelligent Serverless Resource Management

**Undergraduate Directed Research | Faculty of Science, Wilfrid Laurier University**

**Research Supervisor:** Professor Mustafa Daraghmeh

**Project Board:** [CP493 Serverless Cloud Optimization](https://github.com/users/Rabia-D/projects/1)

## Research Overview

This research investigates intelligent resource management for serverless cloud computing environments using the Microsoft Azure Functions 2021 dataset.

The research explores how machine learning, deep learning, large language models, and reinforcement learning can improve resource allocation decisions while balancing cold-start frequency, resource utilization, and system performance.

## Research Questions

1. How effectively can ML/DL predict function-level workloads to support keep-warm and unload decisions?
2. Can LLM-assisted reasoning improve ML-based resource allocation decisions?
3. How do ML/DL, ML/DL + LLM, and RL compare in cold-start rates, resource utilization, and decision overhead?

## Research Objective

Compare three approaches for serverless resource management:

1. **ML/DL:** Predict future invocation activity and apply a resource allocation policy.
2. **ML/DL + LLM:** Use workload predictions and LLM-assisted reasoning to refine resource allocation decisions.
3. **Reinforcement Learning:** Learn adaptive keep-warm and unload decisions through simulated feedback.

## Dataset

**Primary Dataset:** Microsoft Azure Functions Invocation Trace 2021.

### Initial Application-Level Experiments

- 10 highest-activity applications
- 1,661,525 invocations
- 40,320 five-minute workload records

### Random Application Sampling

- 10 randomly selected applications from 119 applications
- 489,325 invocations
- 40,320 five-minute workload records

### Function-Level Analysis

- 1,980,951 total invocations
- 119 applications
- 424 functions
- 14 days of workload activity
- 1,709,568 five-minute workload records
- 93.92% idle intervals

Function-level aggregation was performed using Databricks.

## Research Methodology

1. Dataset preprocessing and function-level aggregation.
2. Workload characterization and visualization.
3. Sliding-window preprocessing and tsfresh feature extraction.
4. ML/DL workload prediction.
5. Prediction-based, LLM-assisted, and RL-based resource allocation.
6. Trace-driven simulation and comparative evaluation.

## Current Progress

- Completed literature review and research gap identification.
- Completed initial application-level workload analysis.
- Implemented Gradient Boosting forecasting and preliminary resource allocation simulation.
- Conducted sensitivity analysis across resource capacities and idle timeouts.
- Expanded workload analysis through random application sampling.
- Completed function-level aggregation using Databricks.
- Generated 141,616 supervised learning samples.
- Extracted additional time-series features using tsfresh.
- Benchmarked six regression models using PyCaret.
- Evaluated prediction performance across different workload patterns.
- Compared four resource allocation policies across four warm-function capacities.

## Preliminary Results

### Function-Level ML Benchmarking

| Metric | Random Forest |
|---|---:|
| Cross-validation MAE | 1.2737 |
| Test MAE | 1.2695 |
| Test RMSE | 19.9048 |
| Active workload MAE | 9.1214 |

Random Forest achieved the lowest cross-validation MAE among the six regression models. Although the last-value baseline performed better overall on the test set, Random Forest achieved a lower MAE during active periods.

### Resource Allocation

Simulated cold-start rates at a capacity of 40 warm functions:

| Policy | Cold-Start Rate |
|---|---:|
| Random Forest | 19.31% |
| Recent Activity | 26.91% |
| Last-Value | 29.45% |

These preliminary experiments use sampled evaluation windows rather than continuous lifecycle simulation. Cold starts are simulated rather than directly measured on Azure.

## Evaluation Metrics

- MAE and RMSE for forecasting models
- Simulated cold-start frequency
- Warm-resource utilization
- Idle warm-resource rate
- Estimated latency penalties
- Decision-making overhead

## Tools and Technologies

- Python, pandas, NumPy, and Dask
- Databricks
- scikit-learn and PyCaret
- tsfresh
- Matplotlib
- PyTorch (planned deep learning implementation)
- Git and GitHub

## Repository Structure

- `data/` - Dataset-related files
- `docs/` - Research documentation
- `figures/` - Workload and experimental visualizations
- `models/` - Model-related files
- `notebooks/` - Databricks aggregation notebook
- `results/` - Experimental results
- `scripts/` - Preprocessing, forecasting, simulation, and evaluation scripts

## Next Steps

- [ ] Implement LSTM workload forecasting.
- [ ] Develop a continuous function-level trace-replay simulator.
- [ ] Implement LLM-assisted resource allocation.
- [ ] Develop a simplified reinforcement learning policy.
- [ ] Compare all three approaches under consistent experimental conditions.
- [ ] Finalize reproducibility documentation.
- [ ] Complete the final research manuscript and presentation.

## Research Status

**Ongoing Undergraduate Directed Research — Wilfrid Laurier University**

Application-level and function-level workload analysis, ML benchmarking, and preliminary resource allocation experiments have been completed. Deep learning, LLM-assisted reasoning, reinforcement learning, and final comparative evaluation remain planned or in development.
