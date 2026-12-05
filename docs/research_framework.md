# Final Research Framework

## 1. Research Objective

Compare machine learning, deep learning, LLM-assisted reasoning, and reinforcement learning for intelligent serverless resource management using the Azure Functions 2021 invocation trace.

The objective is to evaluate the trade-offs between simulated cold-start frequency, warm-resource occupancy, and decision-making overhead.

## 2. Dataset and Preprocessing

- 1,980,951 invocations
- 119 applications and 424 functions
- 14 days of workload activity
- Five-minute aggregation intervals
- 1,709,568 function-window records
- 93.92% idle intervals

Databricks was used for function-level aggregation. Historical features were generated using sliding windows and tsfresh.

The chronological split contains 3,228 training-period windows and 804 continuous evaluation windows.

## 3. Comparative AI Framework

### Approach A: ML/DL Prediction

Random Forest and LSTM predict next-window invocation counts using the previous 24 workload windows.

Predicted invocation counts determine function rankings. Functions with the highest positive predictions are selected for proactive warming within the available capacity.

Reactive and recent-activity policies provide conventional baselines.

### Approach B: LLM-Assisted Reasoning

Gemini receives LSTM predictions, recent workload statistics, current resource occupancy, and recent simulation outcomes.

The LLM selects a warm-resource budget rather than predicting future invocations.

Two configurations are evaluated:

- Unconstrained reasoning balancing cold starts and resource occupancy.
- Reasoning with an explicit experimental cold-start target of 5%.

Budget decisions occur every 72 windows, equivalent to six simulated hours.

Structured JSON responses are validated and cached for reproducibility.

### Approach C: Reinforcement Learning

Tabular Q-learning selects adaptive warm-resource budgets based on historical workload conditions.

Available actions range from 10 to 80 warm functions in increments of 10.

V1 uses historical demand states. V2 incorporates demand quantiles and warm-resource occupancy.

The reward function is:

    Reward = -(alpha * cold_starts + idle_warm_functions)

The primary cold-start penalty weight is 5, with additional sensitivity experiments using weights of 2 and 10.

Agents are trained for 50 episodes using earlier workload periods and evaluated using frozen policies.

## 4. Trace-Replay Simulation

The evaluation implementations use comparable chronological workload replay and capacity constraints.

At each evaluation window:

1. Observe available historical workload information.
2. Generate forecasts or retrieve a learned allocation decision.
3. Determine the warm-resource allocation.
4. Reveal actual invocation activity.
5. Record simulated cold starts and warm-resource occupancy.
6. Update resource state where applicable.
7. Continue to the next window.

The continuous ML/DL, LLM, and RL V2 implementations incorporate a 15-minute idle timeout. RL V1 uses a simplified allocation environment without persistent warm-state retention.

The assumed cold-start penalty is 500 milliseconds.

## 5. Evaluation Methodology

All primary policies are evaluated over 804 continuous test windows containing 24,199 active function-windows.

Evaluation metrics include:

- MAE and RMSE
- Simulated cold-start frequency
- Average warm-function occupancy
- Idle warm-resource rate
- Estimated cold-start latency penalties
- Forecasting and decision overhead

Additional experiments examine resource capacity, matched-budget allocation, LLM performance objectives, and RL reward sensitivity.

## 6. Validation

- Forecast alignment with actual workload records.
- Capacity and numerical metric consistency checks.
- Reproduction of previous baseline cold-start counts.
- Eight controlled core simulator tests passed.
