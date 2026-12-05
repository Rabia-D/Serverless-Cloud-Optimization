# Experimental Verification and Methodological Justification

## 1. Experimental Verification

The following checks were completed on December 5, 2026:

- Verified historical features across 141,616 samples.
- Confirmed chronological training and testing separation.
- Corrected cross-validation to eliminate shared timestamps.
- Confirmed Random Forest remained the lowest-MAE ML model.
- Recalculated forecasting metrics across 340,896 predictions.
- Passed all eight controlled core simulator tests.
- Verified summary metrics for 14 LLM, RL, and fixed
  historical configurations.
- Confirmed consistency across 35 consolidated configurations.

Original experimental results were preserved.

## 2. Dataset and Preprocessing Choices

### Azure Functions 2021

The Azure 2021 trace was selected as the primary dataset
following supervisor feedback. It provides real serverless
invocation patterns across 424 functions and 119 applications.

### Five-Minute Aggregation

Five-minute windows provide a consistent temporal resolution
for short-term workload prediction and resource allocation.

### Historical Observation Window

The previous 24 windows represent two hours of workload
history. This provides recent temporal context for predicting
the next five-minute interval.

The aggregation interval and historical window length are
experimental design choices rather than optimized parameters.

## 3. Model Selection

### Random Forest

Six traditional machine learning models were compared using
chronological cross-validation.

Corrected cross-validation results:

| Model | MAE | RMSE |
|---|---:|---:|
| Random Forest | 1.2684 | 23.4094 |
| Extra Trees | 1.2718 | 23.3166 |
| Gradient Boosting | 1.3637 | 23.5009 |
| Decision Tree | 1.5599 | 33.1945 |
| Linear Regression | 1.6852 | 32.3451 |
| Ridge | 1.6881 | 32.4469 |

Random Forest was selected based on the lowest MAE.
Extra Trees achieved a lower RMSE, demonstrating that
Random Forest was not superior across every metric.

### LSTM

LSTM was selected as a deep learning approach capable of
modelling temporal relationships in invocation sequences.

Continuous forecasting results:

| Metric | Random Forest | LSTM |
|---|---:|---:|
| Overall MAE | 0.9027 | 0.6188 |
| Overall RMSE | 14.0767 | 14.2085 |
| Active MAE | 6.5145 | 7.6524 |
| Idle MAE | 0.4739 | 0.0814 |

LSTM achieved approximately 31.45% lower overall MAE.
However, Random Forest performed better on active
workloads and overall RMSE.

The high proportion of idle observations must therefore
be considered when interpreting overall forecasting accuracy.

LSTM achieved the lowest simulated cold-start rate across
all four tested resource capacities.

## 4. LLM-Assisted Reasoning

Gemini was introduced as a reasoning layer rather than
a workload forecasting model.

LSTM predictions determine function rankings, while
Gemini determines the warm-resource budget.

Using LSTM as the forecasting backbone allows the
effect of adding an LLM reasoning layer to be examined
against fixed-budget LSTM allocation.

Random Forest with Gemini was not evaluated. Therefore,
LSTM cannot be claimed to be the optimal LLM backbone.

### Decision Interval

Gemini selects a resource budget every 72 windows,
equivalent to six simulated hours.

This reduces API call frequency but limits responsiveness
to sudden workload changes.

The decision interval was not optimized experimentally.

### Unconstrained and Constrained Reasoning

The unconstrained configuration balances cold starts
against unnecessary resource occupancy without an
explicit performance target.

The constrained configuration introduces an experimental
5% cold-start target.

| Configuration | Cold-start rate | Avg. warm functions |
|---|---:|---:|
| Unconstrained Gemini | 17.38% | 30.03 |
| Constrained Gemini | 5.14% | 60.18 |

The constrained configuration reduced simulated cold
starts by approximately 70.42% relative to the
unconstrained configuration.

However, this improvement required substantially greater
resource occupancy, and the 5% target was not fully met.

The target was introduced after the initial experiment
and should be interpreted as an exploratory improvement,
not a guaranteed service-level agreement.

### Matched-Budget Comparison

| Policy | Cold-start rate | Avg. warm functions |
|---|---:|---:|
| Fixed LSTM (30) | 19.15% | 30.00 |
| Unconstrained Gemini | 17.38% | 30.03 |
| Fixed LSTM (60) | 4.17% | 60.00 |
| Constrained Gemini | 5.14% | 60.18 |

Unconstrained Gemini improved cold-start performance
relative to fixed-budget LSTM at similar occupancy.

However, fixed-budget LSTM at 60 outperformed constrained
Gemini on both cold-start frequency and average occupancy.

LLM reasoning therefore does not consistently improve
resource allocation compared with simpler policies.

## 5. Reinforcement Learning

Tabular Q-learning was selected as a lightweight method
for learning adaptive resource budgets.

V1 uses historical demand states, while V2 incorporates
historical demand quantiles and retained warm occupancy.

The reward function penalizes simulated cold starts
and idle warm resources:

    Reward = -(cold_weight * cold_starts + idle_warm)

A primary cold-start weight of 5 was evaluated alongside
weights of 2 and 10.

| Reward weight | Cold-start rate | Avg. warm functions |
|---|---:|---:|
| 2 | 24.78% | 31.95 |
| 5 | 8.58% | 50.73 |
| 10 | 12.74% | 46.41 |

Weight 5 achieved the lowest cold-start rate among
the three tested V2 configurations.

Increasing the penalty weight did not consistently
improve performance.

### Fixed Historical Comparison

| Policy | Cold-start rate | Avg. warm functions |
|---|---:|---:|
| Q-learning V1 | 5.95% | 56.27 |
| Q-learning V2 (weight 5) | 8.58% | 50.73 |
| Fixed historical (50) | 8.00% | 49.82 |
| Fixed historical (60) | 4.77% | 58.29 |

Fixed historical allocation at budget 50 outperformed
RL V2 at weight 5 on both evaluation metrics.

RL V1 and V2 use different state representations and
resource retention mechanisms. Their comparison is
not a controlled single-variable ablation.

Only one random seed was evaluated. Improved training
rewards do not establish convergence or generalizability.

## 6. Evaluation Metrics

### Simulated Cold-Start Rate

    Cold-start rate = Cold function-windows /
                      Active function-windows

All primary policies use the same 24,199 active
function-windows across 804 evaluation windows.

A cold start represents an active function-window
without a pre-existing warm allocation. It does not
represent a directly measured invocation-level cold start.

### Average Warm-Resource Occupancy

    Average warm occupancy = Total warm function-windows /
                             Number of evaluation windows

This measures the average number of warm functions.

It is a resource consumption proxy rather than a
measurement of physical memory in MB or GB.

### Idle Warm-Resource Rate

    Idle warm rate = Idle warm function-windows /
                     Total warm function-windows

This measures the proportion of warm allocations
that receive no invocations during the current window.

### Estimated Latency Penalty

    Estimated penalty = Simulated cold starts * 500 ms

The 500 ms penalty is an experimental assumption,
not measured Azure Functions latency.

### Decision Overhead

Decision overhead measures computational time associated
with forecasting, allocation, or adaptive budget selection.

LLM overhead includes successful API response times,
amortized across the evaluation windows.

Failed API request latency is not included in the
reported successful-response timing.

Timing comparisons are hardware-dependent, and measurement
boundaries differ between implementations.

## 7. Primary Policy Comparison

All primary policies use a maximum capacity of 80.

| Policy | Cold-start rate | Avg. warm functions |
|---|---:|---:|
| Reactive | 7.52% | 36.47 |
| Recent activity | 3.28% | 65.39 |
| Random Forest | 4.68% | 80.00 |
| LSTM | 3.03% | 80.00 |
| LSTM + Gemini | 17.38% | 30.03 |
| Constrained LSTM + Gemini | 5.14% | 60.18 |
| Q-learning V1 | 5.95% | 56.27 |
| Q-learning V2 | 8.58% | 50.73 |

LSTM reduced simulated cold starts by approximately
59.70% relative to reactive allocation.

However, LSTM maintained approximately 2.19 times
the average warm-resource occupancy.

Equal maximum capacity does not imply equal resource
consumption. Matched-budget experiments are therefore
important for interpreting comparative performance.

## 8. Simulation Assumptions and Limitations

- Evaluation uses one historical Azure workload trace.
- Results are based on simulation rather than live deployment.
- Each function occupies one abstract warm-resource slot.
- Actual function memory requirements are not modelled.
- Proactive warming is assumed to occur immediately.
- Prewarming costs and initialization delays are not modelled.
- Cold starts are counted at function-window granularity.
- Proactive policies replace their warm allocation each window.
- Reactive allocation relies on retained resource state.
- RL V1 does not incorporate persistent warm-state retention.
- RL V2 uses retained occupancy in its state representation.
- LLM decision intervals and performance targets were not optimized.
- Only one LLM forecasting backbone was evaluated.
- RL experiments use one random seed.
- Independent replay of every policy remains unverified.
- Saved model checkpoint provenance was not independently established.
- Complete fresh-environment reproduction remains unverified.
- Actual request latency, P95 latency, memory usage, and
  monetary cloud costs were not directly measured.

## 9. Overall Interpretation

The experiments demonstrate trade-offs between cold-start
prevention, warm-resource occupancy, and decision overhead.

Prediction-based allocation achieved strong cold-start
performance but required greater resource occupancy.

LLM-assisted reasoning demonstrated adaptive budget
selection, although its benefits depended on the
specified objective and comparison baseline.

Reinforcement learning demonstrated adaptive decision-making,
but simpler historical policies remained competitive.

No single approach consistently outperformed every
alternative across all evaluation metrics.

These findings support the importance of evaluating
AI-driven resource management against strong conventional
baselines and explicit resource constraints.