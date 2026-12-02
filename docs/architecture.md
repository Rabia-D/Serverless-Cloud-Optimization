
# Research Architecture

```mermaid
flowchart TD
    A["Azure Functions 2021<br/>1,980,951 invocations"]
    B["Databricks Preprocessing<br/>424 functions · 5-minute windows"]
    C["Historical Features<br/>Sliding windows and tsfresh"]
    D["Chronological Train/Test Split"]

    A --> B --> C --> D

    D --> E["ML/DL Forecasting<br/>Random Forest and LSTM"]
    D --> G["Reinforcement Learning<br/>Q-learning V1 and V2"]

    E --> H["Prediction-Based Allocation<br/>Fixed resource budget"]
    E --> F["Gemini Reasoning<br/>Predictions and system state"]

    F --> I["Adaptive LLM Budget<br/>Unconstrained / 5% target"]
    G --> J["Learned Adaptive Budget"]

    H --> K["Capacity-Constrained Allocation"]
    I --> K
    J --> K

    D --> N["Conventional Baselines<br/>Reactive and Recent Activity"]
    N --> L

    K --> L["Continuous Trace-Replay Evaluation<br/>804 evaluation windows"]

    L --> M["Comparative Evaluation<br/>Cold starts · Resource occupancy<br/>Decision overhead"]

    classDef data fill:#e2e8f0,stroke:#64748b,color:#111
    classDef ml fill:#dbeafe,stroke:#2563eb,color:#111
    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#111
    classDef rl fill:#dcfce7,stroke:#16a34a,color:#111

    class A,B,C,D,K,L,M,N data
    class E,H ml
    class F,I llm
    class G,J rl
```

## Framework Description

The framework compares three AI-based resource
management approaches using the Azure 2021 trace.

Random Forest and LSTM predict workload demand.
Gemini uses LSTM predictions and system state to
select resource budgets. Q-learning learns adaptive
budgets through simulated feedback.

All approaches are evaluated over the same test
period, with differences in simulator implementation
documented in research_framework.md.
```
