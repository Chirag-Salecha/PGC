# Architecture

```mermaid
flowchart LR
  C[Configuration] --> S[Scheduling simulator] --> V[Validation] --> M[Memory model] --> O[Microbatch optimizer] --> R[Results and graphs]
  H[Hardware detection] --> B[Single-GPU benchmarks] --> R
```

| Path | Role |
|---|---|
| `src/schedulers/` | Simulator, memory analysis/estimator/profiler, optimizer, stage balancer |
| `src/benchmarks/` | GPU, multi-model, communication and sweep scripts |
| `src/models/` | MLP, CNN, SmallResNet, SmallTransformer |
| `src/distributed/` | Pipeline prototype; **multi-GPU execution NOT VERIFIED** |
| `src/visualization/` | Plots and timelines |
| `run_demo.py`, `demo.py`, `app.py` | Command-line demos and Streamlit dashboard |
