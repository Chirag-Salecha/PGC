# PipeOpt — System Architecture

PipeOpt is a modular framework for studying pipeline-parallel scheduling, memory modeling, adaptive microbatch selection, stage balancing, and single-GPU / multi-GPU benchmarking.

## Architecture Diagram

```mermaid
flowchart TD
    CFG["Configuration\n(P stages, M microbatches, times, comm delay, budget)"]
    CFG --> SIM["Scheduling Engine\nsrc/schedulers/pipeline_simulator.py"]
    CFG --> MEM["Memory Estimator & Profiler\nmemory_estimator.py + memory_profiler.py"]
    CFG --> BAL["Stage Balancer\nsrc/schedulers/stage_balancer.py"]
    CFG --> BENCH["GPU Benchmarking Suite\nsrc/benchmarks/ + src/models/"]
    CFG --> DIST["Distributed 2-Stage Executor\nsrc/distributed/pipeline_executor.py"]

    SIM --> GP["GPipe"]
    SIM --> F1["Non-Interleaved 1F1B"]
    SIM --> IL["Interleaved 1F1B (virtual stages)"]
    GP & F1 & IL --> VAL["Detailed Schedule Validator\n(completeness, overlap, deps, deadlock)"]

    VAL --> OPT["Adaptive Microbatch Optimizer\nmicrobatch_optimizer.py"]
    MEM --> OPT
    BAL --> OPT

    OPT --> VIS["Visualization & Dashboard\nplots.py + timeline.py + app.py"]
    BENCH --> VIS
    DIST --> VIS
    VIS --> OUT["CSVs (results/), Graphs (graphs/), Reports (reports/), Logs (logs/)"]
```

## Module Responsibilities

| Module | Nature | Responsibility |
|---|---|---|
| `src/schedulers/pipeline_simulator.py` | Simulated | Discrete-event simulation for GPipe, 1F1B, Interleaved 1F1B, alpha-beta comm model, detailed validation |
| `src/schedulers/memory_analysis.py` | Modeled | Exact event-sweep activation retention tracking (raw chunk counts, normalized stage units, timelines) |
| `src/schedulers/memory_estimator.py` | Modeled | Analytical separation of parameter, gradient, optimizer-state, activation, and temp-buffer memory |
| `src/schedulers/memory_profiler.py` | Measured | Real PyTorch CUDA profiling (`max_memory_allocated`, `max_memory_reserved`) vs analytical estimates |
| `src/schedulers/microbatch_optimizer.py` | Modeled | Budget-constrained maximization of modeled throughput with ranking, baseline comparison, and rationale |
| `src/schedulers/stage_balancer.py` | Simulated | Bottleneck detection, imbalance ratio, equal-compute redistribution, DP contiguous layer-cost partitioning |
| `src/models/architectures.py` | Real PyTorch | `MLPBaseline` (512→1024→1024→10), `SimpleCNN`, `SmallResNet`, `SmallTransformer`, 2-stage MLP split |
| `src/benchmarks/gpu_microbatch_benchmark.py` | Measured | Single-run GPU microbatch gradient-accumulation benchmark (allocated + reserved memory) |
| `src/benchmarks/gpu_microbatch_repeated.py` | Measured | Randomized multi-trial GPU benchmark saving mean, median, std, time, alloc & reserved memory |
| `src/benchmarks/model_comparison.py` | Measured | Multi-model GPU benchmark (MLP, CNN, SmallResNet, SmallTransformer) with OOM guard |
| `src/benchmarks/hardware_microbatch_optimizer.py` | Measured | Selects fastest feasible microbatch from recorded GPU summary CSV under a memory budget |
| `src/distributed/pipeline_executor.py` | Distributed / Validation | 2-stage `torch.distributed` (NCCL/Gloo) pipeline; single-device gradient-equivalence fallback when `< 2` GPUs |
| `src/visualization/timeline.py` | Plot | Non-blocking stage timeline plots for any stage count (GPipe, 1F1B, Interleaved 1F1B) |
| `src/visualization/plots.py` | Plot | Full suite of comparison plots saved to `graphs/` |
| `run_demo.py` | Entrypoint | Reliable one-command demo (`--quick`, `--full`, `--simulation-only`, `--gpu-only`) with logging |
| `app.py` | UI | Offline interactive Streamlit dashboard covering overview, schedules, memory, optimizer, GPU benchmarks, results |

## Separation of Evidence Types

PipeOpt strictly separates three data categories across code, CSVs, graphs, dashboard, and documentation:
1. **Simulated:** Discrete-event pipeline timelines, makespan, utilization, idle time, communication hops, stage redistribution.
2. **Modeled:** Analytical tensor-size calculations for activations, parameters, gradients, optimizer states, and temporary buffers.
3. **Measured:** Physical PyTorch CUDA runs using synchronization, warm-up exclusion, and peak memory statistics.
