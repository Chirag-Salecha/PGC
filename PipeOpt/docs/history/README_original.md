# PipeOpt — An Adaptive Microbatch and Pipeline Scheduling Framework

**KLE Technological University** · Parallel and GPU Computing (Project No. 20, Team 8)  
*Chirag Salecha · Achyuth R H · Adarsh M R*

PipeOpt is a reproducible software simulation, memory-modeling, optimization, and PyTorch CUDA benchmarking framework for studying pipeline-parallel deep learning schedules.

> **Evidence transparency:** PipeOpt strictly separates **Simulated** (multi-stage discrete-event pipeline timelines & stage balancing), **Modeled** (analytical memory breakdown), and **Measured** (real PyTorch CUDA throughput & memory profiling) results.

---

## Features

1. **Pipeline Scheduling Engine** (`src/schedulers/pipeline_simulator.py`):
   - GPipe (all forwards, then all backwards)
   - Simplified non-interleaved 1F1B (warm-up, steady-state, drain)
   - **Megatron-LM-style virtual-stage Interleaved 1F1B** (`num_chunks >= 1`) with intra- vs inter-device communication accounting
   - Detailed schedule validator (`validate_schedule_detailed()`): checks missing tasks, duplicates, timing errors, physical-stage overlap, forward/backward dependencies, and deadlocks
2. **Memory Analysis & Real CUDA Profiling** (`src/schedulers/memory_analysis.py`, `memory_estimator.py`, `memory_profiler.py`):
   - Analytical separation of parameters, gradients, optimizer states (Adam/SGD), activations, and temporary buffers
   - Real PyTorch CUDA profiling (`torch.cuda.max_memory_allocated`, `max_memory_reserved`) with prediction error %
3. **Adaptive Microbatch Optimizer** (`src/schedulers/microbatch_optimizer.py`):
   - Maximizes modeled throughput subject to peak stage memory `<=` budget across GPipe, 1F1B, and Interleaved 1F1B
   - Explicit rejection reasons, candidate ranking, baseline comparison, and human-readable rationale
4. **Stage Balancing** (`src/schedulers/stage_balancer.py`):
   - Bottleneck detection, imbalance ratio, equal-compute redistribution, and exact DP contiguous layer-cost partitioning
5. **Real Single-GPU Benchmarks** (`src/benchmarks/`):
   - Preserved MLP baseline (`512 -> 1024 -> 1024 -> 10`) with randomized multi-trial timing & reserved memory
   - Multi-model comparison: `MLP`, `SimpleCNN`, `SmallResNet`, `SmallTransformer`
   - Hardware-aware optimizer over measured GPU CSVs
6. **Distributed 2-Stage Pipeline Module** (`src/distributed/pipeline_executor.py`):
   - Real `torch.distributed` (NCCL/Gloo) 2-stage pipeline executor for 2+ GPU machines
   - Single-device gradient-equivalence validation fallback when `< 2` GPUs are present (never fabricates multi-GPU data)
7. **Offline Streamlit Dashboard** (`app.py`):
   - Interactive 6-tab lab for overview, scheduling timeline clock, memory analysis, optimizer, live/saved GPU benchmarks, and reports
8. **Automated Test Suite** (`tests/`):
   - **119 passed, 1 skipped** (`pytest`), with multi-GPU NCCL test cleanly skipped on single-GPU hardware

---

## Active Verified Hardware

| Property | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU (1 physical GPU) |
| Compute Capability | 8.6 (Ampere) |
| VRAM | 6,144 MiB (6.0 GB) |
| Driver / CUDA | 596.08 / CUDA 13.2 |
| Python / PyTorch | 3.14.7 / 2.15.0+cu132 (`cuda_available = True`) |

---

## Installation

```powershell
# Using the existing repository virtual environment (Windows)
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib pytest plotly streamlit pillow
```

> Do **not** overwrite the CUDA-enabled `torch` wheel when installing helper packages.

---

## Quick Start Commands

```powershell
# 1. One-command quick demonstration (recommended for live evaluation)
.\.venv\Scripts\python.exe run_demo.py --quick

# 2. Full extended demo (5-trial MLP + multi-model GPU benchmark + all 12 graphs)
.\.venv\Scripts\python.exe run_demo.py --full

# 3. Simulation-only demo (no GPU required)
.\.venv\Scripts\python.exe run_demo.py --simulation-only

# 4. GPU-only benchmark and CUDA memory profiling
.\.venv\Scripts\python.exe run_demo.py --gpu-only

# 5. Automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# 6. Interactive offline Streamlit dashboard
.\.venv\Scripts\streamlit.exe run app.py

# 7. Real 2-GPU distributed pipeline (requires Linux host with >= 2 CUDA GPUs)
python -m src.distributed.pipeline_executor --mode distributed --backend nccl --microbatches 4
```

---

## Key Verified Results

- **Scheduling (`P=4, M=8, comm=0.0`, Simulated):** GPipe & 1F1B share makespan `22.00` (util `72.73%`, idle `24.00`); Interleaved 1F1B (`v=2`) achieves makespan **`19.00`** (util **`84.21%`**, idle **`12.00`**, half the bubble), and `v=4` achieves **`17.50`** (util **`91.43%`**, idle **`6.00`**).
- **Stage Balancing (`P=4, M=8`, Simulated equal compute):** Unbalanced `[1, 1.5, 2, 1]` makespan `37.00` (59.5% util) → Balanced `[1.375 × 4]` makespan **`30.25`** (72.7% util, **`1.22x`** speedup).
- **RTX 3050 MLP Benchmark (Measured, 5 trials, 3 epochs, 8,192 samples):** MB=16 `20,545.81 samples/s` → MB=128 **`98,604.76 samples/s`** (`4.80x` faster, alloc `49.20 MB`, reserved `64.00 MB`, `nvidia-smi` `97%` GPU util).
- **Memory Profiling (Measured vs Modeled, MLP MB=128):** Modeled `27.52 MB`, Peak Allocated `30.49 MB` (`-9.74%` error), Peak Reserved `44.00 MB`.
- **2-Stage Split Validation (single GPU, NOT multi-GPU):** Exact gradient equivalence (`max_diff = 1.58e-08`).

---

## Documentation Index

- `SYSTEM_ARCHITECTURE.md` — Architecture diagram, modules, and evidence separation
- `ALGORITHMS.md` — Scheduling, memory, communication, optimization, and DP formulas
- `EXPERIMENTAL_RESULTS.md` — Full quantitative tables from executed runs
- `LIMITATIONS.md` — Honest technical and hardware limitations
- `FUTURE_SCOPE.md` — Research roadmap
- `REPRODUCIBILITY.md` — Seeds, commands, and environment reproduction
- `CHANGELOG.md` — Summary of upgrades since checkpoint `511305e`
- `reports/TEST_REPORT.md` — Complete `pytest` execution report
- `reports/memory_analysis.md` — Detailed modeled vs CUDA memory comparison
- `reports/DEMO_GUIDE.md` — Step-by-step live evaluation guide
- `reports/RESEARCH_CONTRIBUTION.md` — Research positioning and publication paths
- `reports/FINAL_VALIDATION_REPORT.md` — Final checklist verification
- `screenshots/README.md` — Evidence & screenshot index
