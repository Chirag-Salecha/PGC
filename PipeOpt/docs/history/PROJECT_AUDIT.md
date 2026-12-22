# PipeOpt — Project Audit Report

**Audit Date:** 2026-12-21  
**Repository:** `C:\Users\dell\PipeOpt`  
**Git Checkpoint:** `511305e` (`chore: initial PipeOpt repository checkpoint before upgrades`)  
**Institution:** KLE Technological University — Parallel and GPU Computing (Project No. 20, Team 8)

---

## 1. Executive Summary

The existing PipeOpt repository provides a clean, working discrete-event pipeline scheduling simulator for GPipe and simplified non-interleaved 1F1B, basic activation counting, an exhaustive modeled-budget microbatch optimizer, single-GPU MLP microbatch benchmarking scripts, visualization scripts, and historical results from both an RTX 3050 Laptop GPU and an RTX 5060 Ti.

However, the audit identified several functional gaps, reproducibility issues, broken entry points, missing Python packages in the Windows `.venv`, and repository hygiene issues that must be resolved before live evaluation and technical defense.

---

## 2. Active Hardware & Environment Findings

| Property | Detected Value |
|---|---|
| Physical GPU Count | `1` |
| GPU 0 | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` |
| Compute Capability | `(8, 6)` (Ampere) |
| Total GPU Memory | `6,144 MiB` (`6.0 GB`) |
| NVIDIA Driver | `596.08` |
| CUDA (nvidia-smi) | `13.2` |
| PyTorch (`.venv`) | `2.15.0+cu132` (`torch.cuda.is_available() == True`) |
| Python (`.venv`) | `3.14.7` (Windows AMD64) |
| Missing `.venv` packages | `numpy`, `pandas`, `matplotlib`, `pytest`, `plotly`, `streamlit`, `pillow` (being installed without modifying `torch`) |

> **Hardware Constraint:** Only **1 physical NVIDIA GPU** is present on this machine. Real multi-GPU pipeline execution cannot be executed locally; distributed components will be implemented cleanly, verified in single-device/simulation mode, and multi-GPU integration tests will be honestly marked as `skipped`.

---

## 3. Component Audit Matrix

| Component | Existing Status | Action | Validation |
|---|---|---|---|
| GPipe | Working in `src/schedulers/pipeline_simulator.py` | Preserve & integrate with extended metrics/validation | `pytest` across 1/2/3/4/8 stages, equal/unequal times |
| 1F1B (non-interleaved) | Working in `src/schedulers/pipeline_simulator.py` | Preserve & integrate with extended metrics/validation | `pytest` across 1/2/3/4/8 stages, equal/unequal times |
| Interleaved 1F1B | **Not implemented** | Implement Megatron-LM virtual-stage Interleaved 1F1B | `pytest` (dependency, non-overlap, bubble reduction, comm trade-off) |
| Schedule validation | Basic bool check only (`validate_schedule()`) | Preserve bool API + add `validate_schedule_detailed()` diagnostics | `pytest` (missing, duplicate, overlap, invalid deps, deadlock, bad config) |
| Memory estimation | Basic `peak_acts * activation_mb` in `memory_estimator.py` (executes on import!) | Separate activations, params, grads, optimizer states, temp tensors; add `__main__` guard | `pytest` + comparison vs GPU measurements |
| GPU memory profiling | Partial (`max_memory_allocated()` only) | Implement `src/schedulers/memory_profiler.py` with allocated + reserved + breakdown + error % | Real RTX 3050 profiling + `results/memory_comparison.csv` |
| Microbatch optimizer | Basic 1F1B-only loop; duplicates peak activation logic | Reuse `analyze_activation_memory`, support all 3 schedules, rank, explain, boundary tests | `pytest` (all/single/none feasible, invalid budget/candidates) |
| Stage balancing | Script only (`stage_imbalance.py`) comparing unequal total workloads | Implement `src/schedulers/stage_balancer.py` with true same-workload redistribution | `pytest` + unbalanced vs balanced comparison |
| Communication modelling | Fixed scalar `communication_time` added per hop | Preserve scalar model + add intra- vs inter-device distinction for Interleaved 1F1B & tensor-size bandwidth/latency estimator | Experiment comparing comm=0.0..0.5 across all 3 schedules |
| Distributed pipeline | **Not implemented** | Implement `src/distributed/pipeline_executor.py` (`torch.distributed`, NCCL/Gloo, 2-stage) | Single-host validation; multi-GPU tests skipped (1 GPU available) |
| GPU benchmarking | Works on RTX 3050 (`gpu_microbatch_benchmark.py`, `gpu_microbatch_repeated.py`) but lacks CLI args & reserved memory | Preserve baseline (`MLP 512->1024->1024->10`), add CLI flags, reserved memory, mean/median/std, additional models (CNN, SmallResNet, SmallTransformer) | Real RTX 3050 execution + new CSVs in `results/experiments/` |
| Visualization | `timeline.py` hardcodes 4 stages & calls `plt.show()` on import; plots cover only 2 schedules | Fix existing scripts + create `src/visualization/plots.py` for all 8+ publication plots | Generate PNGs in `graphs/` and verify existence |
| Testing | Only 2 `unittest` tests in `tests/test_pipeline_simulator.py` | Expand to comprehensive `pytest` suite covering all modules | Run `pytest` and write `reports/TEST_REPORT.md` |
| Dashboard | Not in repository root (separate webapp draft) | Integrate offline Streamlit `app.py` with all 6 sections & Interleaved 1F1B | Smoke test + import check |
| One-command demo | `demo.py` has broken CLI flags passed to `gpu_microbatch_repeated` & `gpu_microbatch_plots` | Create `run_demo.py` (`--quick`, `--full`, `--simulation-only`, `--gpu-only`) with logs and exit codes | Execute `python run_demo.py --quick` end-to-end |

---

## 4. Existing Repository Inventory & Hygiene Findings

- **Preserved source files:** `src/schedulers/*`, `src/models/sequential.py`, `src/benchmarks/*`, `src/visualization/*`, `tests/test_pipeline_simulator.py`, `check_gpu.py`, `inspect_schedule.py`, `demo.py`.
- **Preserved historical results:** `results/rtx3050/*`, `results/rtx5060ti/*`, `results/simulation/*`, `results/*.csv`, `results/*.txt`, `results/*.png`. **None of these will be overwritten or deleted.**
- **Broken files detected:** `test_1f1b.py` (`ImportError: cannot import name 'print_results'`), `demo.py` (passes unsupported CLI args `--output-dir` and `--results-dir`), import-time execution in `memory_estimator.py`, `memory_budget_sweep.py`, and `timeline.py`.
- **Stray/duplicate files detected:** `cd` (0 B), `nvidia-smi` (0 B), `source` (0 B), `py_compile` (1 B), `src/benchmarks/.hardware_microbatch_optimizer.py.swp`. These will be cleaned safely after verifying they carry no data.
- **No `.git` initially:** Initialized Git and created baseline checkpoint `511305e` prior to any modification.
