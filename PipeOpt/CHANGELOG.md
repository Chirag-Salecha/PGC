# PipeOpt — Changelog

## [2.0.0] — 2026-12-21 (Complete Upgrade & Final Delivery)

Baseline checkpoint: Git commit `511305e`.

### Added
- **Interleaved 1F1B scheduler** (`src/schedulers/pipeline_simulator.py`) with Megatron-LM virtual stages, intra- vs inter-device communication modeling, and verified bubble reduction (`1/v` at zero comm delay).
- **Detailed schedule validator** (`ValidationResult`) detecting missing, duplicate, overlapping, invalid-timing, invalid-config, and dependency-violating tasks.
- **Alpha-beta communication latency model** (`estimate_communication_time_ms`).
- **Component-separated memory estimator** (`src/schedulers/memory_estimator.py`) covering parameters, gradients, optimizer states, activations, and temporary buffers.
- **Real CUDA memory profiler** (`src/schedulers/memory_profiler.py`) comparing modeled memory vs `max_memory_allocated` and `max_memory_reserved`.
- **Stage balancer** (`src/schedulers/stage_balancer.py`) with bottleneck detection, equal-compute redistribution, and exact DP contiguous layer-cost partitioning.
- **Additional model architectures** (`src/models/architectures.py`): `SimpleCNN`, `SmallResNet`, `SmallTransformer`, plus 2-stage MLP split.
- **Multi-model GPU benchmark** (`src/benchmarks/model_comparison.py`) with OOM guard and honest dataset labeling.
- **Distributed 2-stage pipeline module** (`src/distributed/pipeline_executor.py`) supporting real NCCL/Gloo execution on 2+ GPU hosts and gradient-equivalence validation on single-GPU hardware.
- **Publication-quality plot suite** (`src/visualization/plots.py`) generating 12 graphs in `graphs/`.
- **Comprehensive `pytest` suite** (119 passed, 1 skipped on 1-GPU hardware).
- **One-command demo** (`run_demo.py`) supporting `--quick`, `--full`, `--simulation-only`, `--gpu-only` with automatic logging and exit-code enforcement.
- **Offline Streamlit dashboard** (`app.py`) covering Sections A–F.
- Complete project documentation and reports (`reports/`).

### Fixed
- `BUG-001`: Fixed `ImportError` in `test_1f1b.py` (`simulator.print_results(results)`).
- `BUG-002`: Added `argparse` CLI flags (`--output-dir`, `--results-dir`, `--trials`, `--epochs`) to `gpu_microbatch_repeated.py` and `gpu_microbatch_plots.py`.
- `BUG-003`: Added `if __name__ == "__main__":` guard to `memory_estimator.py`.
- `BUG-004`: Added `if __name__ == "__main__":` guard to `memory_budget_sweep.py`.
- `BUG-005`: Fixed `timeline.py` (non-blocking `Agg` backend, arbitrary stage counts, Interleaved 1F1B support, `__main__` guard, non-overlapping legends).
- `BUG-006`: Resolved unequal-workload comparison via `stage_balancer.py`.
- `BUG-007`: Eliminated duplicate peak activation logic in `microbatch_optimizer.py`.
- `BUG-008`: Added safe device handling and `max_memory_reserved()` tracking to `gpu_microbatch_benchmark.py`.
- `BUG-009`: Installed `numpy`, `pandas`, `matplotlib`, `pytest`, `plotly`, `streamlit`, `pillow` in `.venv` without altering `torch 2.15.0+cu132`.
- `BUG-010`: Removed empty stray files (`cd`, `nvidia-smi`, `source`, `py_compile`) and Vim swap file.
