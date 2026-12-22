# PipeOpt — Bug Report (All Resolutions Verified)

| ID | Severity | Location | Description | Resolution | Status |
|---|---|---|---|---|---|
| BUG-001 | High | `test_1f1b.py` | `ImportError: cannot import name 'print_results'` | Updated to call `simulator.print_results(results)`; verified exit code 0 | **Fixed** |
| BUG-002 | High | `demo.py` / `gpu_microbatch_repeated.py` / `gpu_microbatch_plots.py` | Unsupported `--output-dir` / `--results-dir` CLI arguments | Added `argparse` CLI flags to both modules | **Fixed** |
| BUG-003 | Medium | `src/schedulers/memory_estimator.py` | Executed simulation on module import | Added `if __name__ == "__main__":` guard and reusable breakdown functions | **Fixed** |
| BUG-004 | Medium | `src/benchmarks/memory_budget_sweep.py` | Executed experiment on module import | Wrapped in `main()` with `__main__` guard | **Fixed** |
| BUG-005 | Medium | `src/visualization/timeline.py` | Blocked on `plt.show()`, ran on import, hardcoded 4 stages | Added `Agg` backend, arbitrary stage support, Interleaved 1F1B support, non-overlapping legends, `__main__` guard | **Fixed** |
| BUG-006 | Medium | `src/benchmarks/stage_imbalance.py` | Compared unequal total workloads (64 vs 88 compute) | Added `src/schedulers/stage_balancer.py` with equal-compute redistribution & DP partitioning | **Fixed** |
| BUG-007 | Low | `src/schedulers/microbatch_optimizer.py` | Duplicated `estimate_peak_activations` logic | Reuses `analyze_activation_memory` / `analyze_activation_memory_units` | **Fixed** |
| BUG-008 | Medium | `src/benchmarks/gpu_microbatch_benchmark.py` | Hardcoded `.cuda()` and omitted `max_memory_reserved()` | Added safe device handling and `peak_reserved_memory_mb` tracking | **Fixed** |
| BUG-009 | Medium | Windows `.venv` | Missing `numpy`, `pandas`, `matplotlib`, `pytest`, `plotly`, `streamlit`, `pillow` | Installed cleanly without altering `torch 2.15.0+cu132` | **Fixed** |
| BUG-010 | Low | Repo root & `src/benchmarks/` | Stray empty files (`cd`, `nvidia-smi`, `source`, `py_compile`) & `.swp` | Removed all 5 stray/swap files cleanly | **Fixed** |
