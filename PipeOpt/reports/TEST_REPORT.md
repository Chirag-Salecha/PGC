# PipeOpt — Automated Test Report

**Test Runner:** `pytest 9.2.0` (`Python 3.14.7`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`)  
**Date:** 2026-12-21  
**Command:** `.\.venv\Scripts\python.exe -m pytest -v`

## Summary

| Metric | Count |
|---|---:|
| Total tests collected | **120** |
| Passed | **119** |
| Failed | **0** |
| Skipped | **1** |
| Runtime | **~2.80 s** (warm) / **13.71 s** (cold CUDA) |

## Skipped Test & Exact Reason

| Test | Reason |
|---|---|
| `tests/test_hardware_and_distributed.py::test_real_multi_gpu_two_stage_pipeline` | `Real multi-GPU NCCL pipeline requires at least 2 physical CUDA GPUs (1 detected).` |

## Coverage by Module

| Test File | Tests | Scope |
|---|---:|---|
| `tests/test_pipeline_simulator.py` | 101 | GPipe, 1F1B, Interleaved 1F1B (`v=1,2,4`) across 1/2/3/4/8 stages & 1/2/3/4/8/16 microbatches, bubble reduction, comm trade-off, missing/duplicate/overlap/dependency/deadlock detection, invalid configs, alpha-beta comm model |
| `tests/test_memory_and_profiler.py` | 7 | Activation counts, normalized interleaved units, lifetime timelines, Adam vs SGD static breakdown, component sums, MLP linear scaling, real CUDA `max_memory_allocated` & `max_memory_reserved` profiling |
| `tests/test_microbatch_optimizer.py` | 5 | All feasible, single feasible, none feasible (`None`), budget enforcement invariant across all 3 schedules, invalid input errors |
| `tests/test_stage_balancer.py` | 4 | Bottleneck detection, equal-work redistribution, same-compute speedup verification, exact DP contiguous layer-cost partitioning |
| `tests/test_hardware_and_distributed.py` | 4 (3 passed, 1 skipped) | Hardware capability detection, forward pass across MLP/CNN/SmallResNet/SmallTransformer, single-device 2-stage gradient equivalence, multi-GPU NCCL test (skipped on 1-GPU machine) |
