# RTX 3050 Hardware-Aware Microbatch Optimization

## 1. Objective

Evaluate a hardware-aware microbatch optimizer that selects the highest-throughput tested microbatch configuration while respecting a specified GPU memory budget.

## 2. Experimental Setup

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB)
- Framework: PyTorch 2.15.0+cu132
- Model: MLP (512 → 1024 → 1024 → 10)
- Effective batch size: 128
- Training epochs: 3
- Microbatch candidates: 16, 32, 64, 128
- Benchmark repetitions: 5 trials per configuration
- Selection metric: Mean measured throughput
- Memory constraint: Mean measured peak PyTorch allocated GPU memory

## 3. Measured Benchmark Results

| Microbatch size | Mean throughput (samples/s) | Mean peak allocated memory (MB) |
|---:|---:|---:|
| 16 | 7,762.59 | 52.88 |
| 32 | 12,999.73 | 53.07 |
| 64 | 23,122.13 | 53.45 |
| 128 | 34,166.69 | 49.20 |

## 4. Memory-Budget Experiments

| Memory budget | Selected microbatch | Outcome |
|---:|---:|---|
| 48 MB | None | No feasible configuration |
| 50 MB | 128 | Feasible |
| 52 MB | 128 | Feasible |

At a 48 MB budget, all measured configurations were rejected. At 50 MB and 52 MB, microbatch size 128 was selected because it satisfied the memory constraint and had the highest measured throughput.

## 5. Observations

- Microbatch size 128 achieved the highest mean throughput in this experiment.
- Smaller microbatches did not provide a memory advantage for this particular workload.
- The optimizer correctly rejected configurations that exceeded the specified memory budget.
- The selected configuration achieved 34,166.69 samples per second with 49.20 MB mean peak allocated memory.

## 6. Limitations

- Results are from a single-GPU MLP workload, not a distributed multi-GPU pipeline execution.
- Peak memory refers to PyTorch allocated memory, not total GPU memory usage.
- The optimizer selects from measured configurations; it does not predict the performance of untested configurations.
- Results may vary with model architecture, input dimensions, batch size, GPU load, and software environment.
- The memory budgets in this experiment are imposed experimental constraints, not the physical capacity of the GPU.

## 7. Reproducibility

Run the optimizer with:

```bash
python -m src.benchmarks.hardware_microbatch_optimizer --memory-budget-mb 48
python -m src.benchmarks.hardware_microbatch_optimizer --memory-budget-mb 50
python -m src.benchmarks.hardware_microbatch_optimizer --memory-budget-mb 52
```

Saved results:

- `results/rtx3050/gpu_microbatch_repeated_raw.csv`
- `results/rtx3050/gpu_microbatch_repeated_summary.csv`
- `results/rtx3050/hardware_optimizer_budget_tests.txt`
- `results/rtx3050/gpu_microbatch_throughput.png`
- `results/rtx3050/gpu_microbatch_memory.png`

## 8. Conclusion

The hardware-aware optimizer successfully selects the highest-throughput measured microbatch configuration that satisfies a user-defined memory budget. This provides an empirical optimization component for PipeOpt. Further evaluation with larger models and more diverse workloads is needed to establish how well the approach generalizes.
