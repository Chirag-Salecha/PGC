# RTX 5060 Ti Hardware-Aware Microbatch Optimizer Experiment

## 1. Objective

Evaluate the PipeOpt hardware-aware microbatch optimizer using benchmark measurements collected on an NVIDIA GeForce RTX 5060 Ti.

The optimizer selects the tested microbatch configuration with the highest mean throughput while satisfying a user-defined GPU memory budget.

Unlike an average-memory constraint, this implementation uses the maximum observed peak allocated memory across repeated trials for each configuration.

## 2. Experimental Setup

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti (16 GB) |
| Framework | PyTorch 2.15.0+cu132 |
| Benchmark repetitions | 5 trials per configuration |
| Microbatch candidates | 16, 32, 64, 128 |
| Selection metric | Mean measured throughput |
| Memory constraint | Maximum observed peak allocated memory |
| Input data | RTX 5060 Ti repeated benchmark results |

The optimizer reads the raw benchmark CSV and groups measurements by microbatch size.

For each configuration, it calculates:

- Mean throughput across trials.

- Throughput standard deviation.

- Mean execution time.

- Maximum observed peak allocated memory.

- Number of benchmark trials.

## 3. Measured Benchmark Data

| Microbatch size | Mean throughput (samples/s) | Maximum observed memory (MB) |
|---:|---:|---:|
| 16 | 17,339.79 | 76.76 |
| 32 | 31,002.09 | 76.95 |
| 64 | 56,268.36 | 77.32 |
| 128 | 99,740.36 | 73.07 |

Each configuration contains five benchmark trials.

## 4. Memory-Budget Experiments

Three memory-budget scenarios were tested.

### Experiment A: 80 MB budget

All four configurations satisfied the memory constraint.

The optimizer selected microbatch size 128 because it achieved the highest mean throughput.

Selected configuration:

- Microbatch size: 128

- Mean throughput: 99,740.36 samples/second

- Maximum observed memory: 73.07 MB

### Experiment B: 73.1 MB budget

Only microbatch size 128 satisfied the memory constraint.

The optimizer rejected microbatch sizes 16, 32, and 64 and selected microbatch size 128.

### Experiment C: 73 MB budget

All configurations exceeded the memory budget.

The optimizer correctly reported:

"No configuration fits the specified memory budget."

### Summary

| Memory budget | Feasible configurations | Selected microbatch |
|---:|---|---:|
| 80 MB | 16, 32, 64, 128 | 128 |
| 73.1 MB | 128 | 128 |
| 73 MB | None | None |

## 5. Observations

1. The optimizer selected the highest-throughput feasible configuration.

2. Maximum observed memory was used instead of average memory for feasibility checks.

3. The optimizer correctly rejected configurations that exceeded the specified budget.

4. When no configuration satisfied the memory constraint, the optimizer returned no selection.

5. Microbatch size 128 was the fastest tested configuration in all scenarios where it was feasible.

## 6. Implementation Details

The optimizer is implemented in:

`src/benchmarks/hardware_microbatch_optimizer_rtx5060ti.py`

Input benchmark data:

`results/rtx5060ti/gpu_microbatch_repeated_raw.csv`

The implementation uses Python's CSV reader to load benchmark measurements, groups trials by microbatch size, and calculates the required statistics.

Feasibility is determined by:

Maximum observed memory <= User-defined memory budget

Among feasible configurations, the optimizer selects the one with the highest mean measured throughput.

## 7. Reproducibility

Run the optimizer with an 80 MB memory budget:

```bash

python -m src.benchmarks.hardware_microbatch_optimizer_rtx5060ti --memory-budget-mb 80

```

Test a tighter budget:

```bash

python -m src.benchmarks.hardware_microbatch_optimizer_rtx5060ti --memory-budget-mb 73.1

```

Test a budget with no feasible configuration:

```bash

python -m src.benchmarks.hardware_microbatch_optimizer_rtx5060ti --memory-budget-mb 73

```

## 8. Limitations

- The optimizer selects from previously measured configurations; it does not predict untested microbatch performance.

- The memory constraint uses PyTorch peak allocated memory, not total GPU memory usage.

- The benchmark uses a single-GPU synthetic MLP workload.

- The results are specific to the tested GPU, model, batch size, and software environment.

- The optimizer has not yet been validated with actual distributed multi-GPU pipeline execution.

- A measured memory budget is an experimental constraint and does not represent the complete physical GPU memory capacity.

## 9. Conclusion

The RTX 5060 Ti hardware-aware microbatch optimizer successfully selected the highest-throughput measured configuration while respecting user-defined memory constraints.

It correctly handled three scenarios: all configurations feasible, only one configuration feasible, and no feasible configuration.

The experiment demonstrates an empirical optimization component of PipeOpt that combines measured throughput with a conservative memory-feasibility check.

Further evaluation with larger models, different workloads, and actual multi-GPU pipeline execution is needed to establish its broader effectiveness.
