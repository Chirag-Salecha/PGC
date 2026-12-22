# Experiments

Simulated, modeled and measured numbers are kept apart. GPU numbers below are **historical results from the committed CSVs**; they were not reproduced during repository preparation.

## A. Simulated (P=4, M=8, unit stage times, zero communication delay)

| Schedule | Makespan | Utilisation | Idle | Comm hops | Modeled max stage memory |
|---|---|---|---|---|---|
| GPipe | 22 | 72.73% | 24 | 48 | 128 MB |
| 1F1B | 22 | 72.73% | 24 | 48 | 64 MB |
| Interleaved (v=2) | 19 | 84.21% | 12 | 112 | 88 MB |

Optimizer (1F1B, 96 MB) selects M=32. Modeled throughput gain over M=1:
- **2.77x** with stage times [1, 1.5, 2, 1] and communication 0.1
- **3.66x** with unit stage times and zero communication

Stage balancing (same total work): makespan 37 to 30.25.

## B. Measured: MLP on one RTX 3050 6GB Laptop GPU

8,192 samples, batch 128, 3 epochs, 5 trials. Source: `results/experiments/demo_full/gpu_microbatch_repeated_summary.csv`.

| Microbatch | Mean samples/s | Median | Std dev | Mean time (s) | Allocated MB | Reserved MB |
|---|---|---|---|---|---|---|
| 16 | 8,339.24 | 8,265.90 | 1,767.48 | 3.052 | 52.88 | 64 |
| 32 | 15,923.00 | 14,556.61 | 1,995.62 | 1.562 | 53.07 | 64 |
| 64 | 19,946.85 | 20,947.50 | 3,578.87 | 1.272 | 53.45 | 64 |
| 128 | 33,347.82 | 28,693.17 | 10,625.58 | 0.781 | 49.20 | 64 |

Variance is high: one trial at 128 reached 52,345 samples/s.

### Other recorded runs (mean samples/s, not to be pooled)

| Source | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| `results/experiments/` | 9,009 | 15,310 | 18,903 | 26,645 |
| `results/` | 10,035 | 17,877 | 24,283 | 33,365 |
| `results/rtx3050/` | 7,763 | 13,000 | 23,122 | 34,167 |
| `results/rtx5060ti/` (different GPU) | 17,340 | 31,002 | 56,268 | 99,740 |

### Multi-model (1,024 samples, batch 64, microbatch 32, 2 epochs, 2 trials)

| Model | Samples/s | Std dev |
|---|---|---|
| MLP | 7,436.12 | 4.69 |
| CNN | 6,285.49 | 539.64 |
| SmallResNet | 842.13 | 259.12 |
| SmallTransformer | 1,657.01 | 622.48 |

All data is synthetic. Older notes and logs are in `docs/` and `reports/`.
