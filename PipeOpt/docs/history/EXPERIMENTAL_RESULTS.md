# PipeOpt — Experimental Results

All tables below contain **genuine outputs** executed on `2026-12-21` (native Windows, `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, Driver `596.08`, CUDA `13.2`, PyTorch `2.15.0+cu132`). Original historical result files in `results/rtx3050/` and `results/rtx5060ti/` are preserved unmodified.

---

## 1. Pipeline Scheduling Comparison (Simulated)

Configuration: `P = 4` stages, `M = 8` microbatches, unit stage times, `comm = 0.0` (total compute `64.00` for all schedules).

| Schedule | Makespan | Utilization (%) | Idle Time | Comm Hops | Normalized Peak Act. Sum | Validation |
|---|---:|---:|---:|---:|---:|---|
| GPipe | 22.00 | 72.73% | 24.00 | 48 | 32.00 | PASSED (64/64) |
| Non-Interleaved 1F1B | 22.00 | 72.73% | 24.00 | 48 | **10.00** | PASSED (64/64) |
| Interleaved 1F1B (`v=2`) | **19.00** | **84.21%** | **12.00** | 112 | 16.00 | PASSED (128/128) |
| Interleaved 1F1B (`v=4`) | **17.50** | **91.43%** | **6.00** | 240 | 16.00 | PASSED (256/256) |

### Communication Overhead Trade-Off (`P=4, M=8`, Simulated)

| Per-Hop Delay | GPipe | 1F1B | Interleaved (`v=2`) | Interleaved (`v=4`) |
|---:|---:|---:|---:|---:|
| 0.0 | 22.00 | 22.00 | 19.00 | **17.50** |
| 0.1 | 22.60 | 23.60 | 20.40 | **19.95** |
| 0.5 | **25.00** | 30.00 | 26.00 | 34.50 |

> **Key finding:** Interleaved 1F1B cuts idle time by `1/v` at zero communication cost, but increases cross-device hops by roughly `v×`. At high communication delay (`0.5`), GPipe outperforms Interleaved (`v=4`) by `9.50` time units.

---

## 2. Stage Balancing Comparison (Simulated, Equal Total Compute)

Unbalanced `[1.0, 1.5, 2.0, 1.0]` vs Balanced `[1.375, 1.375, 1.375, 1.375]`, `M=8`, `1F1B`, `comm=0.0`.

| Configuration | Bottleneck Ratio | Compute Time | Makespan | Utilization (%) | Idle Time |
|---|---:|---:|---:|---:|---:|
| Unbalanced `[1, 1.5, 2, 1]` | 1.45× (Stage 2) | 88.00 | 37.00 | 59.46% | 60.00 |
| Balanced `[1.375 × 4]` | 1.00× | 88.00 | **30.25** | **72.73%** | **44.00** |

**Measured simulated improvement:** `1.22×` speedup (`18.2%` makespan reduction, `+13.27` pp utilization).

---

## 3. Modeled vs Measured GPU Memory (`results/memory_comparison.csv`)

Model: `MLP (512→1024→1024→10)`, `1,585,162` parameters, Adam optimizer, effective batch `128`, RTX 3050.

| Microbatch | Modeled Total (MB) | Measured Allocated (MB) | Measured Reserved (MB) | Error (MB) | Error (%) |
|---:|---:|---:|---:|---:|---:|
| 16 | 25.35 | 30.49 | 42.00 | −5.14 | −16.84% |
| 32 | 25.66 | 30.49 | 42.00 | −4.83 | −15.83% |
| 64 | 26.28 | 30.49 | 44.00 | −4.21 | −13.80% |
| 128 | 27.52 | 30.49 | 44.00 | −2.97 | −9.74% |

Exact measured persistent state: Parameters = `6.0469 MB`, Gradients = `6.0469 MB`, Adam States = `12.0938 MB` (matches analytical formula to 4 decimal places).

---

## 4. Adaptive Microbatch Optimizer (Modeled, `P=4`, times `[1,1.5,2,1]`, `comm=0.1`)

| Schedule | Budget (MB) | Selected M | Peak Stage Mem (MB) | Throughput (mb/unit) | Accepted / Rejected |
|---|---:|---:|---:|---:|---|
| GPipe | 96.0 | 4 | 64.00 | 0.1695 | 3 / 3 |
| 1F1B | 96.0 | 32 | 64.00 | 0.2392 | 6 / 0 |
| GPipe | 48.0 | 2 | 32.00 | 0.1282 | 2 / 4 |

---

## 5. Single-GPU MLP Benchmark (Measured, RTX 3050, 5 trials)

Saved in `results/experiments/demo_full/gpu_microbatch_repeated_summary.csv` (samples=`8,192`, effective batch=`128`, epochs=`3`, randomized trial order, warm-up excluded, `nvidia-smi` peak snapshot: `97%` GPU utilization, `145 MiB / 6144 MiB`).

| Microbatch | Mean TP (samples/s) | Median TP | Std Dev | Mean Time (s) | Peak Alloc (MB) | Peak Reserved (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 20,545.81 | 20,523.85 | 1,164.48 | 1.199 | 52.88 | 64.00 |
| 32 | 37,507.51 | 36,263.98 | 3,565.83 | 0.660 | 53.07 | 64.00 |
| 64 | 67,655.90 | 68,163.64 | 2,146.11 | 0.364 | 53.45 | 64.00 |
| 128 | **98,604.76** | **99,931.77** | 3,923.55 | **0.250** | **49.20** | 64.00 |

Note: Native Windows CUDA runs reached `98.6k samples/s` at MB=128 vs `34.2k samples/s` in the earlier WSL/35W historical run, while **peak allocated memory (`52.88, 53.07, 53.45, 49.20 MB`) matched identically**.

---

## 6. Multi-Model GPU Benchmark (Measured, RTX 3050)

Saved in `results/experiments/model_comparison.csv` (samples=`1,024`, effective batch=`64`, microbatch=`32`, epochs=`2`, trials=`2`).

| Model | Params | Dataset Source | Mean TP (samples/s) | Mean Time (s) | Peak Alloc (MB) | Peak Reserved (MB) |
|---|---:|---|---:|---:|---:|---:|
| MLP | 1,585,162 | `synthetic_mlp_512` | 35,657.52 | 0.058 | 38.83 | 62.00 |
| CNN | 620,810 | `cifar10_shaped_synthetic_3x32x32` | 13,509.23 | 0.152 | 51.41 | 70.00 |
| SmallResNet | 696,618 | `cifar10_shaped_synthetic_3x32x32` | 3,296.57 | 0.621 | 98.62 | 105.00 |
| SmallTransformer | 623,114 | `cifar10_shaped_synthetic_3x32x32` | 4,620.35 | 0.443 | 44.47 | 58.00 |

---

## 7. Distributed 2-Stage Pipeline Status

- **Hardware detected:** `1` physical GPU (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`).
- **Real multi-GPU NCCL execution:** **SKIPPED** (requires ≥ 2 physical CUDA GPUs).
- **Single-device 2-stage split validation (NOT multi-GPU):** `gradients_match = True`, `max_grad_diff = 1.58e-08`.
