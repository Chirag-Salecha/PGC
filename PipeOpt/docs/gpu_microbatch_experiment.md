# RTX 3050 Microbatch Size Experiment

## 1. Objective

Measure how microbatch size affects training throughput and peak allocated GPU memory on a single GPU.

## 2. Experimental Setup

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (6 GB) |
| Framework | PyTorch 2.15.0+cu132 |
| Model | MLP: 512 → 1024 → 1024 → 10 |
| Dataset | Synthetic, 8,192 samples |
| Effective batch size | 128 |
| Epochs | 3 |
| Optimizer | Adam |
| Loss | Cross Entropy |
| Microbatch sizes | 16, 32, 64, 128 |
| Repeated trials | 5 per configuration |

Gradient accumulation was used to maintain an effective batch size of 128 across configurations.

## 3. Results

| Microbatch Size | Mean Throughput (samples/s) | Std. Dev. | Mean Time (s) | Peak Allocated Memory (MB) |
|---:|---:|---:|---:|---:|
| 16 | 7,762.59 | 414.43 | 3.173 | 52.88 |
| 32 | 12,999.73 | 1,100.70 | 1.901 | 53.07 |
| 64 | 23,122.13 | 2,258.64 | 1.070 | 53.45 |
| 128 | 34,166.69 | 3,086.32 | 0.724 | 49.20 |

## 4. Observations

- Throughput increased as microbatch size increased in this experiment.
- Microbatch size 128 achieved the highest mean throughput.
- The 128-sample configuration achieved approximately 4.40 times the throughput of the 16-sample configuration.
- Peak allocated GPU memory remained relatively stable across the tested configurations.
- Smaller microbatches introduced additional gradient-accumulation overhead for this workload.

## 5. Conclusion

For the tested MLP, synthetic dataset, and effective batch size of 128, a microbatch size of 128 provided the highest measured throughput.

The result is workload-specific. Larger models, different architectures, and memory-constrained workloads may produce different optimal microbatch sizes.

## 6. Limitations

- This experiment ran on one RTX 3050 GPU; it is not a multi-GPU pipeline-parallel benchmark.
- The dataset was synthetic.
- Peak memory refers to PyTorch's peak allocated tensor memory, not total GPU memory usage.
- Results are based on five trials per configuration and may vary with GPU temperature, clock behavior, and background activity.
- These measurements should not be generalized to all neural networks.

## 7. Reproducibility Artifacts

- `results/rtx3050/gpu_microbatch_repeated_raw.csv`
- `results/rtx3050/gpu_microbatch_repeated_summary.csv`
- `results/rtx3050/gpu_microbatch_repeated.txt`
- `results/rtx3050/gpu_microbatch_throughput.png`
- `results/rtx3050/gpu_microbatch_memory.png`
- `src/benchmarks/gpu_microbatch_benchmark.py`
- `src/benchmarks/gpu_microbatch_repeated.py`
- `src/visualization/gpu_microbatch_plots.py`

To rerun on your own GPU (writes to `results/local/`, leaving the recorded data unchanged):

```bash
python -m src.benchmarks.gpu_microbatch_repeated
python -m src.visualization.gpu_microbatch_plots
```

## 8. Visual Results

### Throughput vs Microbatch Size

![GPU Throughput vs Microbatch Size](../results/rtx3050/gpu_microbatch_throughput.png)

### Peak Allocated GPU Memory vs Microbatch Size

![GPU Peak Memory vs Microbatch Size](../results/rtx3050/gpu_microbatch_memory.png)
