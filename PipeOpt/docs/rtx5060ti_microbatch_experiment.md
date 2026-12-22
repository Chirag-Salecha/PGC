# RTX 5060 Ti Microbatch Optimization Experiment

## 1. Objective

Evaluate the effect of microbatch size on training throughput and GPU memory usage using an NVIDIA GeForce RTX 5060 Ti. The experiment compares multiple microbatch configurations while keeping the effective batch size constant.

The objective is to identify which tested microbatch configuration provides the highest throughput for this workload and examine its measured memory usage.

## 2. Experimental Setup

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti (16 GB) |
| Framework | PyTorch 2.15.0+cu132 |
| CUDA build | 13.2 |
| Model | Multi-Layer Perceptron (MLP) |
| Architecture | 512 → 1024 → 1024 → 10 |
| Activation | ReLU |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Dataset | 8,192 synthetic samples |
| Input features | 512 |
| Number of classes | 10 |
| Effective batch size | 128 |
| Training epochs | 3 |
| Microbatch candidates | 16, 32, 64, 128 |
| Benchmark repetitions | 5 trials per configuration |
| Warm-up | One discarded run per configuration, plus one warm-up pass before each timed trial |
| Gradient accumulation | Enabled |

All configurations used the same effective batch size of 128. Gradient accumulation was used to process each effective batch through smaller microbatches.

## 3. Measured Benchmark Results

The benchmark was repeated five times for each microbatch size. The following table reports the mean throughput, throughput standard deviation, mean training time, and mean peak PyTorch allocated GPU memory.

| Microbatch size | Mean throughput (samples/s) | Std. deviation | Mean time (s) | Mean peak memory (MB) |
|---:|---:|---:|---:|---:|
| 16 | 17,339.79 | 433.07 | 1.418 | 76.76 |
| 32 | 31,002.09 | 733.35 | 0.793 | 76.95 |
| 64 | 56,268.36 | 451.26 | 0.437 | 77.32 |
| 128 | 99,740.36 | 1,855.41 | 0.246 | 73.07 |

## 4. Throughput Analysis

Microbatch size 128 achieved the highest mean throughput, at 99,740.36 samples per second.

Compared with microbatch size 16, microbatch size 128 achieved approximately 5.75 times the throughput in this experiment.

Throughput increased as the microbatch size increased across the tested configurations.

This suggests that, for this particular MLP workload and GPU, processing larger microbatches reduced the overhead associated with repeated smaller forward and backward passes.

## 5. GPU Memory Analysis

The mean peak PyTorch allocated memory was relatively similar across the four configurations.

- Microbatch 16: 76.76 MB

- Microbatch 32: 76.95 MB

- Microbatch 64: 77.32 MB

- Microbatch 128: 73.07 MB

Microbatch size 128 achieved both the highest throughput and the lowest mean peak allocated memory among the tested configurations.

However, these results apply to this small MLP workload. They do not establish that larger microbatches will always use less memory for larger or more complex neural networks.

## 6. Observations

1. Microbatch size had a noticeable effect on training throughput.

2. Microbatch size 128 achieved the highest mean throughput.

3. Smaller microbatches did not provide a memory advantage for this workload.

4. The five repeated trials showed relatively consistent throughput measurements.

5. The experiment demonstrates the importance of evaluating microbatch configurations on the target hardware.

## 7. Limitations

- The experiment uses a single GPU and does not demonstrate actual distributed multi-GPU pipeline execution.

- The model is a relatively small synthetic MLP workload.

- Peak memory refers to PyTorch peak allocated memory, not total GPU memory usage.

- Results may vary with model architecture, dataset, batch size, GPU utilization, and software environment.

- The results do not establish performance trends for larger memory-bound models.

- The benchmark compares only four microbatch sizes.

- These measurements are hardware-specific and should not be generalized to other GPUs without further experiments.

## 8. Reproducibility

Activate the project virtual environment and run the repeated benchmark:

```bash

python -m src.benchmarks.gpu_microbatch_repeated   # writes to results/local/

```

Generate the throughput and memory graphs:

```bash

python -m src.visualization.gpu_microbatch_plots

```

### Saved experiment files

The RTX 5060 Ti results are stored separately from the previous RTX 3050 experiment.

- `results/rtx5060ti/gpu_microbatch_repeated_raw.csv`

- `results/rtx5060ti/gpu_microbatch_repeated_summary.csv`

- `results/rtx5060ti/gpu_microbatch_throughput.png`

- `results/rtx5060ti/gpu_microbatch_memory.png`

## 9. Conclusion

The experiment shows that microbatch size 128 achieved the highest measured throughput on the NVIDIA GeForce RTX 5060 Ti for the tested MLP workload.

It achieved a mean throughput of 99,740.36 samples per second, approximately 5.75 times the throughput of microbatch size 16.

The results provide an empirical hardware benchmark for PipeOpt and demonstrate why microbatch configuration should be evaluated using both throughput and memory measurements.

Further experiments with larger models, different memory requirements, and actual multi-GPU pipeline execution are needed to evaluate the generality of these findings.
