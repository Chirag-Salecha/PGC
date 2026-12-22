# Experiment 8: Mixed Precision Training (FP32 vs AMP)

A PyTorch experiment comparing standard 32-bit floating-point training (FP32) with Automatic Mixed Precision (AMP/FP16) on the MNIST handwritten-digit classification task.

## Objectives
- Compare FP32 and AMP training across multiple batch sizes.
- Measure training time, test accuracy, and peak CUDA memory allocation.
- Observe how batch size affects each precision mode.
- Understand trade-offs between throughput, memory use, and accuracy.

## Experiment setup
| Item | Configuration |
|---|---|
| Dataset | MNIST (60,000 training / 10,000 test images) |
| Input | 28 × 28 grayscale images |
| Model | Convolutional Neural Network (CNN) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Cross-entropy |
| Epochs per run | 5 |
| Precision modes | FP32 and AMP (FP16 autocast + GradScaler) |
| Batch sizes | 32, 64, 128, 256 |
| GPU | NVIDIA RTX 5060 Ti* |

*The RTX 5060 Ti was reported during the associated lab work; verify that the same device was used for every run before treating this as a controlled hardware specification.*

## Methodology
Eight configurations were evaluated: two precision modes across four batch sizes. FP32 uses standard full-precision training. AMP uses CUDA autocast with FP16 and gradient scaling through PyTorch GradScaler.

- Average epoch time is calculated from epochs 2–5, excluding the first epoch as a warm-up measurement.
- Total training time sums all five epoch times, including the first epoch.
- Peak memory is the measured CUDA allocation above baseline, in MB.
- Final accuracy is the test-set accuracy at the end of training.

Because the first epoch is excluded from average epoch time but included in total time, these timing columns are not directly interchangeable.

## Results
Time is in seconds, accuracy is a percentage, and memory is in MB.

| Precision | Batch size | Avg. epoch time | Total time | Test accuracy | Peak memory |
|---|---:|---:|---:|---:|---:|
| FP32 | 32 | 4.36 | 22.35 | 97.66% | 1040 |
| AMP | 32 | 6.28 | 33.19 | 97.57% | 434 |
| FP32 | 64 | 2.10 | 10.59 | 96.92% | 578 |
| AMP | 64 | 3.04 | 16.86 | 97.36% | 290 |
| FP32 | 128 | 1.97 | 11.88 | 95.07% | 1041 |
| AMP | 128 | 1.77 | 14.68 | 96.95% | 498 |
| FP32 | 256 | 2.18 | 11.24 | 95.61% | 578 |
| AMP | 256 | 1.40 | 10.52 | 93.77% | 290 |

## Observations
### Memory usage
AMP reduced measured peak memory for every tested batch size.

| Batch size | FP32 memory (MB) | AMP memory (MB) | Reduction |
|---:|---:|---:|---:|
| 32 | 1040 | 434 | 58.27% |
| 64 | 578 | 290 | 49.83% |
| 128 | 1041 | 498 | 52.16% |
| 256 | 578 | 290 | 49.83% |

The measured reduction ranged from approximately 49.8% to 58.3%.

### Training speed
AMP did not improve speed at every batch size. Its average epoch time was lower at batch sizes 128 and 256, but higher at 32 and 64. The fastest recorded average epoch was AMP with batch size 256 (1.40 seconds).

### Accuracy
The highest recorded accuracy was 97.66% with FP32 at batch size 32. The highest AMP accuracy was 97.36% at batch size 64. AMP at batch size 256 recorded 93.77%.

### Interpretation
For this workload, AMP consistently reduced measured CUDA memory allocation, but speed and accuracy depended on batch size. Mixed precision should be evaluated against the workload and hardware rather than assumed to be faster in every case.

Memory measurements can be affected by runtime allocation, library workspaces, and execution details. These results alone do not establish a single cause for the non-monotonic memory pattern.

## Reproducing the experiment
1. Install Python and a CUDA-enabled PyTorch build compatible with your NVIDIA GPU and driver.
2. Install dependencies with `pip install -r requirements.txt`.
3. Confirm CUDA availability with `python -c "import torch; print(torch.cuda.is_available())"`.
4. Run `python run_experiment.py`.
5. Generate charts with `python analyze_results.py`.

The training code downloads MNIST if it is not already available locally. Do not commit downloaded dataset files, virtual environments, or Python cache files.

Exact results can vary with GPU model, driver, CUDA/PyTorch versions, data loading, and system load. The measurements in results.csv are the recorded results for this run.

## Repository structure
~~~text
PGC-L8-Mixed-Precision-Lab/
├── data/                  # Downloaded MNIST data (not tracked)
├── results.csv            # Measurements for all 8 configurations
├── run_experiment.py      # Training experiment entry point
├── lab_common.py          # Dataset, model, training and metric helpers
├── analyze_results.py     # CSV analysis and chart generation
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md
~~~

## Dependencies
- Python
- PyTorch
- Torchvision
- Matplotlib (for charts)

For CUDA support, install the PyTorch build compatible with your NVIDIA driver and CUDA environment using the official PyTorch installation selector.

## Conclusion
The experiment demonstrates a memory-efficiency advantage for AMP on this MNIST CNN workload. However, AMP did not consistently improve training speed or preserve the best observed accuracy across all batch sizes. The appropriate precision mode depends on whether the priority is memory savings, throughput, or accuracy.

**Experiment:** 8 – Mixed Precision Training  
**Repository:** https://github.com/Sankalp2772/PGC-L8-Mixed-Precision-Lab