<div align="center">

# Occupancy and Block Size Tuning in CUDA

### Parallel and GPU Computing · Evaluation 2 · Theme 5

**CUDA C++ · GPU Occupancy APIs · SAXPY · CUDA Events · Performance Benchmarking**

**NVIDIA GeForce RTX 5060 Ti | Compute Capability 12.0 | CUDA Toolkit 13.4**

</div>

---

## Project overview

CUDA kernel performance depends on how work is divided among GPU threads, how many blocks can reside on each streaming multiprocessor (SM), and how much on-chip memory each block consumes. This project investigates the interaction between **thread-block size**, **register usage**, **dynamic shared memory**, **theoretical occupancy**, and **kernel execution time** using a reproducible SAXPY workload.

Six block sizes—**32, 64, 128, 256, 512 and 1024 threads per block**—are benchmarked on a single NVIDIA GPU. A second experiment repeats the measurements while reserving **0 KB, 4 KB or 16 KB of dynamic shared memory per block**. CUDA occupancy APIs estimate how many blocks and warps can be resident on each SM, while CUDA events record kernel timings. Every output is checked against a CPU reference.

> **Result at a glance:** In the supplied baseline sweep, **128 threads/block** recorded the lowest *median* execution time (**0.508896 ms**), with **512 threads/block** nearly identical (**0.508928 ms**). All baseline configurations passed CPU validation. These measurements describe the included run; they are not a universal recommendation for all GPUs or kernels.

![Block Size vs Kernel Execution Time](graphs/block_size_vs_time.png)

## Objectives and evaluation checkpoints

| Checkpoint | Evaluation requirement | Evidence in this repository |
|:--|:--|:--|
| **CP1 — Execution model** | Explain threads, warps, blocks, SMs, occupancy and limiting resources | [Architecture diagrams](docs/architecture_diagrams.md), technical background below |
| **CP2 — Block-size sweep** | Benchmark 32, 64, 128, 256, 512 and 1024 threads/block | [CUDA source](src/occupancy_tuning.cu), [benchmark CSV](results/block_size_results.csv), execution-time graph |
| **CP3 — Occupancy analysis** | Inspect compiler register usage and use CUDA occupancy APIs | Compiler screenshot, [occupancy CSV](results/occupancy_results.csv), occupancy graph |
| **CP4 — Shared-memory study** | Compare timing and occupancy with added dynamic shared memory | [Shared-memory CSV](results/shared_memory_results.csv), comparison graphs |
| **CP5 — Interpretation** | Explain why peak occupancy is not always peak performance; identify the best measured configuration | Results, observations and conclusion below |

## Hardware and software environment

The following specifications are recorded in the submitted results and terminal evidence. Hardware figures should be regenerated when running the project on another device.

| Property | Recorded value |
|:--|:--|
| GPU | **NVIDIA GeForce RTX 5060 Ti** |
| GPU architecture | NVIDIA Blackwell |
| Compute capability | **12.0** |
| Streaming multiprocessors | **36** |
| GPU global memory | **16,310.6 MiB** (as reported by the program) |
| Warp size | **32 threads** |
| Maximum threads per block | **1024** |
| Registers per SM | **65,536** |
| Shared memory per SM | **102,400 bytes** |
| Maximum reported shared memory per block | **49,152 bytes** |
| Registers per thread | **12** (compiler `ptxas` output; see evidence screenshot) |
| Register spills | **0 bytes** reported for spill loads and stores |
| CUDA Toolkit | **13.4** (environment documented for the submission) |
| Host environment | Windows; Visual Studio x64 C++ build tools |
| Python tools | Python 3 and Matplotlib for plotting |

### Software prerequisites

- CUDA-compatible NVIDIA GPU, matching GPU driver, and supported CUDA Toolkit.
- NVIDIA CUDA compiler (`nvcc`).
- On Windows, Microsoft Visual C++ build tools, accessible through an **x64 Native Tools Command Prompt**.
- Python 3 and `matplotlib` to regenerate charts.

The included Windows build script targets **`sm_120`**. If using a different NVIDIA GPU, change the architecture flag to one supported by that GPU and the installed toolkit.

## Repository structure

```text
PGC-Evaluation2-Theme5/
├── README.md
├── .gitignore
├── src/
│   └── occupancy_tuning.cu         # CUDA kernel, benchmarks, validation, occupancy API calls
├── scripts/
│   ├── build_and_run.bat           # Windows compilation and execution
│   └── plot_results.py            # Generates five performance graphs
├── results/
│   ├── gpu_properties.csv
│   ├── block_size_results.csv
│   ├── occupancy_results.csv
│   └── shared_memory_results.csv
├── graphs/
│   ├── block_size_vs_time.png
│   ├── block_size_vs_occupancy.png
│   ├── baseline_vs_shared_time.png
│   ├── shared_memory_vs_occupancy.png
│   └── occupancy_vs_time.png
├── screenshots/
│   ├── 03_04_compilation_ptxas_registers_and_run_start.png
│   └── 05_06_07_08_09_execution_benchmarks_occupancy_shared_validation.png
└── docs/
    ├── architecture_diagrams.md
    └── viva_questions.md
```

The project ZIP supplied for this README contains the files above. **No PowerPoint is included in that ZIP**, so the repository tree does not claim one.

## CUDA execution model

CUDA executes a **kernel** over a **grid** of thread blocks. A block consists of many threads; threads are organized into groups of 32 called **warps**. Streaming multiprocessors (SMs) host resident blocks and schedule ready warps.

```mermaid
flowchart TD
    K[CUDA kernel launch] --> G[Grid]
    G --> B0[Block 0]
    G --> B1[Block 1]
    G --> BN[Block N]
    B0 --> W0[One or more warps]
    B1 --> W1[One or more warps]
    BN --> WN[One or more warps]
    W0 --> T0[32 threads per warp]
    W1 --> T1[32 threads per warp]
    WN --> TN[32 threads per warp]
```

The one-dimensional thread index for the SAXPY kernel is:

```cpp
size_t i = blockIdx.x * blockDim.x + threadIdx.x;
```

Each SM has finite **register capacity**, **shared-memory capacity**, **thread/warp slots**, and **resident-block slots**. The launch configuration determines how these resources are allocated. For additional diagrams, see [docs/architecture_diagrams.md](docs/architecture_diagrams.md).

### What is occupancy?

**Theoretical occupancy** describes the fraction of an SM's maximum warps that can be resident for a particular kernel and launch configuration:

$$
\text{Occupancy (\%)} =
\frac{\text{Resident blocks per SM} \times \text{Warps per block}}
{\text{Maximum warps per SM}} \times 100
$$

The submitted run uses **48 maximum resident warps/SM**, as indicated by the occupancy results. For a block size of 128 threads:

- Warps per block = 128 / 32 = **4**.
- Estimated active blocks per SM = **12**.
- Estimated active warps per SM = 12 × 4 = **48**.
- Theoretical occupancy = 48 / 48 × 100 = **100%**.

This is an **API-derived resource estimate**, not a direct measurement of achieved occupancy, SM utilization, or GPU utilization. A GPU can have high theoretical occupancy while being limited by memory bandwidth, instruction throughput, or other factors.

### Why registers and shared memory matter

**Registers** store per-thread values. Higher registers/thread can reduce how many threads and blocks fit on an SM; register spilling can cause additional memory traffic. Compiler output in the included terminal evidence reports **12 registers per thread**, with **0 bytes of spill loads/stores** for the compiled kernel.

**Shared memory** is fast on-chip storage allocated to blocks. Reserving more shared memory per block can leave room for fewer resident blocks. More on-chip memory does not automatically make a workload faster—it helps when the kernel benefits from reuse or cooperation.

## Workload: SAXPY

SAXPY (**Single-Precision A·X Plus Y**) is a standard element-wise vector operation:

$$
\mathrm{out}[i] = a\,x[i] + y[i]
$$

For this project, **a = 2.5** and the vector contains **16,777,216 float elements** (\(2^{24}\)). Each thread processes a single index after checking the array bounds. Input vectors are initialized deterministically, copied from CPU memory to GPU memory, and compared with CPU-computed values.

```cpp
if (i < n) out[i] = a * x[i] + y[i];
```

SAXPY is a useful controlled benchmark because its arithmetic is simple and the memory-access pattern is regular. As a result, the experiment isolates launch configuration and resource effects more clearly than a large multi-stage algorithm would.

## Experimental methodology

1. **Initialize the GPU and vectors.** Query device properties; allocate host and device arrays; compute CPU reference values.
2. **Baseline block-size sweep.** Launch SAXPY with exactly **32, 64, 128, 256, 512, 1024** threads per block.
3. **Warm up and measure.** Perform one untimed warm-up launch, then **15 timed launches** per configuration using `cudaEventRecord`, `cudaEventSynchronize`, and `cudaEventElapsedTime`.
4. **Report median kernel time.** Sort the collected execution times and take the median. The provided code reports **median, not average**; this distinction matters because the instructor's original task requests an average after warm-up.
5. **Verify correctness.** Copy results back to the host and compare against CPU reference, using an absolute-difference tolerance of **1e-5**.
6. **Estimate occupancy.** Call `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for each block size; also invoke `cudaOccupancyMaxPotentialBlockSize`. Compute resident warps and occupancy percentage from device limits.
7. **Repeat with shared-memory pressure.** Allocate **0**, **4096**, and **16384 bytes** of dynamic shared memory per block and repeat measurements for all six block sizes.
8. **Export artifacts.** Write four CSV reports, then use the Matplotlib script to generate five PNG plots.

**Measurement scope:** CUDA-event timing covers the kernel launch interval on the GPU. It **excludes host-to-device and device-to-host copies, memory allocation, CPU reference calculation, and plotting**. Each benchmark case separately allocates and copies data before its timed loop.

**Dynamic-memory caveat:** The kernel writes to the extra shared-memory scratch area and executes a synchronization barrier when shared memory is requested. The allocation is intentionally **resource pressure**, not a SAXPY acceleration method. Thus, the shared-memory variants may differ in executed instructions as well as reserved memory; timing differences are not attributable exclusively to occupancy.

## Build, run, and regenerate plots

### Option A — Windows build script

Open an **x64 Native Tools Command Prompt for Visual Studio** in the repository root:

```cmd
scripts\build_and_run.bat
```

The script checks `nvcc`, compiles the CUDA source for `sm_120` with verbose `ptxas` output, and launches the executable. The benchmark overwrites the CSVs under `results/` with measurements from the machine running it.

### Option B — Manual compilation and execution

```cmd
nvcc -O2 -arch=sm_120 --ptxas-options=-v src\occupancy_tuning.cu -o occupancy_tuning.exe
occupancy_tuning.exe
```

To change the input count and number of repetitions:

```cmd
occupancy_tuning.exe 16777216 15
```

Arguments are **`<vector_elements> <repetitions>`**, respectively. By default, the program uses **16,777,216 elements** and **15 repetitions** (and enforces at least 5 repetitions when a count is explicitly supplied).

### Regenerate all five graphs

```cmd
python -m pip install matplotlib
python scripts\plot_results.py
```

`plot_results.py` reads the CSVs under `results/` and writes figures to `graphs/`. The charts are therefore tied directly to the archived numeric data.

### Helpful checks

```cmd
nvidia-smi
nvcc --version
where cl
```

If the compilation command fails because `cl.exe` is missing, use Visual Studio's **x64 Native Tools Command Prompt**. If the target GPU is not `sm_120`, choose an architecture flag compatible with that GPU.

## Results — baseline block-size sweep

These values are transcribed from the submitted [`results/block_size_results.csv`](results/block_size_results.csv), not generated for this README.

| Threads/block | Blocks launched | Warps/block | Median time (ms) | Theoretical occupancy | Validation |
|---:|---:|---:|---:|---:|:---:|
| 32 | 524,288 | 1 | 0.548192 | 50.00% | PASS |
| 64 | 262,144 | 2 | 0.509344 | 100.00% | PASS |
| **128** | **131,072** | **4** | **0.508896** | **100.00%** | **PASS** |
| 256 | 65,536 | 8 | 0.511808 | 100.00% | PASS |
| 512 | 32,768 | 16 | 0.508928 | 100.00% | PASS |
| 1024 | 16,384 | 32 | 0.514368 | 66.67% | PASS |

**Interpretation:** The minimum recorded baseline median is **0.508896 ms at 128 threads/block**. The 512-thread configuration is only **0.000032 ms (0.032 µs)** slower in the archived run, a difference too small to treat as proof of an enduring performance advantage without additional repeated benchmark sessions. The 32-thread case is the slowest in this sweep.

![Baseline block-size sweep](graphs/block_size_vs_time.png)

## Results — theoretical occupancy

From the supplied [`results/occupancy_results.csv`](results/occupancy_results.csv):

| Threads/block | Resident blocks/SM | Resident warps/SM | Theoretical occupancy |
|---:|---:|---:|---:|
| 32 | 24 | 24 | 50.00% |
| 64 | 24 | 48 | 100.00% |
| 128 | 12 | 48 | 100.00% |
| 256 | 6 | 48 | 100.00% |
| 512 | 3 | 48 | 100.00% |
| 1024 | 1 | 32 | 66.67% |

The CSV's `registers_per_thread` field contains the literal placeholder **`compiler_reported_separately`**. The actual **12-register** value is visible in the submitted `ptxas` screenshot; it is **not** stored as a numeric CSV field. Likewise, the CSV's `limiting_resources` field contains a general API-model label rather than a per-configuration bottleneck classification. We therefore do **not** claim to have isolated a single limiting resource for every row.

**Key finding:** 64–512 threads/block all reach **100% theoretical occupancy**, but they do **not** all have identical kernel execution times. This directly illustrates why an occupancy percentage alone cannot select the fastest launch configuration.

![Theoretical occupancy vs block size](graphs/block_size_vs_occupancy.png)

![Occupancy versus execution time](graphs/occupancy_vs_time.png)

## Results — dynamic shared-memory pressure

The second sweep reserved **0 KB**, **4 KB**, and **16 KB** per block. The full results for all six block sizes appear in [`results/shared_memory_results.csv`](results/shared_memory_results.csv). Representative values:

| Threads/block | Shared memory/block | Median time (ms) | Resident blocks/SM | Theoretical occupancy |
|---:|---:|---:|---:|---:|
| 32 | 0 KB | 0.548256 | 24 | 50.00% |
| 32 | 4 KB | 0.594304 | 20 | 41.67% |
| 32 | 16 KB | 1.825088 | 5 | 10.42% |
| 64 | 0 KB | 0.509600 | 24 | 100.00% |
| 64 | 4 KB | 0.514752 | 20 | 83.33% |
| 64 | 16 KB | 1.004704 | 5 | 20.83% |
| 128 | 0 KB | 0.512640 | 12 | 100.00% |
| 128 | 4 KB | 0.513920 | 12 | 100.00% |
| 128 | 16 KB | 0.595296 | 5 | 41.67% |
| 512 | 0 KB | 0.507200 | 3 | 100.00% |
| 512 | 4 KB | 0.511872 | 3 | 100.00% |
| 512 | 16 KB | 0.513792 | 3 | 100.00% |

**Observations:** At **32 threads/block**, raising the allocation from 0 KB to 16 KB reduced estimated occupancy from **50% to 10.42%**, and the archived median time increased from about **0.548 ms to 1.825 ms**. For **512 threads/block**, the theoretical occupancy remained **100%** in all three shared-memory configurations shown, with much smaller differences in timing. Since the benchmark's shared-memory path also adds synchronization and scratch-memory instructions, these results show the impact of the combined resource-pressure experiment, not a clean occupancy-only causal effect.

The shared-memory sweep is a **separate set of measurements** from the initial baseline sweep. Its 0 KB timings can differ slightly from the earlier baseline values due to measurement variability and run ordering.

![Dynamic shared memory vs timing](graphs/baseline_vs_shared_time.png)

![Dynamic shared memory vs occupancy](graphs/shared_memory_vs_occupancy.png)

## Validation and console evidence

The submitted CSVs mark **PASS** for all six baseline block sizes and all **18 shared-memory configurations** (six block sizes × three shared-memory allocations). Validation is based on an element-wise CPU reference and an absolute error threshold of **1e-5**. The source exits normally after generating the results, and the archived screenshots provide terminal evidence of compiler output and execution.

**Compilation and run evidence** — including the compiler's **12-register** report and no reported spills:

![Compiler output and CUDA program start](screenshots/05_06_07_08_09_execution_benchmarks_occupancy_shared_validation.png)

**Benchmark output and graph-generation evidence:**

![Benchmark cases and plotting command](screenshots/03_04_compilation_ptxas_registers_and_run_start.png)

The original screenshot filenames are preserved as provided in the submission, even though each image contains multiple stages of the session.

## Why highest occupancy is not always fastest

Occupancy describes **how many warps could be resident**, not how quickly useful work completes. Once enough warps exist to hide memory latency, additional resident warps may have little benefit. Runtime also depends on memory traffic, memory bandwidth, instruction count, synchronization, scheduling overhead, cache behavior, GPU clock state, and noise from other system activity.

SAXPY reads two input arrays and writes one output array, making it a useful memory-oriented example. In the submitted run, multiple block sizes have **identical theoretical occupancy** but slightly different timings. **128 threads/block** is the observed baseline winner, yet **512 threads/block** is effectively tied within a very small measured gap. A robust production decision would use additional independent runs, report variability, and test representative inputs.

## Limitations and opportunities for improvement

1. **Median vs instructor-requested average:** The archived source measures 15 launches per configuration but saves **only the median**. To meet an explicit *average-time* requirement, modify the benchmark to also export the arithmetic mean (and preferably standard deviation) of the repeated CUDA-event timings; do not relabel the existing median values as averages.
2. **Theoretical vs achieved occupancy:** Occupancy APIs model resident blocks and warps; achieved occupancy and SM/memory utilization were not profiled with Nsight Compute in the submitted artifacts.
3. **Register details:** The compiler screenshot reports 12 registers/thread; the occupancy CSV stores a text placeholder instead of that number.
4. **Shared-memory experiment:** The extra allocation is used for pressure testing and also causes additional scratch operations and a barrier, so the experiment does not isolate reservation size from all execution changes.
5. **Run-to-run stability:** A single archived sweep cannot establish that small timing differences are statistically significant; thermal state, clocks and background processes can influence measurements.
6. **Scope:** Only a single GPU, one vector length, one arithmetic kernel, and kernel-only timings are represented in the submitted data.
7. **Causality:** The general `limiting_resources` label in the CSV does not identify which exact limit dominates each row.

## Real-world applications

- **Deep learning:** Choosing launch parameters for vectorized operators, normalization steps, and fused kernels, where register pressure and memory access influence throughput.
- **Scientific computing:** Tuning vector operations and simulation kernels for specific accelerator models.
- **High-performance computing:** Balancing block size and on-chip resource allocation to support efficient scheduling and latency hiding.

## Key conclusion

> **Maximum theoretical occupancy does not guarantee minimum kernel runtime.** On the recorded NVIDIA GeForce RTX 5060 Ti benchmark, **128 threads per block** produced the lowest baseline median execution time (**0.508896 ms**), while **512 threads per block** was nearly tied (**0.508928 ms**). Additional dynamic shared memory reduced occupancy markedly for some smaller block sizes. Good CUDA tuning combines correctness checks, resource analysis, and repeatable GPU measurements rather than selecting a block size based on occupancy alone.

## Viva preparation and supporting material

- [CUDA execution and SM diagrams](docs/architecture_diagrams.md)
- [25 viva questions with concise answers](docs/viva_questions.md)
- [CUDA implementation](src/occupancy_tuning.cu)
- [Complete archived numerical results](results/)

## References

- NVIDIA, [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/).
- NVIDIA, [CUDA Runtime API — Occupancy](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html).
- NVIDIA, [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/).
- NVIDIA, [CUDA Toolkit Documentation](https://docs.nvidia.com/cuda/).

---

<div align="center"><strong>PGC Evaluation 2 · Theme 5 · Occupancy and Block Size Tuning in CUDA</strong></div>
