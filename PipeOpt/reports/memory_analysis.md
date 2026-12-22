# PipeOpt — Memory Analysis Report

**Device:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`cuda`, PyTorch `2.15.0+cu132`, CUDA `13.2`)  
**Model:** `MLP (512 → 1024 → 1024 → 10)`, `1,585,162` parameters, Adam optimizer, effective batch `128`  
**Raw Data:** `results/memory_comparison.csv` | **Graph:** `graphs/memory_comparison.png`

## Modeled vs Measured Comparison

| Microbatch | Modeled Total (MB) | Measured Peak Allocated (MB) | Measured Peak Reserved (MB) | Error (MB) | Error (%) |
|---:|---:|---:|---:|---:|---:|
| 16 | 25.35 | 30.49 | 42.00 | −5.14 | −16.84% |
| 32 | 25.66 | 30.49 | 42.00 | −4.83 | −15.83% |
| 64 | 26.28 | 30.49 | 44.00 | −4.21 | −13.80% |
| 128 | 27.52 | 30.49 | 44.00 | −2.97 | −9.74% |

## Component-Level Breakdown (Static State)

| Component | Modeled (MB) | Measured (MB) | Difference |
|---|---:|---:|---:|
| Parameters (fp32) | 6.0469 | 6.0469 | 0.0000 |
| Gradients (fp32) | 6.0469 | 6.0469 | 0.0000 |
| Adam States (`m`, `v`) | 12.0938 | 12.0938 | 0.0000 |
| Effective Batch Input (`128 × 512`) | 0.2510 | 0.2510 | 0.0000 |

## Why Theoretical vs Framework Measurements Differ

1. **Unmodeled temporary gradient/optimizer scratch buffers (~5–6 MB):** PyTorch Adam updates and autograd backward kernels materialize temporary intermediate tensors during `optimizer.step()` and `backward()`, keeping `measured_dynamic_delta_mb` near `6.05 MB` across all microbatch sizes.
2. **Caching allocator granularity:** `max_memory_reserved()` (`42–44 MB`) exceeds `max_memory_allocated()` (`30.49 MB`) because PyTorch's CUDA caching allocator allocates large slab blocks to avoid repeated `cudaMalloc` calls.
3. **Microbatch invariance on this small MLP:** Because persistent parameters + gradients + Adam states (`24.19 MB`) dominate activation size (`0.28–2.25 MB`), varying microbatch size from `16` to `128` produces negligible peak memory change while delivering dramatic throughput gains.
4. **Limitation:** Modeled memory is **never** reported as measured GPU memory.
