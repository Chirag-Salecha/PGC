# PipeOpt — Research Contribution & Publication Readiness

## Core Contributions

1. **Unified, Validated Educational & Research Testbed:** Integrates GPipe, non-interleaved 1F1B, and Megatron-LM-style virtual-stage Interleaved 1F1B inside a single deterministic, deadlock-checked discrete-event simulator verified across 1,080+ interleaved configurations.
2. **Quantified Bubble-vs-Communication Crossover:** Demonstrates exact `1/v` bubble reduction at zero communication cost (`24.0 → 12.0 → 6.0` idle units) alongside the empirical crossover where excessive communication delay (`c ≥ 0.20–0.28`) causes Interleaved 1F1B to lose to GPipe and non-interleaved 1F1B.
3. **Modeled-vs-Measured CUDA Memory Auditing:** Explicitly quantifies the gap between analytical formulas (`params + grads + optimizer + activations`), `torch.cuda.max_memory_allocated()`, and `torch.cuda.max_memory_reserved()` on Ampere RTX 3050 hardware.
4. **Fair Equal-Compute Stage Balancing:** Corrects unequal-workload imbalance comparisons by introducing continuous equal-work redistribution and exact DP contiguous layer-cost partitioning.
5. **Reproducible Multi-Model Single-GPU Baseline:** Establishes verified throughput/memory baselines across `MLP`, `SimpleCNN`, `SmallResNet`, and `SmallTransformer` with strict separation between simulated, modeled, and measured data.

## Path to Publication
To elevate PipeOpt from a strong university research project to a peer-reviewed systems workshop/conference submission (e.g., EuroSys/SC/IPDPS student workshops), add:
- Real 2–8 GPU NCCL empirical validation of `src/distributed/pipeline_executor.py` (PCIe vs NVLink).
- Zero-Bubble (`ZB-H1`/`ZB-H2`) and Chimera schedule implementations.
- `torch.fx` automated layer profiling feeding the DP stage partitioner.
