# PipeOpt — Technical Roadmap

## Completed Baseline (Pre-Upgrade)
- GPipe discrete-event simulator
- Simplified non-interleaved 1F1B simulator
- Basic boolean schedule validator
- Basic peak activation count analysis
- Single-GPU MLP microbatch benchmarking (RTX 3050 & RTX 5060 Ti historical runs)

## Current Upgrade Iteration
1. **Correctness & Hygiene:** Fix broken scripts (`test_1f1b.py`, `demo.py` CLI mismatches), guard import-time executions, clean stray files, establish Git checkpoint.
2. **Scheduling Engine:** Add Megatron-LM-style virtual-stage Interleaved 1F1B with intra- vs inter-device communication modelling, activation-fraction tracking, and detailed validation diagnostics.
3. **Memory & Profiling:** Separate analytical memory components (activations, parameters, gradients, optimizer states, temporary buffers) and validate against real PyTorch CUDA `max_memory_allocated` / `max_memory_reserved` measurements with error reporting.
4. **Adaptive Optimization:** Upgrade microbatch optimizer to support all 3 schedules, explicit budget enforcement, imbalance/communication reporting, ranking, and human-readable selection explanations.
5. **Stage Balancing:** Implement bottleneck detection, imbalance metrics, and equal-workload simulated redistribution comparisons.
6. **Multi-Model GPU Benchmarking:** Extend real GPU benchmarking beyond MLP to CNN, SmallResNet, and SmallTransformer with reproducible seeds and mean/median/std statistics.
7. **Distributed Pipeline:** Build a clean 2-stage `torch.distributed` pipeline module ready for multi-GPU NCCL hosts while honestly validating single-GPU limitations locally.
8. **Testing, Dashboard & One-Command Demo:** Comprehensive `pytest` suite, offline Streamlit dashboard (`app.py`), and reliable `run_demo.py` entrypoint.

## Future Research Directions
- Multi-node / multi-GPU empirical validation with NCCL communication profiling on 2–8 GPUs.
- Zero-Bubble pipeline schedules (splitting backward pass into `B` input-grad and `W` weight-grad tasks).
- Bidirectional pipelines (Chimera) and activation recomputation / checkpointing trade-off modeling.
- Automatic PyTorch `nn.Module` FX graph partitioning informed by real per-layer profiling.
- Integration of mixed-precision (`fp16`/`bf16`) and ZeRO optimizer-state sharding into the memory estimator.
