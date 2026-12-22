# PipeOpt — Future Scope

1. **Multi-GPU Cluster Execution:** Execute `src/distributed/pipeline_executor.py --mode distributed --backend nccl` across 2–8 physical NVIDIA GPUs (NVLink and PCIe) to empirically measure activation/gradient transfer latency, overlap, and compare against the alpha-beta communication model.
2. **Zero-Bubble Pipeline Parallelism (ZB-H1 / ZB-H2):** Split backward passes into input-gradient ($B$) and weight-gradient ($W$) stages to further eliminate pipeline bubbles as proposed by Qi et al. [7].
3. **Bidirectional Pipelines (Chimera):** Implement dual-pipeline scheduling combining forward and reverse stage chains to reduce activation peaks and bubbles.
4. **Activation Checkpointing / Recomputation:** Model compute-vs-memory trade-offs when selective activation recomputation is enabled in the optimizer.
5. **Mixed Precision & Optimizer Sharding:** Extend `memory_estimator.py` for `fp16`/`bf16` autocast, master weights, and ZeRO-1/2/3 sharding.
6. **Automatic PyTorch FX Partitioning:** Trace real `nn.Module` graphs via `torch.fx`, profile per-layer CUDA execution time and tensor sizes, and feed measured layer costs directly into `partition_layer_costs_contiguous()`.
7. **Real Dataset Accuracy + Convergence Studies:** Download CIFAR-10 / WikiText-2 on networked hosts to verify loss curves and accuracy parity across schedules and microbatch sizes.
