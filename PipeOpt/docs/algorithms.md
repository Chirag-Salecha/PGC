# Algorithms

All schedules are built and timed in `src/schedulers/pipeline_simulator.py`. Time is in abstract units.

| Schedule | Order of work on each stage |
|---|---|
| GPipe | All forwards, then all backwards |
| 1F1B (non-interleaved) | `P - stage - 1` warm-up forwards, then alternate one forward and one backward, then drain |
| Interleaved 1F1B | Each physical stage holds `v` virtual chunks (stage = virtual_stage mod P); each chunk costs 1/v of the stage time |

For the interleaved schedule the executor may run a later ready task when the head of a stage queue is blocked. GPipe and 1F1B follow their queue strictly.

**Validation** checks that every task exists exactly once, stages never overlap, and forward/backward dependencies (including communication delay) hold.

**Memory model:** a forward retains one activation until its backward ends. Interleaved counts are divided by `v`. The default is 16 MB per activation, an assumption rather than a measurement.

**Optimizer:** choose M from {1, 2, 4, 8, 16, 32} maximising `M / makespan` with peak stage memory within budget. Ties: higher utilisation, then lower memory.

**Hardware-aware optimizer** (`src/benchmarks/hardware_microbatch_optimizer.py`): picks the highest measured throughput within a memory budget from a saved benchmark CSV.
