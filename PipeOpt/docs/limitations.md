# Limitations

- Multi-stage pipelines are **simulated**. Real multi-GPU execution is not demonstrated (NOT VERIFIED).
- Time units are abstract; activation size (16 MB) is assumed.
- The headline comparison uses zero communication delay.
- Benchmarks use synthetic data, small models, one GPU and few trials, with high variance.
- On a single GPU, microbatching is not pipeline parallelism.
- The optimizer searches a fixed candidate list.

See `docs/history/LIMITATIONS_original.md` for the earlier notes.
