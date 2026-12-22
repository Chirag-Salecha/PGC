# PipeOpt: An Adaptive Microbatch and Pipeline Scheduling Framework

A Parallel and GPU Computing university project by Chirag Salecha, Achyuth RH and Adarsh MR.

## Problem
In pipeline parallelism, stages sit idle while the pipeline fills and drains, and stored activations use memory. Which schedule and microbatch count reduce idle time while staying within a memory budget?

## Objectives and features
- Simulate and validate GPipe, 1F1B and Interleaved 1F1B schedules
- Model activation memory and stage imbalance; balance stages
- Select a microbatch count under a memory budget
- Benchmark microbatching and four small models on one GPU
- Streamlit dashboard, plots and automated tests

**Real multi-GPU execution is not demonstrated.** Multi-stage results are simulated.

## Quick start
```bash
pip install -r requirements.txt
python run_demo.py --simulation-only
python -m pytest -q
python -m streamlit run app.py
```

## Simulated results (P=4, M=8, zero communication delay)

| Schedule | Makespan | Utilisation | Modeled max stage memory | Comm hops |
|---|---|---|---|---|
| GPipe | 22 | 72.73% | 128 MB | 48 |
| 1F1B | 22 | 72.73% | 64 MB | 48 |
| Interleaved 1F1B (v=2) | 19 | 84.21% | 88 MB | 112 |

Measured GPU results (historical, RTX 3050) are reported separately in [docs/experiments.md](docs/experiments.md).

## Documentation
[Architecture](docs/architecture.md) · [Algorithms](docs/algorithms.md) · [Installation](docs/installation.md) · [Experiments](docs/experiments.md) · [Limitations](docs/limitations.md)

## Structure
```
src/        schedulers, benchmarks, models, distributed, visualization
tests/      pytest suite
results/    recorded CSVs, text outputs and figures
graphs/     generated plots
reports/    audit reports and evidence logs
docs/       documentation, diagrams and history
run_demo.py, demo.py, app.py
```

## Future work
Run on two or more physical GPUs; communication-aware and zero-bubble scheduling; more trials; larger models and real datasets.

## License
MIT is **proposed** and needs the project owners' approval before publication.
