# PipeOpt — Reproducibility Guide

## Environment
- OS: Windows 11 (native execution verified; WSL2 also supported)
- Python: `3.14.7` (`.venv\Scripts\python.exe`)
- PyTorch: `2.15.0+cu132`
- CUDA Driver / Runtime: `596.08` / `13.2`
- GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (6,144 MiB, CC 8.6)
- Random seeds: `torch.manual_seed(42)`, `random.Random(2026)` for trial-order shuffling

## Exact Reproduction Commands (from `C:\Users\dell\PipeOpt`)

```powershell
# Hardware verification
nvidia-smi
.\.venv\Scripts\python.exe check_gpu.py

# Complete quick demonstration
.\.venv\Scripts\python.exe run_demo.py --quick

# Full extended evaluation (matches EXPERIMENTAL_RESULTS.md)
.\.venv\Scripts\python.exe run_demo.py --full

# Simulation-only (no GPU needed)
.\.venv\Scripts\python.exe run_demo.py --simulation-only

# Individual components
.\.venv\Scripts\python.exe -m src.schedulers.pipeline_simulator
.\.venv\Scripts\python.exe -m src.schedulers.memory_analysis
.\.venv\Scripts\python.exe -m src.schedulers.memory_profiler
.\.venv\Scripts\python.exe -m src.schedulers.microbatch_optimizer
.\.venv\Scripts\python.exe -m src.schedulers.stage_balancer
.\.venv\Scripts\python.exe -m src.benchmarks.schedule_comparison
.\.venv\Scripts\python.exe -m src.benchmarks.model_comparison
.\.venv\Scripts\python.exe -m src.distributed.pipeline_executor --mode validate

# Automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# Interactive offline dashboard
.\.venv\Scripts\streamlit.exe run app.py
```

## Notes on Original Data Preservation
- Historical experiments under `results/rtx3050/`, `results/rtx5060ti/`, and `results/simulation/` are **never overwritten**.
- New experiment runs write to `results/experiments/`, `results/memory_comparison.csv`, `graphs/`, and `logs/`.
