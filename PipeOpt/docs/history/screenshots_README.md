# PipeOpt — Evidence & Screenshots Index

> **Evidence Integrity Policy:** No fake or synthetic terminal screenshots are created. This folder stores **genuine verbatim execution logs** captured directly from real commands, while the **real generated figures** live in `graphs/`.

## Captured Genuine Execution Logs (`screenshots/evidence_logs/`)
- `demo_full_*.log` — Verbatim stdout from `python run_demo.py --full` (hardware detection, all 3 schedulers, validation, memory profiling, optimizer, 5-trial RTX 3050 MLP benchmark, multi-model benchmark, 2-stage gradient check, 12 graphs, pytest summary).
- `demo_quick_*.log` — Verbatim stdout from `python run_demo.py --quick`.

## Real Generated Result Graphs (`graphs/`)
1. `pipeline_schedule_gpipe.png` — GPipe schedule timeline (simulated)
2. `pipeline_schedule_1f1b.png` — Non-interleaved 1F1B timeline (simulated)
3. `pipeline_schedule_interleaved_1f1b.png` — Interleaved 1F1B (`v=2`) timeline (simulated)
4. `pipeline_schedule_comparison.png` — Stacked comparison of all 3 schedules (simulated)
5. `utilization_comparison.png` — Utilization vs microbatch count (simulated)
6. `activation_comparison.png` — Normalized peak activations vs microbatch count (modeled)
7. `communication_overhead.png` — Bubble vs communication crossover (simulated)
8. `stage_imbalance_comparison.png` — Unbalanced vs balanced equal-compute comparison (simulated)
9. `optimizer_comparison.png` — Feasible vs rejected over-budget candidates (modeled)
10. `memory_comparison.png` — Modeled vs measured allocated & reserved GPU memory (RTX 3050)
11. `microbatch_throughput.png` — Measured GPU throughput with std dev error bars (RTX 3050)
12. `model_comparison.png` — MLP, CNN, SmallResNet, SmallTransformer comparison (RTX 3050)

## How to Capture Live Screenshots on Windows (for Presentation Slides)
1. **Terminal demo:** Run `.\.venv\Scripts\python.exe run_demo.py --quick` in Windows Terminal and press `Win + Shift + S` to capture the hardware detection, scheduling, validation, memory, optimizer, GPU benchmark, and final summary panels.
2. **Pytest results:** Run `.\.venv\Scripts\python.exe -m pytest -v` and capture the final `119 passed, 1 skipped` summary.
3. **Interactive dashboard:** Run `.\.venv\Scripts\streamlit.exe run app.py`, open `http://localhost:8501`, and capture Tabs A–F using `Win + Shift + S`.
