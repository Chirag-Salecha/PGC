# PipeOpt — Live Evaluation & Demo Guide

## Recommended Live Demonstration (Under 30 Seconds)

```powershell
cd C:\Users\dell\PipeOpt
.\.venv\Scripts\python.exe run_demo.py --quick
```

This executes all 8 stages automatically, uses the real NVIDIA RTX 3050 6GB Laptop GPU, validates every schedule, measures memory vs modeled estimates, runs optimization, generates all 12 graphs, runs the `pytest` suite (`119 passed, 1 skipped`), and saves a full log to `logs/`.

## Additional Demo Commands

| Purpose | Command |
|---|---|
| Full extended evaluation (5-trial MLP + 4 models) | `.\.venv\Scripts\python.exe run_demo.py --full` |
| Simulation-only (no GPU needed) | `.\.venv\Scripts\python.exe run_demo.py --simulation-only` |
| GPU-only memory & benchmark | `.\.venv\Scripts\python.exe run_demo.py --gpu-only` |
| Interactive Streamlit dashboard | `.\.venv\Scripts\streamlit.exe run app.py` |
| Full automated test suite | `.\.venv\Scripts\python.exe -m pytest -v` |
| Individual scheduler demo | `.\.venv\Scripts\python.exe -m src.schedulers.pipeline_simulator` |
| Individual memory profiler | `.\.venv\Scripts\python.exe -m src.schedulers.memory_profiler` |
| Stage balancing comparison | `.\.venv\Scripts\python.exe -m src.schedulers.stage_balancer` |
| Fixed 1F1B standalone script | `.\.venv\Scripts\python.exe test_1f1b.py` |

## Talking Points for Faculty Q&A

1. **Why is Interleaved 1F1B faster at `comm=0` but slower at `comm=0.5`?**  
   Splitting each physical stage into `v` virtual chunks cuts bubble time by `1/v` (`24.0 → 12.0 → 6.0` idle units), but increases cross-device activation/gradient transfers (`48 → 112 → 240` hops). See `graphs/communication_overhead.png`.
2. **Why did modeled memory differ from measured GPU memory by −9.74% to −16.84%?**  
   Persistent tensors (`params`, `grads`, `Adam states`) matched to 4 decimal places (`6.05 / 6.05 / 12.09 MB`). The ~5–6 MB gap reflects PyTorch temporary backward/optimizer scratch buffers, while `max_memory_reserved` (`42–44 MB`) includes caching-allocator block rounding.
3. **Why was multi-GPU NCCL skipped?**  
   This laptop has 1 physical RTX 3050 GPU. Rather than fabricating results, `src/distributed/pipeline_executor.py` validates the 2-stage mathematical gradient split locally (`max_diff = 1.58e-08`) and skips the NCCL integration test via `pytest.mark.skipif`.
4. **Why did native Windows hit 98.6k samples/s vs 34.2k samples/s in the old RTX 3050 CSV?**  
   The earlier run executed under WSL2/lower power limit (35W cap visible in the historical screenshot), whereas native Windows utilized full 95W TDP at 97% GPU utilization. Peak allocated memory remained identical (`52.88 / 53.07 / 53.45 / 49.20 MB`).
