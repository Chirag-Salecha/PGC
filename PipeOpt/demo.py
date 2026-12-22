"""PipeOpt faculty demo. Calls the existing modules; defines no scheduling algorithms.
Run from anywhere:  python demo.py [--pause] [--skip-gpu] [--open]
"""
import argparse, csv, importlib, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "demo"
ACT_MB = 16  # modeled activation size, same value the project uses
problems = []


def head(title, explain):
    if ARGS.pause:
        input("\n[Press Enter to continue]")
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}\n{explain}\n", flush=True)


def run(*module_args, cwd=ROOT):
    """Run an existing project module; report failure without stopping the demo."""
    sys.stdout.flush()
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    print(f"$ python -m {' '.join(module_args)}", flush=True)
    ok = subprocess.run([sys.executable, "-m", *module_args], cwd=cwd, env=env).returncode == 0
    if not ok:
        problems.append(module_args[0])
        print(f"!! {module_args[0]} failed (error shown above). Continuing.")
    return ok


def has(name):
    try:
        importlib.import_module(name)
        return True
    except Exception as error:  # a broken CUDA install can raise more than ImportError
        print(f"  {name}: NOT AVAILABLE ({type(error).__name__}: {error})")
        return False


def show_csv(path):
    print(f"\n{path.relative_to(ROOT)}")
    with path.open() as f:
        for row in csv.reader(f):
            cells = []
            for v in row:
                try:
                    cells.append(f"{float(v):.2f}" if "." in v else v)
                except ValueError:
                    cells.append(v)
            print("  " + " | ".join(f"{c:>19}" for c in cells))


def main():
    sys.path.insert(0, str(ROOT))
    from src.schedulers.pipeline_simulator import PipelineSimulator
    from src.schedulers.memory_analysis import analyze_activation_memory
    from src.schedulers.microbatch_optimizer import optimize_microbatches

    P, M = ARGS.stages, ARGS.microbatches
    OUT.mkdir(parents=True, exist_ok=True)

    head("0. DEPENDENCY CHECK AND TESTS", "The simulator needs only Python. Graphs and GPU steps need extra packages.")
    print(f"  Python {sys.version.split()[0]}")
    mpl, pd, torch_ok = has("matplotlib"), has("pandas"), has("torch")
    cuda = False
    if torch_ok:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  PyTorch {torch.__version__} | CUDA available: {cuda}")
        if cuda:
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    run("pytest", "tests", "-q")

    head("1. CONFIGURATION", "A stage is one part of the model; a microbatch is one slice of a batch.\nAll times are abstract units, not seconds.")
    print(f"  Stages: {P}\n  Microbatches: {M}\n  Forward/backward time per stage: 1.0\n  Communication delay: 0.0")

    results = {}
    for step, name, method, text in [
        (2, "GPipe", "run_gpipe", "Each stage runs ALL forward passes, then ALL backward passes."),
        (3, "1F1B", "run_1f1b", "Simplified, non-interleaved: warm-up forwards, then one forward + one backward, then drain."),
    ]:
        head(f"{step}. {name} SCHEDULE (SIMULATED)", text + "\nF2 = forward of microbatch 2, B2 = its backward.")
        sim = PipelineSimulator(P, M)
        res = getattr(sim, method)()
        for s in range(P):
            ops = sorted((t for t in res["tasks"] if t.stage == s), key=lambda t: t.start)
            print(f"  Stage {s}: " + " ".join(f"{t.direction[0].upper()}{t.microbatch}" for t in ops))
        print()
        sim.print_results(res)
        results[name] = (sim, res)

    head("4. COMPARISON (SIMULATED)", "Makespan = total time. Utilization = busy time / (stages x makespan).")
    print(f"  {'Schedule':<8}{'Makespan':>10}{'Utilization':>14}{'Idle time':>12}")
    for name, (_, r) in results.items():
        print(f"  {name:<8}{r['makespan']:>10.2f}{r['utilization_percent']:>13.2f}%{r['idle_time']:>12.2f}")
    a, b = results["GPipe"][1]["makespan"], results["1F1B"][1]["makespan"]
    print("\n  Makespan is the SAME for both here." if abs(a - b) < 1e-9 else f"\n  Makespans differ by {abs(a - b):.2f} units.")

    print("\n  Same schedulers, other timing conditions (makespan):")
    print(f"  {'Condition':<34}{'GPipe':>8}{'1F1B':>8}")
    slow = [1.0] * P
    slow[P // 2] = 3.0
    for label, times, delay in [("unit times, no delay", [1.0] * P, 0.0),
                                (f"stage {P // 2} is 3x slower", slow, 0.0),
                                ("communication delay 0.5", [1.0] * P, 0.5)]:
        x, y = (getattr(PipelineSimulator(P, M, times, times, delay), m)()["makespan"]
                for m in ("run_gpipe", "run_1f1b"))
        print(f"  {label:<34}{x:>8.2f}{y:>8.2f}")
    print("  So neither schedule is always faster in this model.")

    head("5. SCHEDULE VALIDATION", "Checks: every task exists once, no overlap on a stage, and dependencies are respected.")
    for name, (sim, _) in results.items():
        print(f"  {name}: {'PASSED' if sim.validate_schedule() else 'FAILED'}")
    bad = PipelineSimulator(P, M)
    bad.run_gpipe()
    task = next(t for t in bad.tasks if t.direction == "backward")
    task.start, task.end = 0.0, 1.0  # deliberate error on a throwaway copy
    print(f"  Deliberately corrupted copy (a backward moved to time 0): "
          f"{'PASSED (unexpected!)' if bad.validate_schedule() else 'REJECTED, as expected'}")

    head("6. ACTIVATION MEMORY (MODELED, NOT GPU MEASUREMENTS)",
         f"An activation is retained from the end of its forward to the end of its backward.\nEstimate = peak retained count x {ACT_MB} MB (an assumed size).")
    rows = []
    for name, (_, r) in results.items():
        peaks = analyze_activation_memory(r, P, verbose=False)
        print(f"  {name}:")
        for s, n in peaks.items():
            print(f"    Stage {s}: {n} activations -> {n * ACT_MB} MB")
        print(f"    Sum of per-stage peaks: {sum(peaks.values())}")
        rows.append({"schedule": name, "stages": P, "microbatches": M, "makespan": r["makespan"],
                     "utilization_percent": r["utilization_percent"], "idle_time": r["idle_time"],
                     "sum_peak_activations": sum(peaks.values())})
    sim_csv = OUT / "demo_schedule_comparison.csv"
    with sim_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    head("7. MODELED MICROBATCH OPTIMIZER (SIMULATED)",
         "Uses the project's own settings: 4 stages (independent of --stages), stage times\n"
         "[1, 1.5, 2, 1], delay 0.1, 1F1B schedule. 96 MB is the module's default budget;\n"
         "32 MB (from the project's budget sweep) is shown so you can see rejections.")
    for budget in (96, 32):
        optimize_microbatches(memory_budget_mb=budget, forward_times=[1.0, 1.5, 2.0, 1.0],
                              backward_times=[1.0, 1.5, 2.0, 1.0], communication_time=0.1)

    head("8. REAL SINGLE-GPU BENCHMARK (MEASURED)",
         "One GPU, one MLP, gradient accumulation. This is NOT multi-GPU pipeline execution.\n"
         "Unchanged settings: batch 128, microbatches 16/32/64/128, 3 epochs, 5 trials.")
    gpu_dir, fresh = OUT / "gpu", False
    shutil.rmtree(gpu_dir, ignore_errors=True)  # never show an earlier run as today's
    if ARGS.skip_gpu or not cuda:
        print("  SKIPPED: " + ("--skip-gpu was given." if ARGS.skip_gpu else "CUDA is not available."))
    else:
        fresh = run("src.benchmarks.gpu_microbatch_repeated", "--output-dir", str(gpu_dir))
        if fresh and mpl and pd:
            run("src.visualization.gpu_microbatch_plots", "--results-dir", str(gpu_dir))

    head("9. HARDWARE-AWARE OPTIMIZER (RECORDED RTX 3050 DATA)",
         "Reads the saved results/rtx3050 summary CSV, NOT the run above.\n"
         "A configuration is rejected if its measured peak memory exceeds the budget.")
    for budget in ("48", "52"):
        run("src.benchmarks.hardware_microbatch_optimizer", "--memory-budget-mb", budget)

    head("10. RESULTS, CSV FILES AND GRAPHS", "New files go to results/demo/; your saved results are not overwritten.")
    if mpl:
        print("Graphs below use the project's fixed settings (4 stages; timeline uses 8 microbatches).")
        run("src.visualization.benchmark_plots", cwd=OUT)
        run("src.visualization.timeline", cwd=OUT)
    else:
        print("  Graph generation SKIPPED: matplotlib is missing.")
    show_csv(sim_csv)
    recorded = ROOT / "results" / "rtx3050"
    if fresh:
        print("\nTODAY'S GPU RUN:")
        show_csv(gpu_dir / "gpu_microbatch_repeated_summary.csv")
    print("\nRECORDED RTX 3050 RUN (saved earlier):")
    show_csv(recorded / "gpu_microbatch_repeated_summary.csv")

    graphs = sorted((OUT / "results").rglob("*.png")) if mpl else []
    graphs += sorted((gpu_dir if fresh else recorded).glob("*.png"))
    print("\nGraphs" + ("" if fresh else " (GPU graphs are the recorded ones)") + ":")
    for g in graphs:
        print(f"  {g.relative_to(ROOT)}")
    if ARGS.open:
        if shutil.which("explorer.exe") and shutil.which("wslpath"):
            for g in graphs:
                win = subprocess.run(["wslpath", "-w", str(g)], capture_output=True, text=True).stdout.strip()
                subprocess.run(["explorer.exe", win])
        else:
            print("  --open works only in WSL; open the files above manually.")

    head("DEMO FINISHED", "")
    print("All steps that ran succeeded." if not problems else f"FAILED steps: {', '.join(problems)}")
    return 1 if problems else 0


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PipeOpt demo")
    p.add_argument("--stages", type=positive, default=4)
    p.add_argument("--microbatches", type=positive, default=8)
    p.add_argument("--skip-gpu", action="store_true")
    p.add_argument("--pause", action="store_true", help="wait for Enter between steps")
    p.add_argument("--open", action="store_true", help="open graphs (WSL)")
    ARGS = p.parse_args()
    sys.exit(main())
