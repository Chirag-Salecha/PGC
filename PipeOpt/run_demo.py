"""
PipeOpt — One-Command Project Demonstration Entry Point

Implemented flags:
  --quick            Lightweight complete demo (default if no flag is given)
  --full             Extended multi-trial GPU & multi-model evaluation
  --simulation-only  Run all simulation, memory model, optimizer, balancer, and plot steps (no GPU)
  --gpu-only         Run hardware detection, CUDA memory profiling, and GPU benchmark only

All simulation, analytical, and measured GPU outputs are clearly labeled.
Logs are saved under `logs/`. Returns a nonzero exit code if any core step fails.
"""

import argparse
import csv
import datetime
import io
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TeeStream:
    """Write stdout simultaneously to console and log file."""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()


def check_dependencies() -> Dict[str, bool]:
    deps = {}
    for mod in ["numpy", "pandas", "matplotlib", "torch", "pytest"]:
        try:
            __import__(mod)
            deps[mod] = True
        except Exception:
            deps[mod] = False
    return deps


def banner():
    print("=========================================================")
    print("                    PIPEOPT FRAMEWORK")
    print("      Adaptive Microbatch and Pipeline Scheduling")
    print("=========================================================")


def run_demo(mode: str) -> int:
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"demo_{mode}_{ts}.log"

    core_failures: List[str] = []
    optional_warnings: List[str] = []
    generated_graphs: List[Path] = []
    saved_csvs: List[Path] = []

    with log_path.open("w", encoding="utf-8") as log_f:
        old_stdout = sys.stdout
        sys.stdout = TeeStream(old_stdout, log_f)
        try:
            banner()
            print(f"Mode: {mode} | Timestamp: {ts}")
            print(f"Log file: {log_path.relative_to(ROOT)}\n")

            # Dependency check
            deps = check_dependencies()
            missing_core = [k for k in ["numpy", "pandas", "matplotlib"] if not deps[k]]
            if missing_core:
                print(f"[ERROR] Missing required packages: {missing_core}")
                return 1

            run_sim = mode in ("quick", "full", "simulation-only")
            run_gpu = mode in ("quick", "full", "gpu-only")

            # -----------------------------------------------------------------
            # [1/8] HARDWARE DETECTION
            # -----------------------------------------------------------------
            print("[1/8] HARDWARE DETECTION")
            hw = {
                "cuda_available": False,
                "gpu_count": 0,
                "gpu_name": "None",
                "torch_version": "unavailable",
                "cuda_version": "None",
            }
            if deps["torch"]:
                import torch
                from src.distributed.pipeline_executor import detect_hardware_capabilities

                caps = detect_hardware_capabilities()
                hw["cuda_available"] = caps["cuda_available"]
                hw["gpu_count"] = caps["gpu_count"]
                hw["torch_version"] = caps["pytorch_version"]
                hw["cuda_version"] = str(caps["cuda_version"])
                if caps["gpus"]:
                    hw["gpu_name"] = caps["gpus"][0]["name"]
                    props = caps["gpus"][0]
                    print(f"GPU: {props['name']} ({props['total_memory_mb']:.0f} MiB, CC {props['compute_capability']})")
                else:
                    print("GPU: No CUDA GPU detected")
                print(f"PyTorch: {caps['pytorch_version']} | CUDA runtime: {caps['cuda_version']} | Available: {caps['cuda_available']}")
                print(f"Physical GPU count: {caps['gpu_count']} | Multi-GPU pipeline supported: {caps['multi_gpu_pipeline_supported']}")
                print(f"Device: {'CUDA' if caps['cuda_available'] else 'CPU'}")
                try:
                    smi = subprocess.run(
                        ["nvidia-smi", "--query-gpu=driver_version,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                        capture_output=True,
                        text=True,
                    )
                    if smi.returncode == 0 and smi.stdout.strip():
                        print(f"nvidia-smi: {smi.stdout.strip()}")
                except OSError:
                    print("nvidia-smi: not available")
            else:
                print("PyTorch: NOT INSTALLED (GPU steps unavailable)")
                if mode == "gpu-only":
                    core_failures.append("hardware_detection_no_torch")

            # -----------------------------------------------------------------
            # [2/8] PIPELINE SCHEDULING (SIMULATED)
            # -----------------------------------------------------------------
            sched_results = {}
            valid_map = {}
            if run_sim:
                print("\n[2/8] PIPELINE SCHEDULING (SIMULATED: P=4, M=8, comm=0.0)")
                from src.schedulers.pipeline_simulator import PipelineSimulator

                P, M = 4, 8
                for name, fn in [
                    ("GPipe", lambda s: s.run_gpipe()),
                    ("1F1B", lambda s: s.run_1f1b()),
                    ("Interleaved 1F1B (v=2)", lambda s: s.run_interleaved_1f1b(num_chunks=2)),
                ]:
                    try:
                        sim = PipelineSimulator(num_stages=P, num_microbatches=M, communication_time=0.0)
                        res = fn(sim)
                        vr = sim.validate_schedule_detailed()
                        sched_results[name] = res
                        valid_map[name] = vr
                        print(
                            f"  {name:<24}: COMPLETED | makespan={res['makespan']:.2f} | "
                            f"util={res['utilization_percent']:.2f}% | idle={res['idle_time']:.2f} | "
                            f"comm_hops={res['communication_events']}"
                        )
                    except Exception as exc:
                        core_failures.append(f"scheduler_{name}")
                        print(f"  {name:<24}: FAILED ({exc})")

                # Save demo schedule CSV (new experiment directory; never overwrites originals).
                exp_dir = ROOT / "results" / "experiments"
                exp_dir.mkdir(parents=True, exist_ok=True)
                sched_csv = exp_dir / f"demo_schedules_{mode}.csv"
                with sched_csv.open("w", newline="") as f:
                    w = csv.DictWriter(
                        f,
                        fieldnames=["schedule", "stages", "microbatches", "makespan", "utilization_percent", "idle_time", "throughput", "communication_events", "valid", "data_type"],
                    )
                    w.writeheader()
                    for name, res in sched_results.items():
                        w.writerow({
                            "schedule": name,
                            "stages": P,
                            "microbatches": M,
                            "makespan": round(res["makespan"], 4),
                            "utilization_percent": round(res["utilization_percent"], 4),
                            "idle_time": round(res["idle_time"], 4),
                            "throughput": round(res["throughput"], 4),
                            "communication_events": res["communication_events"],
                            "valid": valid_map[name].is_valid,
                            "data_type": "simulated",
                        })
                saved_csvs.append(sched_csv)

                # -------------------------------------------------------------
                # [3/8] SCHEDULE VALIDATION
                # -------------------------------------------------------------
                print("\n[3/8] SCHEDULE VALIDATION")
                for name, vr in valid_map.items():
                    status = "PASSED" if vr.is_valid else f"FAILED ({'; '.join(vr.errors[:2])})"
                    print(f"  {name:<24}: {status} ({vr.checked_tasks}/{vr.expected_tasks} tasks)")
                    if not vr.is_valid:
                        core_failures.append(f"validation_{name}")

                # Stage balancing summary (equal total compute).
                from src.schedulers.stage_balancer import compare_balanced_vs_unbalanced

                bal = compare_balanced_vs_unbalanced(
                    [1.0, 1.5, 2.0, 1.0],
                    [1.0, 1.5, 2.0, 1.0],
                    num_microbatches=8,
                    schedule="1F1B",
                )
                print(
                    f"  Stage balancing (sim)   : unbalanced makespan={bal['unbalanced']['makespan']:.2f} "
                    f"({bal['unbalanced']['utilization_percent']:.1f}%) -> balanced={bal['balanced']['makespan']:.2f} "
                    f"({bal['balanced']['utilization_percent']:.1f}%), speedup={bal['speedup']:.2f}x"
                )
            else:
                print("\n[2/8] PIPELINE SCHEDULING: SKIPPED (--gpu-only)")
                print("\n[3/8] SCHEDULE VALIDATION: SKIPPED (--gpu-only)")

            # -----------------------------------------------------------------
            # [4/8] MEMORY ANALYSIS (MODELED + REAL GPU PROFILING)
            # -----------------------------------------------------------------
            print("\n[4/8] MEMORY ANALYSIS")
            mem_csv = ROOT / "results" / "memory_comparison.csv"
            if run_sim:
                from src.schedulers.memory_analysis import analyze_activation_memory_units
                for name, res in sched_results.items():
                    units = analyze_activation_memory_units(res, 4)
                    print(
                        f"  Modeled {name:<22}: sum_peak_units={sum(units.values()):.2f} "
                        f"| max_stage_mem(@16MB)={max(units.values()) * 16.0:.2f} MB"
                    )

            if run_gpu and hw["cuda_available"]:
                try:
                    from src.schedulers.memory_profiler import run_memory_comparison
                    mem_rows = run_memory_comparison(
                        microbatch_sizes=[16, 32, 64, 128],
                        save_csv=mem_csv,
                    )
                    saved_csvs.append(mem_csv)
                    sample = mem_rows[-1]  # MB=128
                    print(
                        f"  Measured vs Modeled (MLP MB=128): "
                        f"modeled={sample['modeled_total_mb']:.2f} MB | "
                        f"allocated={sample['measured_peak_allocated_mb']:.2f} MB | "
                        f"reserved={sample['measured_peak_reserved_mb']:.2f} MB | "
                        f"error={sample['error_percent']:+.2f}%"
                    )
                except Exception as exc:
                    core_failures.append("memory_profiler")
                    print(f"  GPU memory profiling FAILED: {exc}")
            elif run_gpu and not hw["cuda_available"]:
                print("  Measured GPU memory: SKIPPED (CUDA unavailable)")
                optional_warnings.append("cuda_unavailable_for_memory_profiler")

            # -----------------------------------------------------------------
            # [5/8] MICRO-BATCH OPTIMIZATION (SIMULATED)
            # -----------------------------------------------------------------
            if run_sim:
                print("\n[5/8] MICRO-BATCH OPTIMIZATION (MODELED)")
                from src.schedulers.microbatch_optimizer import optimize_microbatches_detailed

                for sched, budget in [("GPipe", 96.0), ("1F1B", 96.0), ("GPipe", 48.0)]:
                    rep = optimize_microbatches_detailed(
                        num_stages=4,
                        activation_mb=16.0,
                        memory_budget_mb=budget,
                        candidates=[1, 2, 4, 8, 16, 32],
                        forward_times=[1.0, 1.5, 2.0, 1.0],
                        backward_times=[1.0, 1.5, 2.0, 1.0],
                        communication_time=0.1,
                        schedule=sched,
                    )
                    sel = rep["selected"]
                    sel_str = (
                        f"M={sel['microbatches']} (mem={sel['memory']:.1f} MB, tp={sel['throughput']:.4f})"
                        if sel else "NONE FEASIBLE"
                    )
                    print(
                        f"  {sched:<6} budget={budget:>5.1f} MB -> selected: {sel_str} "
                        f"[accepted={rep['feasible_count']}, rejected={rep['rejected_count']}]"
                    )
            else:
                print("\n[5/8] MICRO-BATCH OPTIMIZATION: SKIPPED (--gpu-only)")

            # -----------------------------------------------------------------
            # [6/8] GPU BENCHMARK & DISTRIBUTED VALIDATION
            # -----------------------------------------------------------------
            print("\n[6/8] GPU BENCHMARK (MEASURED)")
            gpu_out_dir = ROOT / "results" / "experiments" / f"demo_{mode}"
            gpu_summary_csv = gpu_out_dir / "gpu_microbatch_repeated_summary.csv"
            if run_gpu and hw["cuda_available"]:
                try:
                    from src.benchmarks.gpu_microbatch_repeated import run_repeated_benchmark
                    trials = 2 if mode == "quick" else 5
                    epochs = 1 if mode == "quick" else 3
                    samples = 4096 if mode == "quick" else 8192
                    summary, _ = run_repeated_benchmark(
                        output_dir=gpu_out_dir,
                        sizes=[16, 32, 64, 128],
                        trials=trials,
                        effective_batch_size=128,
                        epochs=epochs,
                        num_samples=samples,
                    )
                    saved_csvs.append(gpu_summary_csv)
                    best = max(summary, key=lambda r: r["mean_throughput"])
                    print(
                        f"  GPU Best (MLP): MB={best['microbatch_size']} | "
                        f"throughput={best['mean_throughput']:.2f} samples/s | "
                        f"time={best['mean_time_seconds']:.3f}s | "
                        f"alloc={best['mean_peak_memory_mb']:.2f} MB | "
                        f"reserved={best['mean_peak_reserved_mb']:.2f} MB"
                    )

                    # Full mode also runs multi-model comparison (MLP, CNN, SmallResNet, SmallTransformer).
                    if mode == "full":
                        from src.benchmarks.model_comparison import run_model_comparison
                        model_csv = ROOT / "results" / "experiments" / "model_comparison.csv"
                        run_model_comparison(output_csv=model_csv, num_samples=1024, epochs=2, trials=2)
                        saved_csvs.append(model_csv)

                    # Single-device 2-stage split validation (honest: NOT multi-GPU).
                    from src.distributed.pipeline_executor import validate_single_device_stage_split
                    dist_val = validate_single_device_stage_split(batch_size=64, num_microbatches=4)
                    print(
                        f"  2-stage split validation (single GPU, NOT multi-GPU): "
                        f"gradients_match={dist_val['gradients_match']} (max_diff={dist_val['max_grad_diff']:.2e})"
                    )
                    if hw["gpu_count"] < 2:
                        print("  Real multi-GPU NCCL execution: SKIPPED (only 1 physical GPU detected)")
                except Exception as exc:
                    core_failures.append("gpu_benchmark")
                    print(f"  GPU benchmark FAILED: {exc}")
                    traceback.print_exc()
            elif run_gpu and not hw["cuda_available"]:
                print("  SKIPPED: CUDA is not available.")
                optional_warnings.append("gpu_benchmark_skipped_no_cuda")
            else:
                print("  SKIPPED: --simulation-only mode")

            # -----------------------------------------------------------------
            # [7/8] VISUALIZATION
            # -----------------------------------------------------------------
            print("\n[7/8] VISUALIZATION")
            try:
                from src.visualization.plots import (
                    generate_all_schedule_graphs,
                    generate_gpu_throughput_graph,
                    generate_memory_comparison_graph,
                    generate_model_comparison_graph,
                )

                graphs_dir = ROOT / "graphs"
                if run_sim:
                    generated_graphs.extend(generate_all_schedule_graphs(graphs_dir))
                if mem_csv.exists():
                    p = generate_memory_comparison_graph(mem_csv, graphs_dir / "memory_comparison.png")
                    if p:
                        generated_graphs.append(p)
                if gpu_summary_csv.exists():
                    p = generate_gpu_throughput_graph(gpu_summary_csv, graphs_dir / "microbatch_throughput.png")
                    if p:
                        generated_graphs.append(p)
                model_csv = ROOT / "results" / "experiments" / "model_comparison.csv"
                if model_csv.exists():
                    p = generate_model_comparison_graph(model_csv, graphs_dir / "model_comparison.png")
                    if p:
                        generated_graphs.append(p)
                print(f"  Generated {len(generated_graphs)} graph(s) in graphs/")
                for g in generated_graphs:
                    print(f"    - {g.relative_to(ROOT) if g.is_absolute() else g}")
            except Exception as exc:
                core_failures.append("visualization")
                print(f"  Visualization FAILED: {exc}")

            # -----------------------------------------------------------------
            # [8/8] FINAL VALIDATION
            # -----------------------------------------------------------------
            print("\n[8/8] FINAL VALIDATION")
            test_status = "SKIPPED"
            if deps["pytest"]:
                pt = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "--tb=no"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                last_line = pt.stdout.strip().splitlines()[-1] if pt.stdout.strip() else "no output"
                test_status = last_line
                if pt.returncode != 0:
                    core_failures.append("pytest_suite")
            print(f"  Core tests  : {test_status}")
            print(f"  Saved CSVs  : {len(saved_csvs)} file(s)")
            print(f"  Saved graphs: {len(generated_graphs)} file(s)")
            if optional_warnings:
                print(f"  Warnings    : {', '.join(optional_warnings)}")
            overall = "PASSED" if not core_failures else f"FAILED ({', '.join(core_failures)})"
            print(f"  Demo status : {overall}")

            print("\n=========================================================")
            print("                  PIPEOPT DEMO FINISHED")
            print("=========================================================")
            return 0 if not core_failures else 1
        finally:
            sys.stdout = old_stdout


def main():
    parser = argparse.ArgumentParser(description="PipeOpt one-command demonstration")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Run lightweight complete core demo (default)")
    group.add_argument("--full", action="store_true", help="Run extended demo including multi-model GPU benchmark")
    group.add_argument("--simulation-only", action="store_true", help="Run simulation, optimizer, balancing, and plots only")
    group.add_argument("--gpu-only", action="store_true", help="Run hardware detection, memory profiling, and GPU benchmark only")
    args = parser.parse_args()

    if args.full:
        mode = "full"
    elif args.simulation_only:
        mode = "simulation-only"
    elif args.gpu_only:
        mode = "gpu-only"
    else:
        mode = "quick"

    sys.exit(run_demo(mode))


if __name__ == "__main__":
    main()
