"""
Comprehensive publication-quality plotting module for PipeOpt.
Generates graphs in `graphs/` from live simulations and real CSV outputs.
Never uses fabricated or placeholder values.
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.schedulers.memory_analysis import analyze_activation_memory_units
from src.schedulers.microbatch_optimizer import optimize_microbatches_detailed
from src.schedulers.pipeline_simulator import PipelineSimulator
from src.schedulers.stage_balancer import compare_balanced_vs_unbalanced
from src.visualization.timeline import generate_timeline_comparison, save_single_timeline


def generate_all_schedule_graphs(graphs_dir: Path = Path("graphs"), num_stages: int = 4, num_microbatches: int = 8):
    graphs_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    sim = PipelineSimulator(num_stages=num_stages, num_microbatches=num_microbatches)
    gp = sim.run_gpipe()
    p = graphs_dir / "pipeline_schedule_gpipe.png"
    save_single_timeline(gp, num_stages, "GPipe Schedule (Simulated)", p)
    saved.append(p)

    f1 = sim.run_1f1b()
    p = graphs_dir / "pipeline_schedule_1f1b.png"
    save_single_timeline(f1, num_stages, "Non-Interleaved 1F1B Schedule (Simulated)", p)
    saved.append(p)

    il = sim.run_interleaved_1f1b(num_chunks=2)
    p = graphs_dir / "pipeline_schedule_interleaved_1f1b.png"
    save_single_timeline(il, num_stages, "Interleaved 1F1B (v=2) Schedule (Simulated)", p)
    saved.append(p)

    comp = graphs_dir / "pipeline_schedule_comparison.png"
    generate_timeline_comparison(num_stages=num_stages, num_microbatches=num_microbatches, output_path=comp)
    saved.append(comp)

    # Utilization & activation sweep across microbatch counts.
    mb_counts = [1, 2, 4, 8, 16, 32]
    series = {k: {"util": [], "acts": [], "makespan": []} for k in ["GPipe", "1F1B", "Interleaved 1F1B (v=2)"]}
    for m in mb_counts:
        s = PipelineSimulator(num_stages=num_stages, num_microbatches=m)
        for label, res in [
            ("GPipe", s.run_gpipe()),
            ("1F1B", s.run_1f1b()),
            ("Interleaved 1F1B (v=2)", s.run_interleaved_1f1b(num_chunks=2)),
        ]:
            units = analyze_activation_memory_units(res, num_stages)
            series[label]["util"].append(res["utilization_percent"])
            series[label]["acts"].append(sum(units.values()))
            series[label]["makespan"].append(res["makespan"])

    # Utilization comparison.
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, marker in [("GPipe", "o"), ("1F1B", "s"), ("Interleaved 1F1B (v=2)", "^")]:
        ax.plot(mb_counts, series[label]["util"], marker=marker, linewidth=2, label=label)
    ax.set_xlabel("Number of Microbatches")
    ax.set_ylabel("Pipeline Utilization (%)")
    ax.set_title(f"Pipeline Utilization vs Microbatches ({num_stages} stages, Simulated)")
    ax.set_xticks(mb_counts)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    p = graphs_dir / "utilization_comparison.png"
    plt.savefig(p, dpi=220)
    plt.close(fig)
    saved.append(p)

    # Activation retention comparison (normalized full-stage units).
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, marker in [("GPipe", "o"), ("1F1B", "s"), ("Interleaved 1F1B (v=2)", "^")]:
        ax.plot(mb_counts, series[label]["acts"], marker=marker, linewidth=2, label=label)
    ax.set_xlabel("Number of Microbatches")
    ax.set_ylabel("Sum of Per-Stage Peak Activations (stage-equiv. units)")
    ax.set_title(f"Peak Activation Retention ({num_stages} stages, Modeled)")
    ax.set_xticks(mb_counts)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    p = graphs_dir / "activation_comparison.png"
    plt.savefig(p, dpi=220)
    plt.close(fig)
    saved.append(p)

    # Communication overhead sweep across all 3 schedules.
    comms = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    comm_data = {k: [] for k in ["GPipe", "1F1B", "Interleaved 1F1B (v=2)", "Interleaved 1F1B (v=4)"]}
    for c in comms:
        s = PipelineSimulator(num_stages=num_stages, num_microbatches=num_microbatches, communication_time=c)
        comm_data["GPipe"].append(s.run_gpipe()["makespan"])
        comm_data["1F1B"].append(s.run_1f1b()["makespan"])
        comm_data["Interleaved 1F1B (v=2)"].append(s.run_interleaved_1f1b(2)["makespan"])
        comm_data["Interleaved 1F1B (v=4)"].append(s.run_interleaved_1f1b(4)["makespan"])

    fig, ax = plt.subplots(figsize=(9, 5))
    for label, marker in [
        ("GPipe", "o"),
        ("1F1B", "s"),
        ("Interleaved 1F1B (v=2)", "^"),
        ("Interleaved 1F1B (v=4)", "d"),
    ]:
        ax.plot(comms, comm_data[label], marker=marker, linewidth=2, label=label)
    ax.set_xlabel("Per-Hop Communication Delay (simulated time units)")
    ax.set_ylabel("Makespan (simulated time units)")
    ax.set_title(f"Communication Overhead Trade-Off ({num_stages} stages, {num_microbatches} MB, Simulated)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    p = graphs_dir / "communication_overhead.png"
    plt.savefig(p, dpi=220)
    plt.close(fig)
    saved.append(p)

    # Stage imbalance comparison (equal total compute).
    cmp = compare_balanced_vs_unbalanced([1.0, 1.5, 2.0, 1.0], [1.0, 1.5, 2.0, 1.0], num_microbatches=8, schedule="1F1B")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = ["Unbalanced\n[1, 1.5, 2, 1]", "Balanced\n[1.375 × 4]"]
    makespans = [cmp["unbalanced"]["makespan"], cmp["balanced"]["makespan"]]
    utils = [cmp["unbalanced"]["utilization_percent"], cmp["balanced"]["utilization_percent"]]
    axes[0].bar(labels, makespans, color=["#dc2626", "#16a34a"], width=0.5)
    axes[0].set_ylabel("Makespan (simulated units)")
    axes[0].set_title("Makespan (Same Total Compute)")
    for i, v in enumerate(makespans):
        axes[0].text(i, v + 0.5, f"{v:.2f}", ha="center", fontweight="bold")
    axes[1].bar(labels, utils, color=["#dc2626", "#16a34a"], width=0.5)
    axes[1].set_ylabel("Pipeline Utilization (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Utilization (Same Total Compute)")
    for i, v in enumerate(utils):
        axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")
    fig.suptitle("Stage Balancing Impact (1F1B, 8 Microbatches, Simulated)", fontweight="bold")
    plt.tight_layout()
    p = graphs_dir / "stage_imbalance_comparison.png"
    plt.savefig(p, dpi=220)
    plt.close(fig)
    saved.append(p)

    # Optimizer comparison (feasible vs rejected + optimum).
    opt = optimize_microbatches_detailed(
        num_stages=4,
        activation_mb=16.0,
        memory_budget_mb=96.0,
        candidates=[1, 2, 4, 8, 16, 32],
        forward_times=[1.0, 1.5, 2.0, 1.0],
        backward_times=[1.0, 1.5, 2.0, 1.0],
        communication_time=0.1,
        schedule="GPipe",
    )
    fig, ax1 = plt.subplots(figsize=(9, 5))
    cands = opt["candidates"]
    xs = np.arange(len(cands))
    colors = [
        "#16a34a" if (opt["selected"] and r["microbatches"] == opt["selected"]["microbatches"])
        else ("#2563eb" if r["feasible"] else "#dc2626")
        for r in cands
    ]
    bars = ax1.bar(xs, [r["throughput"] for r in cands], color=colors, width=0.55)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(r["microbatches"]) for r in cands])
    ax1.set_xlabel("Candidate Microbatch Count (GPipe, Budget = 96 MB)")
    ax1.set_ylabel("Modeled Throughput (microbatches / time unit)")
    ax1.set_title("Microbatch Optimizer: Feasible (Blue/Green) vs Rejected Over-Budget (Red)")
    for b, r in zip(bars, cands):
        tag = "BEST" if (opt["selected"] and r["microbatches"] == opt["selected"]["microbatches"]) else ("OK" if r["feasible"] else "OOM")
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, tag, ha="center", fontsize=8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p = graphs_dir / "optimizer_comparison.png"
    plt.savefig(p, dpi=220)
    plt.close(fig)
    saved.append(p)

    return saved


def generate_memory_comparison_graph(
    csv_path: Path = Path("results/memory_comparison.csv"),
    output_path: Path = Path("graphs/memory_comparison.png"),
) -> Optional[Path]:
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(df))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.bar(x - width, df["modeled_total_mb"], width, label="Modeled Total (Analytical)", color="#3b82f6")
    ax.bar(x, df["measured_peak_allocated_mb"], width, label="Measured Peak Allocated (CUDA)", color="#10b981")
    ax.bar(x + width, df["measured_peak_reserved_mb"], width, label="Measured Peak Reserved (CUDA)", color="#f59e0b")

    ymax = max(
        df["modeled_total_mb"].max(),
        df["measured_peak_allocated_mb"].max(),
        df["measured_peak_reserved_mb"].max(),
    )
    ax.set_ylim(0, ymax * 1.25)
    ax.set_xticks(x)
    ax.set_xticklabels([f"MB={m}" for m in df["microbatch_size"]])
    ax.set_ylabel("Memory (MB)")
    ax.set_title(f"Modeled vs Measured GPU Memory ({df['gpu_name'].iloc[0]})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, loc="upper center", framealpha=0.95)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def generate_gpu_throughput_graph(
    csv_path: Path,
    output_path: Path = Path("graphs/microbatch_throughput.png"),
) -> Optional[Path]:
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(
        df["microbatch_size"],
        df["mean_throughput"],
        yerr=df["std_throughput"],
        marker="o",
        capsize=5,
        linewidth=2,
        color="#2563eb",
    )
    gpu_label = df["gpu_name"].iloc[0] if "gpu_name" in df.columns else "CUDA GPU"
    ax.set_xlabel("Microbatch Size")
    ax.set_ylabel("Throughput (samples/second)")
    ax.set_title(f"Measured GPU Throughput vs Microbatch Size ({gpu_label})")
    ax.set_xticks(df["microbatch_size"])
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def generate_model_comparison_graph(
    csv_path: Path = Path("results/experiments/model_comparison.csv"),
    output_path: Path = Path("graphs/model_comparison.png"),
) -> Optional[Path]:
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    models = df["model"].tolist()
    axes[0].bar(models, df["mean_throughput"], color=["#2563eb", "#0ea5e9", "#10b981", "#f59e0b"])
    axes[0].set_ylabel("Mean Throughput (samples/second)")
    axes[0].set_title("Training Throughput (Measured)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", alpha=0.3)

    x = np.arange(len(models))
    w = 0.35
    axes[1].bar(x - w / 2, df["peak_allocated_mb"], w, label="Peak Allocated", color="#10b981")
    axes[1].bar(x + w / 2, df["peak_reserved_mb"], w, label="Peak Reserved", color="#f59e0b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=15)
    axes[1].set_ylabel("GPU Memory (MB)")
    axes[1].set_title("Peak GPU Memory (Measured)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    gpu_label = df["gpu_name"].iloc[0] if "gpu_name" in df.columns else "CUDA GPU"
    fig.suptitle(f"Multi-Model GPU Benchmark Comparison ({gpu_label})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    paths = generate_all_schedule_graphs()
    for path in paths:
        print(f"Saved: {path}")
