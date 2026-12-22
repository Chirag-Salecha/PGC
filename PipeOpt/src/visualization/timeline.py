from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from src.schedulers.pipeline_simulator import PipelineSimulator


def plot_schedule(ax, results: Dict, num_stages: int, title: str):
    tasks = results["tasks"]
    num_chunks = results.get("num_chunks", 1)

    for task in tasks:
        if task.direction == "forward":
            color = "#2563eb" if task.chunk % 2 == 0 else "#60a5fa"
            prefix = "F"
        else:
            color = "#ea580c" if task.chunk % 2 == 0 else "#fb923c"
            prefix = "B"

        ax.barh(
            task.stage,
            task.end - task.start,
            left=task.start,
            height=0.62,
            color=color,
            edgecolor="black",
            linewidth=0.6,
        )

        label = (
            f"{prefix}{task.microbatch}"
            if num_chunks == 1
            else f"{prefix}{task.microbatch}.c{task.chunk}"
        )
        width = task.end - task.start
        fontsize = 6.5 if width >= 0.45 else 5.2
        ax.text(
            (task.start + task.end) / 2,
            task.stage,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color="white" if task.chunk % 2 == 0 else "#0f172a",
            fontweight="bold",
        )

    ax.set_title(
        f"{title}  |  Makespan: {results['makespan']:.2f}  |  "
        f"Utilization: {results['utilization_percent']:.1f}%  |  "
        f"Idle: {results['idle_time']:.2f}",
        fontsize=11,
        fontweight="bold",
        pad=26,
    )
    ax.set_xlabel("Simulation time (abstract units)")
    ax.set_ylabel("Pipeline stage")
    ax.set_yticks(range(num_stages))
    ax.set_yticklabels([f"Stage {i}" for i in range(num_stages)])
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    handles = [
        mpatches.Patch(color="#2563eb", label="Forward (chunk 0)"),
        mpatches.Patch(color="#ea580c", label="Backward (chunk 0)"),
    ]
    if num_chunks > 1:
        handles += [
            mpatches.Patch(color="#60a5fa", label="Forward (odd chunk)"),
            mpatches.Patch(color="#fb923c", label="Backward (odd chunk)"),
        ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=len(handles),
        fontsize=8,
        framealpha=0.95,
    )


def save_single_timeline(results: Dict, num_stages: int, title: str, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, max(4.2, num_stages * 1.1)))
    plot_schedule(ax, results, num_stages, title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_timeline_comparison(
    num_stages: int = 4,
    num_microbatches: int = 8,
    communication_time: float = 0.0,
    output_path: Path = Path("results/pipeline_schedule_comparison.png"),
):
    sim = PipelineSimulator(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        communication_time=communication_time,
    )
    gpipe = sim.run_gpipe()
    onef1b = sim.run_1f1b()
    interleaved = sim.run_interleaved_1f1b(num_chunks=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(15, max(10, num_stages * 2.8)))
    plot_schedule(axes[0], gpipe, num_stages, "GPipe Pipeline Schedule (Simulated)")
    plot_schedule(axes[1], onef1b, num_stages, "Non-Interleaved 1F1B Pipeline Schedule (Simulated)")
    plot_schedule(axes[2], interleaved, num_stages, "Interleaved 1F1B (v=2) Pipeline Schedule (Simulated)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    path = generate_timeline_comparison()
    print(f"Timeline chart saved successfully: {path}")
