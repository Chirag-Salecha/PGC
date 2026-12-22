from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.schedulers.pipeline_simulator import PipelineSimulator
from src.schedulers.memory_analysis import analyze_activation_memory


def collect_results():
    microbatch_counts = [1, 2, 4, 8, 16, 32]
    data = {
        "GPipe": {
            "makespan": [],
            "utilization": [],
            "activations": [],
            "throughput": [],
        },
        "1F1B": {
            "makespan": [],
            "utilization": [],
            "activations": [],
            "throughput": [],
        },
    }

    for count in microbatch_counts:
        for schedule in ["GPipe", "1F1B"]:
            sim = PipelineSimulator(
                num_stages=4,
                num_microbatches=count,
            )

            results = (
                sim.run_gpipe()
                if schedule == "GPipe"
                else sim.run_1f1b()
            )

            peaks = analyze_activation_memory(
                results,
                num_stages=4,
                verbose=False,
            )

            data[schedule]["makespan"].append(
                results["makespan"]
            )
            data[schedule]["utilization"].append(
                results["utilization_percent"]
            )
            data[schedule]["activations"].append(
                sum(peaks.values())
            )
            data[schedule]["throughput"].append(
                count / results["makespan"]
            )

    return microbatch_counts, data


def create_plot(x, gpipe, onef1b, ylabel, title, filename):
    plt.figure(figsize=(9, 5))

    plt.plot(x, gpipe, marker="o", label="GPipe")
    plt.plot(x, onef1b, marker="s", label="1F1B")

    plt.xlabel("Number of Microbatches")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(x)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    Path("results").mkdir(parents=True, exist_ok=True)
    plt.savefig(f"results/{filename}", dpi=300)
    plt.close()

    print(f"Saved: results/{filename}")


if __name__ == "__main__":
    x, data = collect_results()

    create_plot(
        x,
        data["GPipe"]["makespan"],
        data["1F1B"]["makespan"],
        "Makespan (time units)",
        "GPipe vs 1F1B: Makespan",
        "makespan_comparison.png",
    )

    create_plot(
        x,
        data["GPipe"]["utilization"],
        data["1F1B"]["utilization"],
        "Utilization (%)",
        "GPipe vs 1F1B: Pipeline Utilization",
        "utilization_comparison.png",
    )

    create_plot(
        x,
        data["GPipe"]["activations"],
        data["1F1B"]["activations"],
        "Sum of Per-Stage Peak Activations",
        "GPipe vs 1F1B: Activation Retention",
        "activation_comparison.png",
    )

    create_plot(
        x,
        data["GPipe"]["throughput"],
        data["1F1B"]["throughput"],
        "Microbatches per Time Unit",
        "GPipe vs 1F1B: Throughput",
        "throughput_comparison.png",
    )
