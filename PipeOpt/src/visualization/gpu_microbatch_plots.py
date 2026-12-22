import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_gpu_results(results_dir: Path, output_dir: Path):
    summary_path = results_dir / "gpu_microbatch_repeated_summary.csv"
    data = pd.read_csv(summary_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Throughput graph with standard deviation.
    plt.figure(figsize=(9, 5))
    plt.errorbar(
        data["microbatch_size"],
        data["mean_throughput"],
        yerr=data["std_throughput"],
        marker="o",
        capsize=5,
        linewidth=2,
    )
    plt.title("Measured GPU Throughput vs Microbatch Size")
    plt.xlabel("Microbatch Size")
    plt.ylabel("Throughput (samples/second)")
    plt.ylim(bottom=0)
    plt.xticks(data["microbatch_size"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    tp_path = output_dir / "gpu_microbatch_throughput.png"
    plt.savefig(tp_path, dpi=300)
    plt.close()

    # Peak memory graph (allocated + reserved if available).
    plt.figure(figsize=(9, 5))
    plt.plot(
        data["microbatch_size"],
        data["mean_peak_memory_mb"],
        marker="o",
        linewidth=2,
        label="Peak Allocated",
    )
    if "mean_peak_reserved_mb" in data.columns:
        plt.plot(
            data["microbatch_size"],
            data["mean_peak_reserved_mb"],
            marker="s",
            linewidth=2,
            label="Peak Reserved (Caching Allocator)",
        )
        plt.legend()
    plt.title("Measured GPU Peak Memory vs Microbatch Size")
    plt.xlabel("Microbatch Size")
    plt.ylabel("GPU Memory (MB)")
    plt.ylim(bottom=0)
    plt.xticks(data["microbatch_size"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    mem_path = output_dir / "gpu_microbatch_memory.png"
    plt.savefig(mem_path, dpi=300)
    plt.close()

    print("Graphs generated successfully:")
    print(tp_path)
    print(mem_path)


def main():
    parser = argparse.ArgumentParser(description="Plot PipeOpt GPU microbatch benchmark results")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.output_dir if args.output_dir is not None else args.results_dir
    plot_gpu_results(args.results_dir, out_dir)


if __name__ == "__main__":
    main()
