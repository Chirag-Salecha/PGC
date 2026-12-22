import argparse
import csv
from pathlib import Path
from typing import Optional

RESULTS_FILE = Path("results/gpu_microbatch_repeated_summary.csv")


def optimize_microbatch(memory_budget_mb: float, results_file: Optional[Path] = None):
    if memory_budget_mb <= 0:
        raise ValueError("Memory budget must be positive.")

    path = Path(results_file) if results_file is not None else RESULTS_FILE
    required_columns = {
        "microbatch_size",
        "mean_throughput",
        "std_throughput",
        "mean_time_seconds",
        "mean_peak_memory_mb",
    }

    with path.open("r", newline="") as file:
        reader = csv.DictReader(file)
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Benchmark CSV is missing required columns.")

        results = [
            {
                "microbatch_size": int(row["microbatch_size"]),
                "throughput": float(row["mean_throughput"]),
                "std": float(row["std_throughput"]),
                "time": float(row["mean_time_seconds"]),
                "memory": float(row["mean_peak_memory_mb"]),
            }
            for row in reader
        ]

    if not results:
        raise ValueError("No benchmark results found.")

    feasible = [result for result in results if result["memory"] <= memory_budget_mb]

    print(f"\nHARDWARE-AWARE MICROBATCH OPTIMIZATION ({path})")
    print(f"GPU memory budget: {memory_budget_mb:.2f} MB\n")
    print(f"{'Microbatch':>12} | {'Throughput':>12} | {'Memory (MB)':>12} | {'Status':>10}")
    print("-" * 58)

    for result in results:
        status = "FEASIBLE" if result in feasible else "REJECTED"
        print(
            f"{result['microbatch_size']:>12} | "
            f"{result['throughput']:>12.2f} | "
            f"{result['memory']:>12.2f} | "
            f"{status:>10}"
        )

    if not feasible:
        print("\nNo configuration fits the specified memory budget.")
        return None

    best = max(feasible, key=lambda item: item["throughput"])
    print("\nOPTIMAL MEASURED CONFIGURATION")
    print(f"Microbatch size : {best['microbatch_size']}")
    print(f"Throughput      : {best['throughput']:.2f} samples/second")
    print(f"Execution time  : {best['time']:.3f} seconds")
    print(f"Peak memory     : {best['memory']:.2f} MB")
    print(f"Throughput std  : {best['std']:.2f} samples/second")

    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--memory-budget-mb",
        type=float,
        default=52.0,
        help="Maximum allowed measured peak allocated GPU memory.",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=RESULTS_FILE,
        help="Path to benchmark summary CSV.",
    )
    args = parser.parse_args()

    if args.memory_budget_mb <= 0:
        parser.error("Memory budget must be positive.")

    optimize_microbatch(args.memory_budget_mb, results_file=args.results_file)
