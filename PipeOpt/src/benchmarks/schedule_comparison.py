import csv
from pathlib import Path
from typing import List, Optional

from src.schedulers.memory_analysis import analyze_activation_memory_units
from src.schedulers.pipeline_simulator import PipelineSimulator


def run_comparison(
    num_stages: int = 4,
    microbatch_counts: Optional[List[int]] = None,
    communication_time: float = 0.0,
    save_csv: Optional[Path] = None,
) -> List[dict]:
    if microbatch_counts is None:
        microbatch_counts = [1, 2, 4, 8, 16, 32]

    print("\n========== PIPEOPT SCHEDULE COMPARISON ==========")
    print(f"Pipeline stages: {num_stages} | Communication delay: {communication_time}")
    print("Schedules: GPipe vs 1F1B vs Interleaved 1F1B (v=2)")
    print("-" * 108)
    print(
        f"{'Microbatches':>12} | {'Schedule':>22} | {'Makespan':>10} | "
        f"{'Utilization':>12} | {'Norm Peak Acts':>16} | {'Throughput':>10} | {'Comm Hops':>9}"
    )
    print("-" * 108)

    rows = []
    for num_microbatches in microbatch_counts:
        for schedule_name in ["GPipe", "1F1B", "Interleaved 1F1B (v=2)"]:
            sim = PipelineSimulator(
                num_stages=num_stages,
                num_microbatches=num_microbatches,
                communication_time=communication_time,
            )
            if schedule_name == "GPipe":
                results = sim.run_gpipe()
            elif schedule_name == "1F1B":
                results = sim.run_1f1b()
            else:
                results = sim.run_interleaved_1f1b(num_chunks=2)

            units = analyze_activation_memory_units(results, num_stages)
            total_units = sum(units.values())
            throughput = results["throughput"]

            row = {
                "stages": num_stages,
                "microbatches": num_microbatches,
                "communication_time": communication_time,
                "schedule": schedule_name,
                "makespan": round(results["makespan"], 4),
                "utilization_percent": round(results["utilization_percent"], 4),
                "idle_time": round(results["idle_time"], 4),
                "norm_peak_activations_sum": round(total_units, 4),
                "throughput": round(throughput, 4),
                "communication_events": results["communication_events"],
                "valid": sim.validate_schedule(),
            }
            rows.append(row)

            print(
                f"{num_microbatches:>12} | {schedule_name:>22} | {results['makespan']:>10.2f} | "
                f"{results['utilization_percent']:>11.2f}% | {total_units:>16.2f} | "
                f"{throughput:>10.4f} | {results['communication_events']:>9}"
            )
        print("-" * 108)

    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        with save_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


if __name__ == "__main__":
    run_comparison(save_csv=Path("results/experiments/schedule_comparison_v2.csv"))
