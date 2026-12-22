"""
Adaptive microbatch optimizer for pipeline scheduling.

Formulation:
    Maximize   throughput = M / makespan
    Subject to estimated_peak_stage_memory <= memory_budget_mb

Reuses `analyze_activation_memory_units` (no duplicated tracking logic).
Supports GPipe, 1F1B, and Interleaved 1F1B schedules.
"""

from typing import Dict, List, Optional

from src.schedulers.memory_analysis import (
    analyze_activation_memory,
    analyze_activation_memory_units,
)
from src.schedulers.pipeline_simulator import PipelineSimulator
from src.schedulers.stage_balancer import analyze_stage_balance


def estimate_peak_activations(results: Dict, num_stages: int) -> int:
    """Backward-compatible wrapper returning max raw peak activations across stages."""
    peaks = analyze_activation_memory(results, num_stages, verbose=False)
    return max(peaks.values(), default=0)


def _run_schedule(
    sim: PipelineSimulator,
    schedule: str,
    num_chunks: int,
) -> Dict:
    key = schedule.lower()
    if key == "gpipe":
        return sim.run_gpipe()
    if key == "1f1b":
        return sim.run_1f1b()
    if key in ("interleaved", "interleaved_1f1b", "interleaved 1f1b"):
        return sim.run_interleaved_1f1b(num_chunks=num_chunks)
    raise ValueError(
        f"Unsupported schedule '{schedule}'. Use 'GPipe', '1F1B', or 'Interleaved 1F1B'."
    )


def optimize_microbatches_detailed(
    num_stages: int = 4,
    activation_mb: float = 16.0,
    memory_budget_mb: float = 96.0,
    candidates: Optional[List[int]] = None,
    forward_times: Optional[List[float]] = None,
    backward_times: Optional[List[float]] = None,
    communication_time: float = 0.0,
    schedule: str = "1F1B",
    num_chunks: int = 2,
    static_memory_mb: float = 0.0,
    baseline_microbatches: Optional[int] = None,
) -> Dict:
    """
    Evaluate candidate microbatch counts, reject over-budget configurations,
    rank feasible configurations by throughput (tie-break: utilization, then lower memory),
    and return a structured optimization report with selection explanation.
    """
    if candidates is None:
        candidates = [1, 2, 4, 8, 16, 32]

    if not candidates:
        raise ValueError("candidates cannot be empty")
    if any(not isinstance(c, int) or isinstance(c, bool) or c < 1 for c in candidates):
        raise ValueError("All candidate microbatch counts must be positive integers")

    # Preserve sorted unique order to prevent duplicate evaluation.
    unique_candidates = sorted(set(candidates))

    if not isinstance(num_stages, int) or isinstance(num_stages, bool) or num_stages < 1:
        raise ValueError("num_stages must be a positive integer")
    if activation_mb <= 0 or memory_budget_mb <= 0:
        raise ValueError("Memory values must be positive")
    if static_memory_mb < 0:
        raise ValueError("static_memory_mb cannot be negative")
    if communication_time < 0:
        raise ValueError("Communication time cannot be negative")

    if forward_times is None:
        forward_times = [1.0] * num_stages
    if backward_times is None:
        backward_times = [1.0] * num_stages
    if len(forward_times) != num_stages:
        raise ValueError("forward_times must match num_stages")
    if len(backward_times) != num_stages:
        raise ValueError("backward_times must match num_stages")

    balance_info = analyze_stage_balance(forward_times, backward_times)
    rows: List[Dict] = []

    for microbatches in unique_candidates:
        sim = PipelineSimulator(
            num_stages=num_stages,
            num_microbatches=microbatches,
            forward_times=forward_times,
            backward_times=backward_times,
            communication_time=communication_time,
        )
        result = _run_schedule(sim, schedule, num_chunks)
        norm_peaks = analyze_activation_memory_units(result, num_stages)
        raw_peaks = analyze_activation_memory(result, num_stages, verbose=False)

        max_stage_units = max(norm_peaks.values(), default=0.0)
        activation_mem_mb = max_stage_units * activation_mb
        estimated_memory = static_memory_mb + activation_mem_mb
        makespan = result["makespan"]
        throughput = microbatches / makespan if makespan > 0 else 0.0
        comm_overhead_share = (
            (result["communication_events"] * communication_time)
            / (makespan * num_stages)
            if makespan > 0 and num_stages > 0
            else 0.0
        )
        feasible = estimated_memory <= memory_budget_mb + 1e-9

        rows.append({
            "microbatches": microbatches,
            "schedule": result["schedule"],
            "makespan": makespan,
            "memory": estimated_memory,
            "activation_memory": activation_mem_mb,
            "static_memory": static_memory_mb,
            "headroom_mb": memory_budget_mb - estimated_memory,
            "peak_stage_raw_activations": max(raw_peaks.values(), default=0),
            "peak_stage_units": max_stage_units,
            "throughput": throughput,
            "utilization": result["utilization_percent"],
            "idle_time": result["idle_time"],
            "communication_events": result["communication_events"],
            "comm_overhead_proxy": comm_overhead_share,
            "imbalance_ratio": balance_info["imbalance_ratio"],
            "valid_schedule": sim.validate_schedule(),
            "feasible": feasible,
            "rejection_reason": (
                ""
                if feasible
                else f"Peak stage memory {estimated_memory:.2f} MB exceeds budget {memory_budget_mb:.2f} MB"
            ),
        })

    feasible_rows = [r for r in rows if r["feasible"]]
    rejected_rows = [r for r in rows if not r["feasible"]]

    # Rank feasible configurations: highest throughput, then highest utilization, then lowest memory.
    ranked_feasible = sorted(
        feasible_rows,
        key=lambda r: (r["throughput"], r["utilization"], -r["memory"]),
        reverse=True,
    )
    for rank, row in enumerate(ranked_feasible, start=1):
        row["rank"] = rank
    for row in rejected_rows:
        row["rank"] = None

    selected = ranked_feasible[0] if ranked_feasible else None

    # Baseline comparison (default: smallest candidate evaluated).
    if baseline_microbatches is not None:
        baseline = next(
            (r for r in rows if r["microbatches"] == baseline_microbatches),
            rows[0],
        )
    else:
        baseline = rows[0]

    comparison = None
    if selected is not None:
        speedup_vs_baseline = (
            selected["throughput"] / baseline["throughput"]
            if baseline["throughput"] > 0
            else 1.0
        )
        comparison = {
            "baseline_microbatches": baseline["microbatches"],
            "baseline_throughput": baseline["throughput"],
            "baseline_memory_mb": baseline["memory"],
            "selected_microbatches": selected["microbatches"],
            "selected_throughput": selected["throughput"],
            "selected_memory_mb": selected["memory"],
            "throughput_speedup": speedup_vs_baseline,
            "memory_delta_mb": selected["memory"] - baseline["memory"],
        }

        explanation = (
            f"Selected M={selected['microbatches']} under {selected['schedule']} "
            f"(throughput={selected['throughput']:.4f} mb/unit, "
            f"util={selected['utilization']:.2f}%, "
            f"peak stage memory={selected['memory']:.2f}/{memory_budget_mb:.2f} MB, "
            f"headroom={selected['headroom_mb']:.2f} MB). "
            f"Accepted {len(feasible_rows)}/{len(rows)} candidate(s); "
            f"rejected {len(rejected_rows)} over-budget candidate(s). "
            f"Throughput vs baseline (M={baseline['microbatches']}): {speedup_vs_baseline:.2f}x."
        )
        if not balance_info["is_balanced"]:
            explanation += (
                f" Note: stage imbalance ratio is {balance_info['imbalance_ratio']:.2f}x "
                f"(bottleneck: Stage {balance_info['slowest_stage']}), which limits peak utilization."
            )
    else:
        min_mem = min(r["memory"] for r in rows)
        explanation = (
            f"No feasible configuration found within {memory_budget_mb:.2f} MB budget. "
            f"Minimum required modeled stage memory is {min_mem:.2f} MB (M={rows[0]['microbatches']}). "
            f"Increase the memory budget or reduce activation/model size."
        )

    return {
        "schedule": rows[0]["schedule"] if rows else schedule,
        "num_stages": num_stages,
        "activation_mb": activation_mb,
        "static_memory_mb": static_memory_mb,
        "memory_budget_mb": memory_budget_mb,
        "communication_time": communication_time,
        "stage_balance": balance_info,
        "candidates": rows,
        "feasible_count": len(feasible_rows),
        "rejected_count": len(rejected_rows),
        "ranked_feasible": ranked_feasible,
        "selected": selected,
        "baseline_comparison": comparison,
        "explanation": explanation,
    }


def optimize_microbatches(
    num_stages: int = 4,
    activation_mb: float = 16.0,
    memory_budget_mb: float = 96.0,
    candidates: Optional[List[int]] = None,
    forward_times: Optional[List[float]] = None,
    backward_times: Optional[List[float]] = None,
    communication_time: float = 0.0,
    schedule: str = "1F1B",
    num_chunks: int = 2,
    verbose: bool = True,
) -> Optional[Dict]:
    """
    Backward-compatible optimizer entry point returning the best feasible row
    dictionary (or None if no candidate fits the budget).
    """
    report = optimize_microbatches_detailed(
        num_stages=num_stages,
        activation_mb=activation_mb,
        memory_budget_mb=memory_budget_mb,
        candidates=candidates,
        forward_times=forward_times,
        backward_times=backward_times,
        communication_time=communication_time,
        schedule=schedule,
        num_chunks=num_chunks,
    )

    if verbose:
        print("\n===== PIPEOPT ADAPTIVE MICROBATCH OPTIMIZER =====")
        print(f"Schedule: {report['schedule']} | Stages: {num_stages} | Activation size: {activation_mb} MB")
        print(f"Per-stage memory budget: {memory_budget_mb} MB | Comm cost: {communication_time}")
        print(f"Forward stage times: {forward_times or [1.0] * num_stages}")
        print(f"Backward stage times: {backward_times or [1.0] * num_stages}")
        print(
            f"Stage imbalance ratio: {report['stage_balance']['imbalance_ratio']:.2f}x "
            f"(slowest: Stage {report['stage_balance']['slowest_stage']})"
        )
        print(
            "\nMicrobatches | Makespan | Peak Memory | "
            "Utilization | Throughput | Status"
        )
        print("-" * 86)

        for row in report["candidates"]:
            status = "FEASIBLE" if row["feasible"] else "REJECTED"
            print(
                f"{row['microbatches']:12} | "
                f"{row['makespan']:8.2f} | "
                f"{row['memory']:10.2f} MB | "
                f"{row['utilization']:10.2f}% | "
                f"{row['throughput']:10.4f} | "
                f"{status}"
            )

        best = report["selected"]
        if best is None:
            print(f"\nNo feasible configuration found. {report['explanation']}")
        else:
            print("\n===== OPTIMAL CONFIGURATION =====")
            print(f"Microbatches: {best['microbatches']}")
            print(f"Makespan: {best['makespan']:.2f}")
            print(f"Estimated memory: {best['memory']:.2f} MB")
            print(f"Utilization: {best['utilization']:.2f}%")
            print(f"Throughput: {best['throughput']:.4f} microbatches/time unit")
            print(f"Rationale: {report['explanation']}")

    return report["selected"]


if __name__ == "__main__":
    optimize_microbatches(
        num_stages=4,
        activation_mb=16,
        memory_budget_mb=96,
        forward_times=[1.0, 1.5, 2.0, 1.0],
        backward_times=[1.0, 1.5, 2.0, 1.0],
        communication_time=0.1,
    )
