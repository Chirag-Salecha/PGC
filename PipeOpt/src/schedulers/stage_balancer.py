"""
Pipeline stage-balancing analyzer and simulated workload redistributor.

IMPORTANT:
  Redistribution performed here operates on simulated per-stage compute costs
  or layer-cost arrays. It does NOT automatically slice or re-partition an
  arbitrary PyTorch `nn.Module` across physical GPUs.
"""

from statistics import mean, pvariance
from typing import Dict, List, Optional, Tuple

from src.schedulers.pipeline_simulator import PipelineSimulator


def analyze_stage_balance(
    forward_times: List[float],
    backward_times: Optional[List[float]] = None,
) -> Dict:
    """Compute bottleneck stage, imbalance ratio, skew, and variance metrics."""
    if not forward_times:
        raise ValueError("forward_times cannot be empty")
    if any(t <= 0 for t in forward_times):
        raise ValueError("All forward_times must be positive")

    if backward_times is None:
        backward_times = list(forward_times)
    if len(backward_times) != len(forward_times):
        raise ValueError("backward_times must match length of forward_times")
    if any(t <= 0 for t in backward_times):
        raise ValueError("All backward_times must be positive")

    stage_totals = [f + b for f, b in zip(forward_times, backward_times)]
    total_work = sum(stage_totals)
    avg_work = mean(stage_totals)
    max_work = max(stage_totals)
    min_work = min(stage_totals)
    slowest_stage = stage_totals.index(max_work)
    fastest_stage = stage_totals.index(min_work)
    imbalance_ratio = max_work / avg_work if avg_work > 0 else 1.0
    max_min_ratio = max_work / min_work if min_work > 0 else 1.0
    variance = pvariance(stage_totals) if len(stage_totals) > 1 else 0.0

    return {
        "num_stages": len(stage_totals),
        "stage_totals": stage_totals,
        "total_work": total_work,
        "mean_stage_work": avg_work,
        "max_stage_work": max_work,
        "min_stage_work": min_work,
        "slowest_stage": slowest_stage,
        "fastest_stage": fastest_stage,
        "imbalance_ratio": imbalance_ratio,
        "max_min_ratio": max_min_ratio,
        "variance": variance,
        "is_balanced": imbalance_ratio <= 1.05,
        "theoretical_max_throughput": 1.0 / max_work if max_work > 0 else 0.0,
        "note": "Simulated stage-cost analysis (not automatic PyTorch layer slicing).",
    }


def redistribute_workload_equal(
    forward_times: List[float],
    backward_times: Optional[List[float]] = None,
) -> Tuple[List[float], List[float]]:
    """
    Idealized continuous workload redistribution keeping total forward and
    total backward compute times strictly identical across stages.
    """
    if backward_times is None:
        backward_times = list(forward_times)
    p = len(forward_times)
    total_f = sum(forward_times)
    total_b = sum(backward_times)
    return [total_f / p] * p, [total_b / p] * p


def partition_layer_costs_contiguous(
    layer_costs: List[float],
    num_stages: int,
) -> Dict:
    """
    Exact DP contiguous partitioning of sequential layer costs into `num_stages`
    stages to minimize the maximum stage cost (the pipeline bottleneck).
    Preserves sequential layer order as required by pipeline parallelism.
    """
    n = len(layer_costs)
    if num_stages < 1 or num_stages > n:
        raise ValueError("num_stages must be between 1 and len(layer_costs)")
    if any(c <= 0 for c in layer_costs):
        raise ValueError("All layer costs must be positive")

    prefix = [0.0] * (n + 1)
    for i, c in enumerate(layer_costs):
        prefix[i + 1] = prefix[i] + c

    # dp[k][i] = min bottleneck cost partitioning first i layers into k stages.
    INF = float("inf")
    dp = [[INF] * (n + 1) for _ in range(num_stages + 1)]
    split = [[0] * (n + 1) for _ in range(num_stages + 1)]

    for i in range(1, n + 1):
        dp[1][i] = prefix[i]

    for k in range(2, num_stages + 1):
        for i in range(k, n + 1):
            for j in range(k - 1, i):
                cost = max(dp[k - 1][j], prefix[i] - prefix[j])
                if cost < dp[k][i]:
                    dp[k][i] = cost
                    split[k][i] = j

    # Reconstruct partition slices.
    partitions = []
    stage_sums = []
    idx = n
    for k in range(num_stages, 0, -1):
        prev = split[k][idx] if k > 1 else 0
        partitions.append(list(range(prev, idx)))
        stage_sums.append(prefix[idx] - prefix[prev])
        idx = prev

    partitions.reverse()
    stage_sums.reverse()

    return {
        "partitions": partitions,
        "stage_costs": stage_sums,
        "bottleneck_cost": dp[num_stages][n],
        "analysis": analyze_stage_balance(stage_sums, stage_sums),
        "mode": "simulated_contiguous_layer_cost_dp",
    }


def compare_balanced_vs_unbalanced(
    unbalanced_forward: List[float],
    unbalanced_backward: Optional[List[float]] = None,
    num_microbatches: int = 8,
    communication_time: float = 0.0,
    schedule: str = "1F1B",
) -> Dict:
    """
    Fair comparison between an unbalanced pipeline and its equal-total-compute
    redistributed counterpart.
    """
    if unbalanced_backward is None:
        unbalanced_backward = list(unbalanced_forward)
    p = len(unbalanced_forward)
    balanced_forward, balanced_backward = redistribute_workload_equal(
        unbalanced_forward, unbalanced_backward
    )

    def _run(f_times, b_times):
        sim = PipelineSimulator(
            num_stages=p,
            num_microbatches=num_microbatches,
            forward_times=f_times,
            backward_times=b_times,
            communication_time=communication_time,
        )
        key = schedule.lower()
        if key == "gpipe":
            res = sim.run_gpipe()
        elif key == "1f1b":
            res = sim.run_1f1b()
        elif key in ("interleaved", "interleaved_1f1b"):
            res = sim.run_interleaved_1f1b(num_chunks=2)
        else:
            raise ValueError(f"Unsupported schedule: {schedule}")
        return res, sim.validate_schedule()

    unb_res, unb_valid = _run(unbalanced_forward, unbalanced_backward)
    bal_res, bal_valid = _run(balanced_forward, balanced_backward)

    unb_info = analyze_stage_balance(unbalanced_forward, unbalanced_backward)
    bal_info = analyze_stage_balance(balanced_forward, balanced_backward)

    speedup = (
        unb_res["makespan"] / bal_res["makespan"] if bal_res["makespan"] > 0 else 1.0
    )
    makespan_reduction_pct = (
        ((unb_res["makespan"] - bal_res["makespan"]) / unb_res["makespan"]) * 100.0
        if unb_res["makespan"] > 0
        else 0.0
    )

    return {
        "schedule": schedule,
        "num_stages": p,
        "num_microbatches": num_microbatches,
        "communication_time": communication_time,
        "unbalanced": {
            "forward_times": unbalanced_forward,
            "backward_times": unbalanced_backward,
            "makespan": unb_res["makespan"],
            "compute_time": unb_res["compute_time"],
            "utilization_percent": unb_res["utilization_percent"],
            "idle_time": unb_res["idle_time"],
            "imbalance_ratio": unb_info["imbalance_ratio"],
            "slowest_stage": unb_info["slowest_stage"],
            "valid": unb_valid,
        },
        "balanced": {
            "forward_times": balanced_forward,
            "backward_times": balanced_backward,
            "makespan": bal_res["makespan"],
            "compute_time": bal_res["compute_time"],
            "utilization_percent": bal_res["utilization_percent"],
            "idle_time": bal_res["idle_time"],
            "imbalance_ratio": bal_info["imbalance_ratio"],
            "slowest_stage": bal_info["slowest_stage"],
            "valid": bal_valid,
        },
        "speedup": speedup,
        "makespan_reduction_percent": makespan_reduction_pct,
        "utilization_gain_pp": bal_res["utilization_percent"] - unb_res["utilization_percent"],
        "simulation_note": "Simulated equal-compute workload redistribution (not automatic nn.Module partitioning).",
    }


if __name__ == "__main__":
    cmp = compare_balanced_vs_unbalanced(
        unbalanced_forward=[1.0, 1.5, 2.0, 1.0],
        unbalanced_backward=[1.0, 1.5, 2.0, 1.0],
        num_microbatches=8,
        communication_time=0.0,
        schedule="1F1B",
    )
    print("\n===== STAGE BALANCING COMPARISON (SAME TOTAL WORKLOAD) =====")
    print(f"Unbalanced stage times : {cmp['unbalanced']['forward_times']}")
    print(f"Balanced stage times   : {[round(x, 3) for x in cmp['balanced']['forward_times']]}")
    print(f"Slowest stage (unbal)  : Stage {cmp['unbalanced']['slowest_stage']} (ratio={cmp['unbalanced']['imbalance_ratio']:.2f}x)")
    print(f"Unbalanced makespan    : {cmp['unbalanced']['makespan']:.2f} | util={cmp['unbalanced']['utilization_percent']:.2f}% | idle={cmp['unbalanced']['idle_time']:.2f}")
    print(f"Balanced makespan      : {cmp['balanced']['makespan']:.2f} | util={cmp['balanced']['utilization_percent']:.2f}% | idle={cmp['balanced']['idle_time']:.2f}")
    print(f"Speedup                : {cmp['speedup']:.2f}x ({cmp['makespan_reduction_percent']:.1f}% makespan reduction)")
    print(f"Utilization gain       : +{cmp['utilization_gain_pp']:.2f} percentage points")
    print(f"Total compute (both)   : {cmp['unbalanced']['compute_time']:.2f} vs {cmp['balanced']['compute_time']:.2f}")
