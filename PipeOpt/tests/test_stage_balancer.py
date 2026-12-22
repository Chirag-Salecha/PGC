import pytest

from src.schedulers.stage_balancer import (
    analyze_stage_balance,
    compare_balanced_vs_unbalanced,
    partition_layer_costs_contiguous,
    redistribute_workload_equal,
)


def test_detects_bottleneck_and_imbalance():
    info = analyze_stage_balance([1.0, 1.5, 2.0, 1.0])
    assert info["slowest_stage"] == 2
    assert info["fastest_stage"] == 0
    assert info["imbalance_ratio"] == pytest.approx(2.0 / 1.375)
    assert not info["is_balanced"]


def test_balanced_redistribution_preserves_total_work():
    f_in = [1.0, 1.5, 2.0, 1.0]
    b_in = [1.2, 1.8, 2.5, 1.0]
    f_out, b_out = redistribute_workload_equal(f_in, b_in)
    assert sum(f_out) == pytest.approx(sum(f_in))
    assert sum(b_out) == pytest.approx(sum(b_in))
    assert max(f_out) == pytest.approx(min(f_out))


def test_equal_workload_balancing_improves_makespan_and_utilization():
    cmp = compare_balanced_vs_unbalanced(
        [1.0, 1.5, 2.0, 1.0],
        [1.0, 1.5, 2.0, 1.0],
        num_microbatches=8,
        schedule="1F1B",
    )
    assert cmp["unbalanced"]["compute_time"] == pytest.approx(cmp["balanced"]["compute_time"])
    assert cmp["balanced"]["makespan"] < cmp["unbalanced"]["makespan"]
    assert cmp["balanced"]["utilization_percent"] > cmp["unbalanced"]["utilization_percent"]
    assert cmp["speedup"] > 1.0
    assert cmp["unbalanced"]["valid"] and cmp["balanced"]["valid"]


def test_dp_contiguous_layer_partitioning():
    layer_costs = [1.0, 1.0, 2.0, 4.0, 2.0, 1.0, 1.0]
    res = partition_layer_costs_contiguous(layer_costs, num_stages=3)
    assert len(res["partitions"]) == 3
    # Every layer covered exactly once in order.
    flat = [i for part in res["partitions"] for i in part]
    assert flat == list(range(len(layer_costs)))
    assert sum(res["stage_costs"]) == pytest.approx(sum(layer_costs))
    assert res["bottleneck_cost"] == pytest.approx(4.0)
