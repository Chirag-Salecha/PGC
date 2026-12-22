import pytest

from src.schedulers.microbatch_optimizer import (
    optimize_microbatches,
    optimize_microbatches_detailed,
)


def test_all_candidates_feasible():
    report = optimize_microbatches_detailed(
        num_stages=4,
        activation_mb=16.0,
        memory_budget_mb=200.0,
        candidates=[1, 2, 4, 8, 16, 32],
        schedule="1F1B",
    )
    assert report["feasible_count"] == 6
    assert report["rejected_count"] == 0
    assert report["selected"] is not None
    assert report["selected"]["microbatches"] == 32


def test_single_candidate_feasible():
    # Under GPipe, M=1 -> 16 MB, M=2 -> 32 MB, ...
    report = optimize_microbatches_detailed(
        num_stages=4,
        activation_mb=16.0,
        memory_budget_mb=20.0,
        candidates=[1, 2, 4, 8],
        schedule="GPipe",
    )
    assert report["feasible_count"] == 1
    assert report["selected"]["microbatches"] == 1
    assert report["rejected_count"] == 3


def test_no_candidate_feasible_returns_none():
    report = optimize_microbatches_detailed(
        num_stages=4,
        activation_mb=16.0,
        memory_budget_mb=8.0,
        candidates=[1, 2, 4, 8],
        schedule="GPipe",
    )
    assert report["feasible_count"] == 0
    assert report["selected"] is None
    assert "No feasible configuration" in report["explanation"]
    assert optimize_microbatches(memory_budget_mb=8.0, schedule="GPipe", verbose=False) is None


def test_budget_enforcement_invariant():
    for budget in [16.0, 32.0, 48.0, 64.0, 96.0]:
        for sched in ["GPipe", "1F1B", "Interleaved 1F1B"]:
            rep = optimize_microbatches_detailed(
                num_stages=4,
                activation_mb=16.0,
                memory_budget_mb=budget,
                candidates=[1, 2, 4, 8, 16],
                schedule=sched,
            )
            if rep["selected"] is not None:
                assert rep["selected"]["memory"] <= budget + 1e-9
            for row in rep["candidates"]:
                if not row["feasible"]:
                    assert row["memory"] > budget - 1e-9
                    assert row["rejection_reason"] != ""


def test_invalid_optimizer_inputs():
    with pytest.raises(ValueError):
        optimize_microbatches_detailed(memory_budget_mb=0)
    with pytest.raises(ValueError):
        optimize_microbatches_detailed(memory_budget_mb=-10)
    with pytest.raises(ValueError):
        optimize_microbatches_detailed(activation_mb=0)
    with pytest.raises(ValueError):
        optimize_microbatches_detailed(candidates=[])
    with pytest.raises(ValueError):
        optimize_microbatches_detailed(candidates=[2, 0, 4])
    with pytest.raises(ValueError):
        optimize_microbatches_detailed(schedule="UnknownSchedule")
