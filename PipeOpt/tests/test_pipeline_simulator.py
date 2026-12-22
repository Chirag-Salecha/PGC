import pytest

from src.schedulers.pipeline_simulator import (
    PipelineSimulator,
    Task,
    estimate_communication_time_ms,
)


@pytest.mark.parametrize("stages", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("microbatches", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("schedule", ["GPipe", "1F1B", "Interleaved-2"])
def test_multiple_configurations(stages, microbatches, schedule):
    sim = PipelineSimulator(
        num_stages=stages,
        num_microbatches=microbatches,
        forward_times=[1.0 + 0.2 * i for i in range(stages)],
        backward_times=[1.0 + 0.2 * i for i in range(stages)],
        communication_time=0.1,
    )
    if schedule == "GPipe":
        result = sim.run_gpipe()
        expected_tasks = 2 * stages * microbatches
    elif schedule == "1F1B":
        result = sim.run_1f1b()
        expected_tasks = 2 * stages * microbatches
    else:
        result = sim.run_interleaved_1f1b(num_chunks=2)
        expected_tasks = 2 * stages * 2 * microbatches

    assert len(result["tasks"]) == expected_tasks
    detail = sim.validate_schedule_detailed()
    assert detail.is_valid, f"Errors: {detail.errors}"


def test_interleaved_reduces_bubble_with_zero_comm():
    sim = PipelineSimulator(num_stages=4, num_microbatches=8, communication_time=0.0)
    gpipe = sim.run_gpipe()
    onef1b = sim.run_1f1b()
    il2 = sim.run_interleaved_1f1b(num_chunks=2)
    il4 = sim.run_interleaved_1f1b(num_chunks=4)

    # Identical total compute across all schedules.
    assert gpipe["compute_time"] == pytest.approx(onef1b["compute_time"])
    assert gpipe["compute_time"] == pytest.approx(il2["compute_time"])
    assert gpipe["compute_time"] == pytest.approx(il4["compute_time"])

    # Textbook Megatron-LM bubble reduction: 24 -> 12 -> 6.
    assert gpipe["idle_time"] == pytest.approx(24.0)
    assert onef1b["idle_time"] == pytest.approx(24.0)
    assert il2["idle_time"] == pytest.approx(12.0)
    assert il4["idle_time"] == pytest.approx(6.0)
    assert il2["makespan"] < onef1b["makespan"]
    assert il4["makespan"] < il2["makespan"]
    assert il4["utilization_percent"] > il2["utilization_percent"] > onef1b["utilization_percent"]


def test_interleaved_communication_tradeoff():
    sim_high = PipelineSimulator(num_stages=4, num_microbatches=8, communication_time=0.5)
    gpipe = sim_high.run_gpipe()
    il4 = sim_high.run_interleaved_1f1b(num_chunks=4)
    assert il4["communication_events"] > gpipe["communication_events"]
    assert il4["makespan"] > gpipe["makespan"]


def test_interleaved_v1_matches_1f1b():
    sim = PipelineSimulator(num_stages=4, num_microbatches=8, communication_time=0.1)
    r1 = sim.run_1f1b()
    r2 = sim.run_interleaved_1f1b(num_chunks=1)
    assert r1["makespan"] == pytest.approx(r2["makespan"])
    assert r1["utilization_percent"] == pytest.approx(r2["utilization_percent"])


def test_detects_corrupted_dependency():
    sim = PipelineSimulator(num_stages=4, num_microbatches=8, communication_time=0.1)
    sim.run_1f1b()
    assert sim.validate_schedule()
    task = next(t for t in sim.tasks if t.stage == 1 and t.direction == "forward")
    task.start = 0.0
    detail = sim.validate_schedule_detailed()
    assert not detail.is_valid
    assert len(detail.errors) >= 1


def test_detects_missing_task():
    sim = PipelineSimulator(num_stages=2, num_microbatches=2)
    sim.run_gpipe()
    sim.tasks.pop()
    detail = sim.validate_schedule_detailed()
    assert not detail.is_valid
    assert any("Missing" in e for e in detail.errors)


def test_detects_duplicate_task():
    sim = PipelineSimulator(num_stages=2, num_microbatches=2)
    sim.run_gpipe()
    dup = sim.tasks[0]
    sim.tasks.append(Task(dup.microbatch, dup.stage, dup.direction, dup.start, dup.end))
    detail = sim.validate_schedule_detailed()
    assert not detail.is_valid
    assert any("Duplicate" in e for e in detail.errors)


def test_detects_stage_overlap():
    sim = PipelineSimulator(num_stages=2, num_microbatches=2)
    sim.run_gpipe()
    t0 = [t for t in sim.tasks if t.stage == 0 and t.direction == "forward"]
    t0[1].start = t0[0].start + 0.1
    t0[1].end = t0[0].end + 0.5
    detail = sim.validate_schedule_detailed()
    assert not detail.is_valid
    assert any("Overlap" in e for e in detail.errors)


def test_invalid_configurations_raise():
    with pytest.raises(ValueError):
        PipelineSimulator(0, 4)
    with pytest.raises(ValueError):
        PipelineSimulator(4, 0)
    with pytest.raises(ValueError):
        PipelineSimulator(4, 4, communication_time=-0.1)
    with pytest.raises(ValueError):
        PipelineSimulator(4, 4, forward_times=[1.0, 2.0])
    with pytest.raises(ValueError):
        PipelineSimulator(4, 4, backward_times=[1.0, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        PipelineSimulator(4, 4).run_interleaved_1f1b(num_chunks=0)


def test_deadlock_detection_on_invalid_manual_sequence():
    sim = PipelineSimulator(num_stages=2, num_microbatches=2)
    # Impossible order: stage 0 waits for stage 1 backward before doing its own forward.
    bad_seq = [
        [(0, 0, "backward"), (0, 0, "forward"), (1, 0, "forward"), (1, 0, "backward")],
        [(0, 1, "forward"), (0, 1, "backward"), (1, 1, "forward"), (1, 1, "backward")],
    ]
    with pytest.raises(RuntimeError, match="deadlock"):
        sim._execute_schedule(bad_seq, "Broken", num_chunks=1, strict_order=True)


def test_communication_latency_model():
    t0 = estimate_communication_time_ms(0, bandwidth_gbps=16.0, latency_ms=0.05)
    t1 = estimate_communication_time_ms(16_000_000, bandwidth_gbps=16.0, latency_ms=0.05)
    assert t0 == pytest.approx(0.05)
    assert t1 == pytest.approx(1.05)
    with pytest.raises(ValueError):
        estimate_communication_time_ms(-1)
