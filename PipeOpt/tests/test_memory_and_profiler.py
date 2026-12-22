import pytest
import torch

from src.benchmarks.gpu_microbatch_benchmark import MLP
from src.schedulers.memory_analysis import (
    analyze_activation_memory,
    analyze_activation_memory_units,
    track_activation_timeline,
)
from src.schedulers.memory_estimator import (
    estimate_mlp_activation_mb,
    estimate_stage_memory_breakdown,
    estimate_static_training_memory_mb,
)
from src.schedulers.memory_profiler import profile_model_memory
from src.schedulers.pipeline_simulator import PipelineSimulator


def test_activation_tracking_gpipe_vs_1f1b():
    sim = PipelineSimulator(num_stages=4, num_microbatches=8)
    gp = sim.run_gpipe()
    f1 = sim.run_1f1b()

    gp_peaks = analyze_activation_memory(gp, 4, verbose=False)
    f1_peaks = analyze_activation_memory(f1, 4, verbose=False)
    assert list(gp_peaks.values()) == [8, 8, 8, 8]
    assert list(f1_peaks.values()) == [4, 3, 2, 1]


def test_normalized_activation_units_interleaved():
    sim = PipelineSimulator(num_stages=4, num_microbatches=8)
    il2 = sim.run_interleaved_1f1b(num_chunks=2)
    raw = analyze_activation_memory(il2, 4, verbose=False)
    norm = analyze_activation_memory_units(il2, 4)
    for s in range(4):
        assert norm[s] == pytest.approx(raw[s] / 2.0)


def test_activation_timeline_starts_and_ends_at_zero():
    sim = PipelineSimulator(num_stages=4, num_microbatches=4)
    res = sim.run_1f1b()
    tl = track_activation_timeline(res, 4)
    for s in range(4):
        assert tl[s][0][1] == 0
        assert tl[s][-1][1] == 0


def test_static_memory_breakdown_adam_vs_sgd():
    n_params = 1_000_000
    adam = estimate_static_training_memory_mb(n_params, bytes_per_param=4, optimizer="adam")
    sgd = estimate_static_training_memory_mb(n_params, bytes_per_param=4, optimizer="sgd")
    assert adam["optimizer_state_mb"] == pytest.approx(2 * adam["parameter_mb"])
    assert sgd["optimizer_state_mb"] == pytest.approx(0.0)
    assert adam["gradient_mb"] == pytest.approx(adam["parameter_mb"])


def test_stage_memory_breakdown_components_sum():
    sim = PipelineSimulator(num_stages=4, num_microbatches=8)
    res = sim.run_1f1b()
    bd = estimate_stage_memory_breakdown(
        res,
        num_stages=4,
        activation_mb_per_microbatch=16.0,
        num_parameters=1_000_000,
        optimizer="adam",
    )
    total = (
        bd.parameter_mb
        + bd.gradient_mb
        + bd.optimizer_state_mb
        + bd.activation_mb
        + bd.temp_buffer_mb
    )
    assert bd.total_modeled_mb == pytest.approx(total)


def test_mlp_activation_scales_linearly_with_batch():
    a32 = estimate_mlp_activation_mb(32)
    a64 = estimate_mlp_activation_mb(64)
    assert a64 == pytest.approx(2 * a32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_memory_profiler_measures_allocated_and_reserved():
    row = profile_model_memory(
        model_fn=MLP,
        input_shape=(512,),
        microbatch_size=32,
        effective_batch_size=128,
    )
    assert row["measured_peak_allocated_mb"] > 0
    assert row["measured_peak_reserved_mb"] >= row["measured_peak_allocated_mb"]
    assert row["measured_param_mb"] > 0
    assert row["measured_grad_mb"] == pytest.approx(row["measured_param_mb"], rel=1e-2)
    assert row["measured_opt_mb"] == pytest.approx(2 * row["measured_param_mb"], rel=1e-2)
