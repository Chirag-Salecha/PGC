"""
Analytical memory estimator for pipeline-parallel deep learning training.

Separates:
  1. Activation memory (schedule-dependent, modeled from peak retained activations)
  2. Parameter memory
  3. Gradient memory
  4. Optimizer state memory (Adam/AdamW: 2 states, SGD+momentum: 1 state, SGD: 0)
  5. Temporary tensor / workspace buffer estimate

All outputs here are ANALYTICAL ESTIMATES, never physical GPU measurements.
For real PyTorch CUDA memory profiling, use `src.schedulers.memory_profiler`.
"""

from dataclasses import dataclass, asdict
from typing import Dict

from src.schedulers.memory_analysis import (
    analyze_activation_memory,
    analyze_activation_memory_units,
)

BYTES_PER_MB = 1024 ** 2

OPTIMIZER_STATE_MULTIPLIERS = {
    "sgd": 0,
    "sgd_momentum": 1,
    "adam": 2,
    "adamw": 2,
}


@dataclass
class MemoryBreakdown:
    parameter_mb: float
    gradient_mb: float
    optimizer_state_mb: float
    activation_mb: float
    temp_buffer_mb: float
    total_modeled_mb: float
    peak_activations_per_stage: Dict[int, float]
    optimizer: str
    bytes_per_param: int
    notes: str = "Analytical estimate (excludes CUDA context and caching allocator fragmentation)"

    def to_dict(self) -> Dict:
        return asdict(self)


def estimate_static_training_memory_mb(
    num_parameters: int,
    bytes_per_param: int = 4,
    optimizer: str = "adam",
    include_gradients: bool = True,
) -> Dict[str, float]:
    """Estimate static (microbatch-independent) parameter, gradient, and optimizer memory."""
    if num_parameters < 0:
        raise ValueError("num_parameters cannot be negative")
    if bytes_per_param <= 0:
        raise ValueError("bytes_per_param must be positive")
    opt_key = optimizer.lower()
    if opt_key not in OPTIMIZER_STATE_MULTIPLIERS:
        raise ValueError(
            f"Unsupported optimizer '{optimizer}'. Choose from {list(OPTIMIZER_STATE_MULTIPLIERS)}"
        )

    param_mb = (num_parameters * bytes_per_param) / BYTES_PER_MB
    grad_mb = param_mb if include_gradients else 0.0
    # Adam/AdamW keeps 2 fp32 moment buffers (m, v) per parameter in standard PyTorch.
    state_mult = OPTIMIZER_STATE_MULTIPLIERS[opt_key]
    opt_mb = (num_parameters * state_mult * max(bytes_per_param, 4)) / BYTES_PER_MB

    return {
        "parameter_mb": param_mb,
        "gradient_mb": grad_mb,
        "optimizer_state_mb": opt_mb,
        "static_total_mb": param_mb + grad_mb + opt_mb,
    }


def estimate_mlp_activation_mb(
    batch_size: int,
    hidden_sizes=(1024, 1024),
    num_classes: int = 10,
    input_size: int = 512,
    bytes_per_elem: int = 4,
) -> float:
    """
    Analytical forward-saved tensor estimate for a Linear+ReLU MLP (fp32 default).
    Saves linear inputs (and ReLU masks/outputs) for backward pass:
      layer 0 Linear input:  B * input_size
      layer 0 ReLU output:   B * h0
      layer 1 Linear input:  B * h0
      layer 1 ReLU output:   B * h1
      output logits:         B * num_classes
    Note: Exact PyTorch autograd tensor sharing varies by op fusion and ReLU inplace flags.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    elems = batch_size * input_size
    for h in hidden_sizes:
        # Both Linear input (for next layer) / ReLU mask + saved activation tensor
        elems += batch_size * h * 2
    elems += batch_size * num_classes
    return (elems * bytes_per_elem) / BYTES_PER_MB


def estimate_stage_memory_breakdown(
    results: Dict,
    num_stages: int,
    activation_mb_per_microbatch: float,
    num_parameters: int = 0,
    bytes_per_param: int = 4,
    optimizer: str = "adam",
    temp_buffer_fraction: float = 0.10,
) -> MemoryBreakdown:
    """
    Estimate total modeled peak memory on the most memory-constrained pipeline stage.
    Parameters, gradients, and optimizer states are assumed evenly sharded across stages.
    """
    if activation_mb_per_microbatch < 0:
        raise ValueError("activation_mb_per_microbatch cannot be negative")
    if temp_buffer_fraction < 0:
        raise ValueError("temp_buffer_fraction cannot be negative")

    per_stage_units = analyze_activation_memory_units(results, num_stages)
    max_stage_units = max(per_stage_units.values(), default=0.0)
    activation_mb = max_stage_units * activation_mb_per_microbatch

    params_per_stage = num_parameters // num_stages if num_stages > 0 else num_parameters
    static = estimate_static_training_memory_mb(
        num_parameters=params_per_stage,
        bytes_per_param=bytes_per_param,
        optimizer=optimizer,
    )

    temp_mb = (activation_mb + static["gradient_mb"]) * temp_buffer_fraction
    total_mb = static["static_total_mb"] + activation_mb + temp_mb

    return MemoryBreakdown(
        parameter_mb=static["parameter_mb"],
        gradient_mb=static["gradient_mb"],
        optimizer_state_mb=static["optimizer_state_mb"],
        activation_mb=activation_mb,
        temp_buffer_mb=temp_mb,
        total_modeled_mb=total_mb,
        peak_activations_per_stage=per_stage_units,
        optimizer=optimizer.lower(),
        bytes_per_param=bytes_per_param,
    )


def estimate_memory(results: Dict, num_stages: int, activation_mb: float, verbose: bool = True) -> Dict[int, float]:
    """Backward-compatible per-stage activation memory estimator (in MB)."""
    num_chunks = max(1, int(results.get("num_chunks", 1)))
    raw_peaks = analyze_activation_memory(results, num_stages, verbose=False)
    norm_peaks = {s: c / num_chunks for s, c in raw_peaks.items()}
    stage_mb = {s: u * activation_mb for s, u in norm_peaks.items()}

    if verbose:
        print("\n===== MEMORY ESTIMATION (MODELED) =====")
        for stage in range(num_stages):
            print(
                f"Stage {stage}: {raw_peaks[stage]} chunk(s) "
                f"({norm_peaks[stage]:.2f} stage-equiv.) | {stage_mb[stage]:.2f} MB"
            )
    return stage_mb


if __name__ == "__main__":
    from src.schedulers.pipeline_simulator import PipelineSimulator

    sim = PipelineSimulator(num_stages=4, num_microbatches=8)
    activation_mb = 16.0

    for label, res in [
        ("GPipe", sim.run_gpipe()),
        ("1F1B", sim.run_1f1b()),
        ("Interleaved 1F1B (v=2)", sim.run_interleaved_1f1b(num_chunks=2)),
    ]:
        print(f"\n--- {label} (valid={sim.validate_schedule()}) ---")
        estimate_memory(res, 4, activation_mb)
