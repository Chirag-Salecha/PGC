"""
Real PyTorch CUDA memory profiler comparing analytical memory estimates
against measured `torch.cuda.max_memory_allocated()` and `max_memory_reserved()`.

Clearly separates:
  - Modeled memory (analytical tensor-size formulas)
  - Actual allocated GPU memory (PyTorch tensor allocations)
  - Actual reserved GPU memory (PyTorch CUDA caching allocator footprint)
"""

import csv
import gc
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from src.schedulers.memory_estimator import (
    BYTES_PER_MB,
    estimate_mlp_activation_mb,
    estimate_static_training_memory_mb,
)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _measure_tensor_bytes(tensors) -> int:
    seen = set()
    total = 0
    for t in tensors:
        if t is None:
            continue
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total


def profile_model_memory(
    model_fn,
    input_shape: tuple,
    num_classes: int = 10,
    microbatch_size: int = 32,
    effective_batch_size: int = 128,
    optimizer_name: str = "adam",
    model_name: str = "MLP",
    is_mlp_baseline: bool = True,
    device: Optional[torch.device] = None,
) -> Dict:
    """
    Measure component-level GPU memory on a real CUDA device (or CPU fallback for static stats).
    Uses synchronize + reset_peak_memory_stats + max_memory_allocated + max_memory_reserved.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    model = model_fn().to(device)
    n_params = count_parameters(model)

    if optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    elif optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    criterion = nn.CrossEntropyLoss()

    measured_param_mb = _measure_tensor_bytes(model.parameters()) / BYTES_PER_MB

    x = torch.randn(effective_batch_size, *input_shape, device=device)
    y = torch.randint(0, num_classes, (effective_batch_size,), device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    # Single effective-batch training step with gradient accumulation.
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, effective_batch_size, microbatch_size):
        mx = x[start:start + microbatch_size]
        my = y[start:start + microbatch_size]
        out = model(mx)
        loss = criterion(out, my) * (mx.size(0) / effective_batch_size)
        loss.backward()

    measured_grad_mb = (
        _measure_tensor_bytes(p.grad for p in model.parameters() if p.grad is not None)
        / BYTES_PER_MB
    )
    optimizer.step()

    # Measure optimizer state bytes directly from optimizer.state dict.
    opt_tensors = []
    for state in optimizer.state.values():
        for val in state.values():
            if isinstance(val, torch.Tensor):
                opt_tensors.append(val)
    measured_opt_mb = _measure_tensor_bytes(opt_tensors) / BYTES_PER_MB

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_allocated_mb = torch.cuda.max_memory_allocated(device) / BYTES_PER_MB
        peak_reserved_mb = torch.cuda.max_memory_reserved(device) / BYTES_PER_MB
        end_allocated_mb = torch.cuda.memory_allocated(device) / BYTES_PER_MB
        input_mb = (x.numel() * x.element_size() + y.numel() * y.element_size()) / BYTES_PER_MB
        # Approximate transient activation + temp peak beyond persistent state & inputs.
        estimated_dynamic_peak_mb = max(
            0.0,
            peak_allocated_mb - measured_param_mb - measured_grad_mb - measured_opt_mb - input_mb,
        )
    else:
        peak_allocated_mb = 0.0
        peak_reserved_mb = 0.0
        end_allocated_mb = 0.0
        input_mb = (x.numel() * x.element_size() + y.numel() * y.element_size()) / BYTES_PER_MB
        estimated_dynamic_peak_mb = 0.0

    # Analytical (modeled) comparison.
    static_modeled = estimate_static_training_memory_mb(
        num_parameters=n_params,
        bytes_per_param=4,
        optimizer=optimizer_name,
    )
    if is_mlp_baseline:
        modeled_activation_mb = estimate_mlp_activation_mb(
            batch_size=microbatch_size,
            input_size=input_shape[0],
            hidden_sizes=(1024, 1024),
            num_classes=num_classes,
        )
    else:
        # Rough activation estimate proportional to batch size and input footprint.
        in_elems = 1
        for dim in input_shape:
            in_elems *= dim
        modeled_activation_mb = (microbatch_size * in_elems * 4 * 8) / BYTES_PER_MB

    modeled_temp_mb = (modeled_activation_mb + static_modeled["gradient_mb"]) * 0.10
    modeled_total_mb = (
        static_modeled["static_total_mb"] + input_mb + modeled_activation_mb + modeled_temp_mb
    )

    abs_error_mb = modeled_total_mb - peak_allocated_mb if device.type == "cuda" else 0.0
    rel_error_pct = (
        (abs_error_mb / peak_allocated_mb) * 100.0
        if device.type == "cuda" and peak_allocated_mb > 0
        else 0.0
    )

    result = {
        "model": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "num_parameters": n_params,
        "optimizer": optimizer_name,
        "microbatch_size": microbatch_size,
        "effective_batch_size": effective_batch_size,
        "modeled_param_mb": round(static_modeled["parameter_mb"], 4),
        "modeled_grad_mb": round(static_modeled["gradient_mb"], 4),
        "modeled_opt_mb": round(static_modeled["optimizer_state_mb"], 4),
        "modeled_activation_mb": round(modeled_activation_mb, 4),
        "modeled_temp_mb": round(modeled_temp_mb, 4),
        "modeled_input_mb": round(input_mb, 4),
        "modeled_total_mb": round(modeled_total_mb, 4),
        "measured_param_mb": round(measured_param_mb, 4),
        "measured_grad_mb": round(measured_grad_mb, 4),
        "measured_opt_mb": round(measured_opt_mb, 4),
        "measured_dynamic_delta_mb": round(estimated_dynamic_peak_mb, 4),
        "measured_peak_allocated_mb": round(peak_allocated_mb, 4),
        "measured_peak_reserved_mb": round(peak_reserved_mb, 4),
        "measured_end_allocated_mb": round(end_allocated_mb, 4),
        "error_mb": round(abs_error_mb, 4),
        "error_percent": round(rel_error_pct, 2),
        "data_type": "measured+modeled" if device.type == "cuda" else "modeled_only_no_cuda",
    }

    del model, optimizer, x, y, opt_tensors
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def run_memory_comparison(
    microbatch_sizes: Optional[List[int]] = None,
    effective_batch_size: int = 128,
    save_csv: Optional[Path] = Path("results/memory_comparison.csv"),
) -> List[Dict]:
    from src.benchmarks.gpu_microbatch_benchmark import MLP

    if microbatch_sizes is None:
        microbatch_sizes = [16, 32, 64, 128]

    rows = []
    for mb in microbatch_sizes:
        rows.append(
            profile_model_memory(
                model_fn=MLP,
                input_shape=(512,),
                num_classes=10,
                microbatch_size=mb,
                effective_batch_size=effective_batch_size,
                optimizer_name="adam",
                model_name="MLP (512-1024-1024-10)",
                is_mlp_baseline=True,
            )
        )

    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        with save_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


if __name__ == "__main__":
    rows = run_memory_comparison()
    print("\n===== MODELED VS MEASURED GPU MEMORY COMPARISON =====")
    print(f"Device: {rows[0]['gpu_name']} ({rows[0]['device']})")
    print(
        f"{'MB':>4} | {'Modeled (MB)':>13} | {'Allocated (MB)':>14} | "
        f"{'Reserved (MB)':>13} | {'Error %':>8} | {'Params/Grad/Opt (MB)':>22}"
    )
    print("-" * 88)
    for r in rows:
        pgo = f"{r['measured_param_mb']:.2f}/{r['measured_grad_mb']:.2f}/{r['measured_opt_mb']:.2f}"
        print(
            f"{r['microbatch_size']:>4} | {r['modeled_total_mb']:>13.2f} | "
            f"{r['measured_peak_allocated_mb']:>14.2f} | {r['measured_peak_reserved_mb']:>13.2f} | "
            f"{r['error_percent']:>7.2f}% | {pgo:>22}"
        )
    print("\nSaved: results/memory_comparison.csv")
