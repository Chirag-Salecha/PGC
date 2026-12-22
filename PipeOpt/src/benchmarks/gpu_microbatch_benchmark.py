import csv
import gc
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Exact original PipeOpt MLP baseline: 512 -> 1024 -> 1024 -> 10."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10),
        )

    def forward(self, x):
        return self.network(x)


def benchmark_microbatch(
    X,
    y,
    microbatch_size: int,
    effective_batch_size: int = 128,
    epochs: int = 3,
    model_fn=None,
    device: Optional[torch.device] = None,
):
    if device is None:
        device = X.device if isinstance(X, torch.Tensor) else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    if effective_batch_size % microbatch_size != 0:
        raise ValueError(
            f"effective_batch_size ({effective_batch_size}) must be divisible by microbatch_size ({microbatch_size})"
        )

    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    model = (model_fn() if model_fn is not None else MLP()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    num_samples = len(X)

    # Warm up GPU kernels (excluded from measured results).
    optimizer.zero_grad(set_to_none=True)
    warmup_output = model(X[:microbatch_size])
    warmup_loss = criterion(warmup_output, y[:microbatch_size])
    warmup_loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()

    for _ in range(epochs):
        indices = torch.randperm(num_samples, device=device)

        for start in range(0, num_samples, effective_batch_size):
            batch_indices = indices[start:start + effective_batch_size]
            batch_x = X[batch_indices]
            batch_y = y[batch_indices]

            optimizer.zero_grad(set_to_none=True)

            for micro_start in range(0, effective_batch_size, microbatch_size):
                micro_x = batch_x[micro_start:micro_start + microbatch_size]
                micro_y = batch_y[micro_start:micro_start + microbatch_size]

                output = model(micro_x)
                loss = criterion(output, micro_y)

                # Accumulate gradients for the effective batch.
                scaled_loss = loss * (microbatch_size / effective_batch_size)
                scaled_loss.backward()

            optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start_time

    total_samples = num_samples * epochs
    throughput = total_samples / elapsed if elapsed > 0 else 0.0
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    else:
        peak_memory_mb = 0.0
        peak_reserved_mb = 0.0

    result = {
        "microbatch_size": microbatch_size,
        "effective_batch_size": effective_batch_size,
        "time_seconds": elapsed,
        "throughput": throughput,
        "peak_memory_mb": peak_memory_mb,
        "peak_reserved_memory_mb": peak_reserved_mb,
    }

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    torch.manual_seed(42)
    device = torch.device("cuda")

    num_samples = 8192
    effective_batch_size = 128
    epochs = 3

    X = torch.randn(num_samples, 512, device=device)
    y = torch.randint(0, 10, (num_samples,), device=device)

    microbatch_sizes = [16, 32, 64, 128]
    results = []

    print("\nRunning GPU microbatch benchmarks...\n")

    for microbatch_size in microbatch_sizes:
        print(f"Testing microbatch size: {microbatch_size}")

        result = benchmark_microbatch(
            X,
            y,
            microbatch_size=microbatch_size,
            effective_batch_size=effective_batch_size,
            epochs=epochs,
            device=device,
        )
        results.append(result)

        print(
            f"Time: {result['time_seconds']:.3f}s | "
            f"Throughput: {result['throughput']:.2f} samples/s | "
            f"Peak alloc: {result['peak_memory_mb']:.2f} MB | "
            f"Peak reserved: {result['peak_reserved_memory_mb']:.2f} MB\n"
        )

    output_dir = Path("results/experiments")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "gpu_microbatch_benchmark.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\nFINAL RESULTS")
    print("-" * 92)
    print(
        f"{'Microbatch':<12}{'Time (s)':<12}{'Throughput':<18}"
        f"{'Peak Alloc (MB)':<18}{'Peak Reserved (MB)':<20}"
    )
    print("-" * 92)
    for result in results:
        print(
            f"{result['microbatch_size']:<12}"
            f"{result['time_seconds']:<12.3f}"
            f"{result['throughput']:<18.2f}"
            f"{result['peak_memory_mb']:<18.2f}"
            f"{result['peak_reserved_memory_mb']:<20.2f}"
        )

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
