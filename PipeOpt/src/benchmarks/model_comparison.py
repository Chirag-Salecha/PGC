"""
Multi-model GPU benchmark comparing MLP baseline, SimpleCNN, SmallResNet,
and SmallTransformer under consistent microbatch training settings.

Dataset honesty:
  - Uses local CIFAR-10 if already downloaded under `data/` (no forced download).
  - Otherwise uses deterministic synthetic 3x32x32 CIFAR-10-shaped tensors for
    CNN/ResNet/Transformer and 512-dim tensors for MLP, explicitly labeling the
    `dataset_source` column in CSV output. This measures compute throughput and
    GPU memory, NOT model classification accuracy.
"""

import argparse
import csv
import gc
import statistics
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn

from src.models.architectures import get_model_registry


def _try_load_local_cifar10(num_samples: int, seed: int):
    cifar_dir = Path("data")
    if not (cifar_dir / "cifar-10-batches-py").exists():
        return None
    try:
        import torchvision
        import torchvision.transforms as T

        ds = torchvision.datasets.CIFAR10(
            root=str(cifar_dir),
            train=True,
            download=False,
            transform=T.ToTensor(),
        )
        n = min(num_samples, len(ds))
        g = torch.Generator().manual_seed(seed)
        idxs = torch.randperm(len(ds), generator=g)[:n].tolist()
        xs = torch.stack([ds[i][0] for i in idxs])
        ys = torch.tensor([ds[i][1] for i in idxs], dtype=torch.long)
        return xs, ys
    except Exception:
        return None


def benchmark_model(
    model_name: str,
    model_fn,
    input_shape: tuple,
    dataset_label: str,
    num_samples: int = 1024,
    effective_batch_size: int = 64,
    microbatch_size: int = 32,
    epochs: int = 2,
    trials: int = 2,
    seed: int = 42,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    # Attempt local CIFAR-10 for 3x32x32 image models only.
    if input_shape == (3, 32, 32):
        local_data = _try_load_local_cifar10(num_samples, seed)
    else:
        local_data = None

    if local_data is not None:
        X, y = local_data
        X, y = X.to(device), y.to(device)
        dataset_source = "local_cifar10"
    else:
        torch.manual_seed(seed)
        X = torch.randn(num_samples, *input_shape, device=device)
        y = torch.randint(0, 10, (num_samples,), device=device)
        dataset_source = dataset_label

    # Safe OOM retry with halved microbatch size if needed.
    mb_used = microbatch_size
    while True:
        try:
            # Warmup (excluded from timing).
            model = model_fn().to(device)
            n_params = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            criterion = nn.CrossEntropyLoss()

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X[:mb_used]), y[:mb_used])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            del model, optimizer

            trial_times = []
            trial_tps = []
            trial_allocs = []
            trial_resvs = []

            for t in range(trials):
                torch.manual_seed(seed + t)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed + t)
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)

                model = model_fn().to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

                start_t = time.perf_counter()
                for _ in range(epochs):
                    idxs = torch.randperm(num_samples, device=device)
                    for start in range(0, num_samples, effective_batch_size):
                        b_idx = idxs[start:start + effective_batch_size]
                        bx, by = X[b_idx], y[b_idx]
                        optimizer.zero_grad(set_to_none=True)
                        for m_start in range(0, len(bx), mb_used):
                            mx = bx[m_start:m_start + mb_used]
                            my = by[m_start:m_start + mb_used]
                            loss = criterion(model(mx), my) * (len(mx) / len(bx))
                            loss.backward()
                        optimizer.step()

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start_t
                tp = (num_samples * epochs) / elapsed if elapsed > 0 else 0.0
                alloc = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    if device.type == "cuda"
                    else 0.0
                )
                resv = (
                    torch.cuda.max_memory_reserved(device) / (1024 ** 2)
                    if device.type == "cuda"
                    else 0.0
                )
                trial_times.append(elapsed)
                trial_tps.append(tp)
                trial_allocs.append(alloc)
                trial_resvs.append(resv)

                del model, optimizer
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            break
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if mb_used <= 4:
                raise
            mb_used //= 2
            print(f"  [OOM Guard] Reducing microbatch for {model_name} to {mb_used}")

    del X, y
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "parameters": n_params,
        "input_shape": str(input_shape),
        "dataset_source": dataset_source,
        "device": str(device),
        "gpu_name": gpu_name,
        "num_samples": num_samples,
        "effective_batch_size": effective_batch_size,
        "microbatch_size": mb_used,
        "epochs": epochs,
        "trials": trials,
        "mean_time_seconds": round(statistics.mean(trial_times), 4),
        "mean_throughput": round(statistics.mean(trial_tps), 2),
        "median_throughput": round(statistics.median(trial_tps), 2),
        "std_throughput": round(statistics.stdev(trial_tps), 2) if len(trial_tps) > 1 else 0.0,
        "peak_allocated_mb": round(statistics.mean(trial_allocs), 2),
        "peak_reserved_mb": round(statistics.mean(trial_resvs), 2),
    }


def run_model_comparison(
    output_csv: Path = Path("results/experiments/model_comparison.csv"),
    num_samples: int = 1024,
    effective_batch_size: int = 64,
    microbatch_size: int = 32,
    epochs: int = 2,
    trials: int = 2,
) -> List[Dict]:
    registry = get_model_registry()
    rows = []

    print("\n===== MULTI-MODEL GPU BENCHMARK =====")
    for name, (ctor, shape, ds_label) in registry.items():
        print(f"Benchmarking {name} (input={shape})...")
        row = benchmark_model(
            model_name=name,
            model_fn=ctor,
            input_shape=shape,
            dataset_label=ds_label,
            num_samples=num_samples,
            effective_batch_size=effective_batch_size,
            microbatch_size=microbatch_size,
            epochs=epochs,
            trials=trials,
        )
        rows.append(row)
        print(
            f"  {name:<18} params={row['parameters']:>9,} | "
            f"tp={row['mean_throughput']:>9.2f} samples/s | "
            f"time={row['mean_time_seconds']:.3f}s | "
            f"alloc={row['peak_allocated_mb']:.2f} MB | "
            f"reserved={row['peak_reserved_mb']:.2f} MB"
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output_csv}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="PipeOpt multi-model GPU benchmark")
    parser.add_argument("--output-csv", type=Path, default=Path("results/experiments/model_comparison.csv"))
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--effective-batch-size", type=int, default=64)
    parser.add_argument("--microbatch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()

    run_model_comparison(
        output_csv=args.output_csv,
        num_samples=args.num_samples,
        effective_batch_size=args.effective_batch_size,
        microbatch_size=args.microbatch_size,
        epochs=args.epochs,
        trials=args.trials,
    )


if __name__ == "__main__":
    main()
