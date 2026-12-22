import argparse
import csv
import random
import statistics
import subprocess
from pathlib import Path
from typing import List, Optional

import torch

from src.benchmarks.gpu_microbatch_benchmark import benchmark_microbatch


def query_nvidia_smi_util() -> Optional[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def run_repeated_benchmark(
    output_dir: Path = Path("results/experiments"),
    sizes: Optional[List[int]] = None,
    trials: int = 5,
    effective_batch_size: int = 128,
    epochs: int = 3,
    num_samples: int = 8192,
):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if sizes is None:
        sizes = [16, 32, 64, 128]

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    torch.manual_seed(42)
    X = torch.randn(num_samples, 512, device=device)
    y = torch.randint(0, 10, (num_samples,), device=device)

    rng = random.Random(2026)
    raw_results = []

    print(f"GPU: {gpu_name}")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"Config: samples={num_samples}, effective_batch={effective_batch_size}, epochs={epochs}, trials={trials}")
    print(f"Microbatch sizes: {sizes}")

    # Warm up every configuration once; discard measurements.
    warmup_order = sizes.copy()
    rng.shuffle(warmup_order)
    print("\nWarming up configurations...")
    for size in warmup_order:
        benchmark_microbatch(X, y, size, effective_batch_size, epochs=1, device=device)

    # Randomized trials.
    for trial in range(1, trials + 1):
        order = sizes.copy()
        rng.shuffle(order)
        print(f"\nTRIAL {trial}/{trials}: order {order}")
        for size in order:
            result = benchmark_microbatch(
                X, y, size, effective_batch_size, epochs=epochs, device=device
            )
            result["trial"] = trial
            result["gpu_name"] = gpu_name
            raw_results.append(result)
            print(
                f"  Microbatch {size:>3}: "
                f"{result['throughput']:>9.2f} samples/s | "
                f"{result['time_seconds']:.3f}s | "
                f"alloc={result['peak_memory_mb']:.2f} MB | "
                f"reserved={result['peak_reserved_memory_mb']:.2f} MB"
            )

    summary = []
    for size in sizes:
        measurements = [r for r in raw_results if r["microbatch_size"] == size]
        throughputs = [r["throughput"] for r in measurements]
        times = [r["time_seconds"] for r in measurements]
        alloc_mems = [r["peak_memory_mb"] for r in measurements]
        resv_mems = [r["peak_reserved_memory_mb"] for r in measurements]
        std_tp = statistics.stdev(throughputs) if len(throughputs) > 1 else 0.0

        summary.append({
            "microbatch_size": size,
            "trials": trials,
            "mean_throughput": statistics.mean(throughputs),
            "median_throughput": statistics.median(throughputs),
            "std_throughput": std_tp,
            "mean_time_seconds": statistics.mean(times),
            "mean_peak_memory_mb": statistics.mean(alloc_mems),
            "mean_peak_reserved_mb": statistics.mean(resv_mems),
            "gpu_name": gpu_name,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "gpu_microbatch_repeated_raw.csv"
    summary_path = output_dir / "gpu_microbatch_repeated_summary.csv"

    with raw_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(raw_results[0].keys()))
        writer.writeheader()
        writer.writerows(raw_results)

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\nFINAL AVERAGES (MEASURED)")
    print("-" * 102)
    print(
        f"{'Microbatch':<12}{'Mean TP':<16}{'Median TP':<16}"
        f"{'Std Dev':<14}{'Mean Time':<12}{'Alloc MB':<12}{'Reserved MB':<12}"
    )
    for row in summary:
        print(
            f"{row['microbatch_size']:<12}"
            f"{row['mean_throughput']:<16.2f}"
            f"{row['median_throughput']:<16.2f}"
            f"{row['std_throughput']:<14.2f}"
            f"{row['mean_time_seconds']:<12.3f}"
            f"{row['mean_peak_memory_mb']:<12.2f}"
            f"{row['mean_peak_reserved_mb']:<12.2f}"
        )

    smi = query_nvidia_smi_util()
    if smi:
        print(f"\nnvidia-smi snapshot: {smi}")
    print(f"\nSaved raw trials: {raw_path}")
    print(f"Saved summary   : {summary_path}")

    return summary, raw_results


def main():
    parser = argparse.ArgumentParser(description="PipeOpt repeated single-GPU microbatch benchmark")
    parser.add_argument("--output-dir", type=Path, default=Path("results/experiments"))
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=8192)
    parser.add_argument("--effective-batch-size", type=int, default=128)
    parser.add_argument("--microbatches", type=int, nargs="+", default=[16, 32, 64, 128])
    args = parser.parse_args()

    run_repeated_benchmark(
        output_dir=args.output_dir,
        sizes=args.microbatches,
        trials=args.trials,
        effective_batch_size=args.effective_batch_size,
        epochs=args.epochs,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
