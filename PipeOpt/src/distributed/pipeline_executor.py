"""
Real two-stage distributed pipeline executor using PyTorch `torch.distributed`
and `torch.multiprocessing`.

Hardware honesty rules:
  - When >= 2 CUDA GPUs are detected, assigns Stage 0 -> cuda:0 and Stage 1 -> cuda:1,
    uses NCCL (when available) or Gloo, transfers real activations forward and real
    gradients backward across ranks, and measures per-GPU memory and communication latency.
  - When only 1 physical GPU (or 0 GPUs) is available, NEVER fabricates multi-GPU results.
    Provides `--mode validate` to verify stage partitioning, activation/gradient transfer
    shapes, and mathematical equivalence against the unsplit MLP on the single device.

Multi-GPU launch command (Linux machine with 2+ CUDA GPUs):
    python -m src.distributed.pipeline_executor --mode distributed --backend nccl --microbatches 4
"""

import argparse
import os
import time
from typing import Dict

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from src.models.architectures import make_two_stage_mlp_stages


def detect_hardware_capabilities() -> Dict:
    cuda_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_available else 0
    nccl_available = bool(cuda_available and dist.is_nccl_available())
    gloo_available = bool(dist.is_gloo_available())
    gpus = []
    for idx in range(gpu_count):
        props = torch.cuda.get_device_properties(idx)
        gpus.append({
            "index": idx,
            "name": torch.cuda.get_device_name(idx),
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_mb": round(props.total_memory / (1024 ** 2), 2),
        })

    return {
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu_count": gpu_count,
        "gpus": gpus,
        "nccl_available": nccl_available,
        "gloo_available": gloo_available,
        "multi_gpu_pipeline_supported": gpu_count >= 2,
    }


def validate_single_device_stage_split(
    batch_size: int = 128,
    num_microbatches: int = 4,
    input_size: int = 512,
    hidden_size: int = 1024,
    num_classes: int = 10,
) -> Dict:
    """
    Validate the 2-stage MLP pipeline split and forward/backward activation-gradient
    handshake on a single device (NOT multi-GPU distributed execution).

    Compares gradients of the split pipeline against an unsplit reference forward+backward
    pass to prove mathematical equivalence.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    stage0, stage1 = make_two_stage_mlp_stages(input_size, hidden_size, num_classes)
    stage0, stage1 = stage0.to(device), stage1.to(device)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(batch_size, input_size, device=device)
    y = torch.randint(0, num_classes, (batch_size,), device=device)

    # Reference single-module gradients (full batch).
    ref_s0, ref_s1 = make_two_stage_mlp_stages(input_size, hidden_size, num_classes)
    ref_s0.load_state_dict(stage0.state_dict())
    ref_s1.load_state_dict(stage1.state_dict())
    ref_s0, ref_s1 = ref_s0.to(device), ref_s1.to(device)
    ref_loss = criterion(ref_s1(ref_s0(x)), y)
    ref_loss.backward()

    # Simulated 2-stage microbatched handoff with detached activation & explicit grad pass.
    if batch_size % num_microbatches != 0:
        raise ValueError("batch_size must be divisible by num_microbatches")
    mb_size = batch_size // num_microbatches

    stage0.zero_grad(set_to_none=True)
    stage1.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    saved_stage0_out = []
    sent_acts = []
    for i in range(num_microbatches):
        s, e = i * mb_size, (i + 1) * mb_size
        act = stage0(x[s:e])
        saved_stage0_out.append(act)
        # Simulate P2P transfer boundary by detaching and requiring grad on receiver.
        recv_act = act.detach().clone().requires_grad_(True)
        sent_acts.append(recv_act)

    # Backward through stage 1, sending activation grad back to stage 0.
    total_loss = 0.0
    for i in range(num_microbatches):
        s, e = i * mb_size, (i + 1) * mb_size
        logits = stage1(sent_acts[i])
        loss = criterion(logits, y[s:e]) / num_microbatches
        total_loss += loss.item()
        loss.backward()
        # Simulate P2P gradient return.
        act_grad = sent_acts[i].grad.detach().clone()
        saved_stage0_out[i].backward(act_grad)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Verify numerical equivalence with unsplit reference.
    max_grad_diff = 0.0
    for p_ref, p_pipe in list(zip(ref_s0.parameters(), stage0.parameters())) + list(
        zip(ref_s1.parameters(), stage1.parameters())
    ):
        diff = (p_ref.grad - p_pipe.grad).abs().max().item()
        max_grad_diff = max(max_grad_diff, diff)

    act_bytes_per_mb = mb_size * hidden_size * 4  # fp32
    return {
        "mode": "single_device_stage_split_validation",
        "is_real_multi_gpu": False,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "num_stages": 2,
        "batch_size": batch_size,
        "num_microbatches": num_microbatches,
        "activation_bytes_per_transfer": act_bytes_per_mb,
        "elapsed_ms": round(elapsed_ms, 3),
        "ref_loss": round(ref_loss.item(), 6),
        "pipeline_loss": round(total_loss, 6),
        "max_grad_diff": max_grad_diff,
        "gradients_match": max_grad_diff < 1e-4,
    }


def _distributed_worker(rank: int, world_size: int, args, return_dict):
    """Real 2-rank torch.distributed pipeline worker (Stage 0 -> rank 0, Stage 1 -> rank 1)."""
    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)

    backend = args.backend
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cpu")

    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    torch.manual_seed(42)

    stage0, stage1 = make_two_stage_mlp_stages(args.input_size, args.hidden_size, args.num_classes)
    mb_size = args.batch_size // args.microbatches
    comm_time_s = 0.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_start = time.perf_counter()

    if rank == 0:
        stage = stage0.to(device)
        optimizer = torch.optim.Adam(stage.parameters(), lr=1e-3)
        x = torch.randn(args.batch_size, args.input_size, device=device)

        optimizer.zero_grad(set_to_none=True)
        outputs = []
        for i in range(args.microbatches):
            out = stage(x[i * mb_size:(i + 1) * mb_size])
            outputs.append(out)
            tc = time.perf_counter()
            dist.send(tensor=out.detach().contiguous(), dst=1)
            comm_time_s += time.perf_counter() - tc

        for i in range(args.microbatches):
            grad_buf = torch.empty(mb_size, args.hidden_size, device=device)
            tc = time.perf_counter()
            dist.recv(tensor=grad_buf, src=1)
            comm_time_s += time.perf_counter() - tc
            outputs[i].backward(grad_buf)

        optimizer.step()
    else:
        stage = stage1.to(device)
        optimizer = torch.optim.Adam(stage.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        y = torch.randint(0, args.num_classes, (args.batch_size,), device=device)

        optimizer.zero_grad(set_to_none=True)
        recv_acts = []
        for i in range(args.microbatches):
            buf = torch.empty(mb_size, args.hidden_size, device=device)
            tc = time.perf_counter()
            dist.recv(tensor=buf, src=0)
            comm_time_s += time.perf_counter() - tc
            recv_acts.append(buf.requires_grad_(True))

        for i in range(args.microbatches):
            logits = stage(recv_acts[i])
            loss = criterion(logits, y[i * mb_size:(i + 1) * mb_size]) / args.microbatches
            loss.backward()
            tc = time.perf_counter()
            dist.send(tensor=recv_acts[i].grad.contiguous(), dst=0)
            comm_time_s += time.perf_counter() - tc

        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_ms = (time.perf_counter() - t_start) * 1000.0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    return_dict[rank] = {
        "rank": rank,
        "device": str(device),
        "total_time_ms": round(total_ms, 3),
        "comm_time_ms": round(comm_time_s * 1000.0, 3),
        "peak_memory_mb": round(peak_mem_mb, 3),
    }

    dist.destroy_process_group()


def run_distributed_two_stage(args) -> Dict:
    caps = detect_hardware_capabilities()
    if args.backend == "nccl" and not caps["multi_gpu_pipeline_supported"]:
        raise RuntimeError(
            f"Real multi-GPU NCCL pipeline requires >= 2 CUDA GPUs, detected {caps['gpu_count']}. "
            "Use --mode validate on single-GPU hardware."
        )
    if args.batch_size % args.microbatches != 0:
        raise ValueError("batch_size must be divisible by microbatches")

    manager = mp.Manager()
    return_dict = manager.dict()
    mp.spawn(_distributed_worker, args=(2, args, return_dict), nprocs=2, join=True)

    return {
        "mode": f"distributed_2stage_{args.backend}",
        "is_real_multi_gpu": (args.backend == "nccl" and caps["gpu_count"] >= 2),
        "ranks": dict(return_dict),
    }


def main():
    parser = argparse.ArgumentParser(description="PipeOpt 2-stage distributed pipeline executor")
    parser.add_argument("--mode", choices=["validate", "distributed"], default="validate")
    parser.add_argument("--backend", choices=["nccl", "gloo"], default="nccl")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--master-addr", type=str, default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29501)
    args = parser.parse_args()

    caps = detect_hardware_capabilities()
    print("\n===== PIPEOPT DISTRIBUTED PIPELINE EXECUTOR =====")
    print(f"CUDA available: {caps['cuda_available']} | GPUs detected: {caps['gpu_count']}")
    print(f"Multi-GPU NCCL supported: {caps['multi_gpu_pipeline_supported']}")

    if args.mode == "validate" or (args.backend == "nccl" and not caps["multi_gpu_pipeline_supported"]):
        if args.mode == "distributed":
            print(
                "\n[NOTICE] Fewer than 2 CUDA GPUs detected — skipping real NCCL launch.\n"
                "Run on a 2+ GPU Linux machine with:\n"
                "  python -m src.distributed.pipeline_executor --mode distributed --backend nccl --microbatches 4\n"
                "Falling back to single-device stage-split validation."
            )
        res = validate_single_device_stage_split(
            batch_size=args.batch_size,
            num_microbatches=args.microbatches,
            input_size=args.input_size,
            hidden_size=args.hidden_size,
            num_classes=args.num_classes,
        )
        print("\n===== SINGLE-DEVICE STAGE-SPLIT VALIDATION (NOT MULTI-GPU) =====")
        for k, v in res.items():
            print(f"{k}: {v}")
        return

    res = run_distributed_two_stage(args)
    print("\n===== DISTRIBUTED 2-STAGE EXECUTION RESULTS =====")
    print(res)


if __name__ == "__main__":
    main()
