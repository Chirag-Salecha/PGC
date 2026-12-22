import pytest
import torch

from src.distributed.pipeline_executor import (
    detect_hardware_capabilities,
    validate_single_device_stage_split,
)
from src.models.architectures import get_model_registry


def test_hardware_detection_structure():
    caps = detect_hardware_capabilities()
    assert "cuda_available" in caps
    assert "gpu_count" in caps
    assert "multi_gpu_pipeline_supported" in caps
    assert isinstance(caps["gpu_count"], int)
    assert caps["multi_gpu_pipeline_supported"] == (caps["gpu_count"] >= 2)


def test_all_model_architectures_forward():
    registry = get_model_registry()
    assert {"MLP", "CNN", "SmallResNet", "SmallTransformer"}.issubset(registry.keys())
    for name, (ctor, input_shape, _) in registry.items():
        model = ctor()
        x = torch.randn(4, *input_shape)
        out = model(x)
        assert out.shape == (4, 10), f"Unexpected output shape for {name}: {out.shape}"


def test_single_device_two_stage_gradient_equivalence():
    res = validate_single_device_stage_split(batch_size=32, num_microbatches=4)
    assert res["is_real_multi_gpu"] is False
    assert res["gradients_match"] is True
    assert res["max_grad_diff"] < 1e-4


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Real multi-GPU NCCL pipeline requires at least 2 physical CUDA GPUs (1 detected).",
)
def test_real_multi_gpu_two_stage_pipeline():
    # Executed automatically on machines with 2+ CUDA GPUs.
    import argparse
    from src.distributed.pipeline_executor import run_distributed_two_stage

    args = argparse.Namespace(
        backend="nccl",
        batch_size=64,
        microbatches=4,
        input_size=512,
        hidden_size=1024,
        num_classes=10,
        master_addr="127.0.0.1",
        master_port=29512,
    )
    res = run_distributed_two_stage(args)
    assert res["is_real_multi_gpu"] is True
    assert 0 in res["ranks"] and 1 in res["ranks"]
