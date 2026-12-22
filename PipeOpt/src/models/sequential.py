
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class SequentialModel(nn.Module):
    def __init__(self, input_size=512, hidden_size=1024, num_classes=10):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def run_benchmark(
    num_samples=8192,
    batch_size=128,
    epochs=3
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.reset_peak_memory_stats()

    # Synthetic dataset
    X = torch.randn(num_samples, 512)
    y = torch.randint(0, 10, (num_samples,))

    dataset = TensorDataset(X, y)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # Model and optimizer
    model = SequentialModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Warm-up
    model.train()
    warmup_x = torch.randn(batch_size, 512, device=device)
    warmup_y = torch.randint(0, 10, (batch_size,), device=device)

    optimizer.zero_grad()
    loss = criterion(model(warmup_x), warmup_y)
    loss.backward()
    optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    start_time = time.perf_counter()
    total_samples = 0

    for epoch in range(epochs):
        epoch_loss = 0.0

        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            total_samples += inputs.size(0)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"| Loss: {epoch_loss / len(loader):.4f}"
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time
    throughput = total_samples / elapsed

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if device.type == "cuda"
        else 0
    )

    results = {
        "device": str(device),
        "num_samples": num_samples,
        "batch_size": batch_size,
        "epochs": epochs,
        "total_samples": total_samples,
        "training_time_seconds": elapsed,
        "throughput_samples_per_second": throughput,
        "peak_gpu_memory_mb": peak_memory
    }

    print("\n===== SEQUENTIAL BASELINE RESULTS =====")

    for key, value in results.items():
        print(f"{key}: {value}")

    return results


if __name__ == "__main__":
    run_benchmark()
