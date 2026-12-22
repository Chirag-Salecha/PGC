import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).parent / 'data'
RESULTS_FILE = Path(__file__).parent / 'results.csv'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS = 5
CSV_FIELDS = ['mode', 'batch_size', 'epochs', 'avg_epoch_s', 'total_s', 'final_acc', 'peak_mem_mb']

class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.fc(x)

def load_data(batch_size):
    transform = transforms.ToTensor()
    train_ds = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_mean = train_ds.data.float().mean() / 255.0
    train_std = train_ds.data.float().std() / 255.0
    normalize = transforms.Normalize((train_mean.item(),), (train_std.item(),))
    transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_ds = datasets.MNIST(DATA_DIR, train=True, download=False, transform=transform)
    test_ds = datasets.MNIST(DATA_DIR, train=False, download=False, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=True)
    return train_loader, test_loader

def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            logits = model(images)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total

def run_experiment(use_amp, batch_size, epochs=EPOCHS, lr=1e-3):
    if DEVICE.type != 'cuda' and use_amp:
        raise RuntimeError('AMP experiment requires a CUDA-enabled PyTorch environment.')
    train_loader, test_loader = load_data(batch_size)
    model = MNISTCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
    else:
        base_mem = 0
    epoch_times = []
    final_acc = 0.0
    mode = 'AMP' if use_amp else 'FP32'
    print(f'\\nStarting {mode} training | batch_size={batch_size}')
    for epoch in range(epochs):
        model.train()
        start = time.perf_counter()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        epoch_times.append(elapsed)
        final_acc = evaluate(model, test_loader)
        print(f'[{mode}] batch={batch_size} epoch {epoch + 1}/{epochs} time={elapsed:.2f}s loss={running_loss / len(train_loader):.3f} test acc={final_acc:.2f}%')
    total_s = sum(epoch_times)
    avg_epoch_s = sum(epoch_times[1:]) / max(1, len(epoch_times) - 1)
    peak_mem_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 2) if DEVICE.type == 'cuda' else 0.0
    result = {
        'mode': mode, 'batch_size': batch_size, 'epochs': epochs,
        'avg_epoch_s': round(avg_epoch_s, 2), 'total_s': round(total_s, 2),
        'final_acc': round(final_acc, 2), 'peak_mem_mb': round(peak_mem_mb),
    }
    return result

def save_result(result):
    write_header = not RESULTS_FILE.exists() or RESULTS_FILE.stat().st_size == 0
    with RESULTS_FILE.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(result)