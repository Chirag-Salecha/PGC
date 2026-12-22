import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_FILE = Path(__file__).with_name('results.csv')
OUTPUT_DIR = Path(__file__).parent

def load_results():
    with RESULTS_FILE.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['batch_size'] = int(row['batch_size'])
        for key in ('avg_epoch_s', 'total_s', 'final_acc', 'peak_mem_mb'):
            row[key] = float(row[key])
    return rows

def plot_metric(rows, key, ylabel, filename, title):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row['mode']][row['batch_size']] = row[key]
    batches = sorted({r['batch_size'] for r in rows})
    plt.figure(figsize=(8, 5))
    for mode in ('FP32', 'AMP'):
        values = [grouped[mode].get(batch) for batch in batches]
        plt.plot(batches, values, marker='o', linewidth=2, label=mode)
    plt.xlabel('Batch size')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(batches)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=160)
    plt.close()

def main():
    rows = load_results()
    plot_metric(rows, 'avg_epoch_s', 'Average epoch time (seconds)',
                'training_time_comparison.png', 'Average Epoch Time: FP32 vs AMP')
    plot_metric(rows, 'final_acc', 'Test accuracy (%)',
                'accuracy_comparison.png', 'Test Accuracy: FP32 vs AMP')
    plot_metric(rows, 'peak_mem_mb', 'Peak CUDA memory (MB)',
                'memory_comparison.png', 'Peak CUDA Memory: FP32 vs AMP')
    print('Generated training_time_comparison.png, accuracy_comparison.png, and memory_comparison.png')

if __name__ == '__main__':
    main()