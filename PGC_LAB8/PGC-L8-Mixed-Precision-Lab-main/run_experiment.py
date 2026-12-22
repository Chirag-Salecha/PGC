import csv

from lab_common import run_experiment, save_result

BATCH_SIZES = [32, 64, 128, 256]
MODES = [('FP32', False), ('AMP', True)]

def completed_runs():
    try:
        with open('results.csv', newline='', encoding='utf-8') as f:
            return {(row['mode'], int(row['batch_size'])) for row in csv.DictReader(f)}
    except FileNotFoundError:
        return set()

def main():
    done = completed_runs()
    for batch_size in BATCH_SIZES:
        for mode, use_amp in MODES:
            if (mode, batch_size) in done:
                print(f'Skipping {mode} batch_size={batch_size}: already present in results.csv')
                continue
            result = run_experiment(use_amp=use_amp, batch_size=batch_size, epochs=5)
            save_result(result)
    print('\\nAll requested configurations are complete. Results saved to results.csv.')

if __name__ == '__main__':
    main()