from typing import Dict


def analyze_activation_memory(results: Dict, num_stages: int, verbose: bool = True) -> Dict[int, int]:
    """
    Count peak simultaneously retained virtual-stage activations per physical stage.

    For standard schedules (num_chunks=1), each forward produces 1 activation unit
    that is retained until its matching backward completes.
    For interleaved schedules (num_chunks=v), each virtual stage produces 1 activation
    chunk (equal to 1/v of a full physical stage's activation footprint).
    Use `analyze_activation_memory_units()` for normalized full-stage units.
    """
    tasks = results["tasks"]
    peak_activations: Dict[int, int] = {}

    if verbose:
        print("\n===== ACTIVATION MEMORY ANALYSIS =====")

    for stage in range(num_stages):
        stage_tasks = [task for task in tasks if task.stage == stage]
        events = []

        for task in stage_tasks:
            if task.direction == "forward":
                events.append((task.end, 1))
            else:
                events.append((task.end, -1))

        # Release activations before adding new ones when events coincide.
        events.sort(key=lambda event: (event[0], event[1]))

        retained = 0
        peak_retained = 0

        for _, change in events:
            retained += change
            peak_retained = max(peak_retained, retained)

        peak_activations[stage] = peak_retained

        if verbose:
            print(f"Stage {stage}: Peak retained activations = {peak_retained}")

    return peak_activations


def analyze_activation_memory_units(results: Dict, num_stages: int) -> Dict[int, float]:
    """
    Normalized peak activation memory in full-stage activation units.

    For num_chunks=1, equals `analyze_activation_memory()`.
    For num_chunks=v, each virtual-stage chunk stores ~1/v of a full stage's
    activations, so normalized memory = peak_chunk_count / v.
    """
    num_chunks = max(1, int(results.get("num_chunks", 1)))
    raw_peaks = analyze_activation_memory(results, num_stages, verbose=False)
    return {stage: count / num_chunks for stage, count in raw_peaks.items()}


def track_activation_timeline(results: Dict, num_stages: int) -> Dict[int, list]:
    """Return per-stage list of (time, retained_count) pairs for plotting lifetimes."""
    tasks = results["tasks"]
    timelines: Dict[int, list] = {}

    for stage in range(num_stages):
        events = []
        for task in tasks:
            if task.stage != stage:
                continue
            events.append((task.end, 1 if task.direction == "forward" else -1))
        events.sort(key=lambda e: (e[0], e[1]))

        retained = 0
        points = [(0.0, 0)]
        for time, delta in events:
            retained += delta
            points.append((time, retained))
        timelines[stage] = points

    return timelines


if __name__ == "__main__":
    from src.schedulers.pipeline_simulator import PipelineSimulator

    sim = PipelineSimulator(num_stages=4, num_microbatches=8)

    gpipe = sim.run_gpipe()
    print(f"GPipe validation: {'PASSED' if sim.validate_schedule() else 'FAILED'}")
    print("\n--- GPipe ---")
    analyze_activation_memory(gpipe, 4)

    onef1b = sim.run_1f1b()
    print(f"1F1B validation: {'PASSED' if sim.validate_schedule() else 'FAILED'}")
    print("\n--- 1F1B ---")
    analyze_activation_memory(onef1b, 4)

    interleaved = sim.run_interleaved_1f1b(num_chunks=2)
    print(f"Interleaved 1F1B validation: {'PASSED' if sim.validate_schedule() else 'FAILED'}")
    print("\n--- Interleaved 1F1B (v=2) ---")
    raw_peaks = analyze_activation_memory(interleaved, 4)
    norm_peaks = analyze_activation_memory_units(interleaved, 4)
    print(f"Normalized full-stage units: {norm_peaks}")
