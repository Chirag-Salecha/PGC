from src.schedulers.pipeline_simulator import PipelineSimulator


def run_experiment(name, forward_times, backward_times):

    print(f"\n===== {name} =====")

    sim = PipelineSimulator(
        num_stages=4,
        num_microbatches=8,
        forward_times=forward_times,
        backward_times=backward_times,
    )

    results = sim.run_1f1b()

    print(f"Makespan: {results['makespan']:.2f}")
    print(f"Compute time: {results['total_compute_time']:.2f}")
    print(f"Utilization: {results['utilization_percent']:.2f}%")
    print(f"Idle time: {results['idle_time']:.2f}")

    return results


if __name__ == "__main__":

    balanced_forward = [1.0, 1.0, 1.0, 1.0]
    balanced_backward = [1.0, 1.0, 1.0, 1.0]

    unbalanced_forward = [1.0, 1.5, 2.0, 1.0]
    unbalanced_backward = [1.0, 1.5, 2.0, 1.0]

    balanced = run_experiment(
        "BALANCED PIPELINE",
        balanced_forward,
        balanced_backward,
    )

    unbalanced = run_experiment(
        "UNBALANCED PIPELINE",
        unbalanced_forward,
        unbalanced_backward,
    )

    print("\n===== COMPARISON =====")

    print(
        "Balanced makespan:",
        balanced["makespan"],
    )

    print(
        "Unbalanced makespan:",
        unbalanced["makespan"],
    )
