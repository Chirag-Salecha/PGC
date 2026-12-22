from src.schedulers.pipeline_simulator import PipelineSimulator


def run_experiment(name, communication_cost):

    print(f"\n===== {name} =====")

    sim = PipelineSimulator(
        num_stages=4,
        num_microbatches=8,
        communication_time=communication_cost,
    )

    results = sim.run_1f1b()

    print(f"Communication cost: {communication_cost}")
    print(f"Makespan: {results['makespan']:.2f}")
    print(f"Utilization: {results['utilization_percent']:.2f}%")

    return results


if __name__ == "__main__":

    run_experiment("NO COMMUNICATION OVERHEAD", 0.0)
    run_experiment("LOW COMMUNICATION OVERHEAD", 0.1)
    run_experiment("HIGH COMMUNICATION OVERHEAD", 0.5)
