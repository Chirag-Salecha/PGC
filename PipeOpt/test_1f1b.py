from src.schedulers.pipeline_simulator import PipelineSimulator


def main():
    simulator = PipelineSimulator(
        num_stages=4,
        num_microbatches=8,
    )

    results = simulator.run_1f1b()
    simulator.print_results(results)


if __name__ == "__main__":
    main()
