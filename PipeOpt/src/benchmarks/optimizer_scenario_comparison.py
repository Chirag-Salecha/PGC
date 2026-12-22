from src.schedulers.microbatch_optimizer import optimize_microbatches


COMMON_SETTINGS = {
    "num_stages": 4,
    "activation_mb": 16,
    "memory_budget_mb": 96,
    "candidates": [1, 2, 4, 8, 16, 32],
    "communication_time": 0.1,
}


def run_scenario(name, stage_times):
    print("\n" + "=" * 65)
    print(f"SCENARIO: {name}")
    print(f"Forward stage times:  {stage_times}")
    print(f"Backward stage times: {stage_times}")
    print("=" * 65)

    return optimize_microbatches(
        **COMMON_SETTINGS,
        forward_times=stage_times,
        backward_times=stage_times,
    )


if __name__ == "__main__":
    balanced = [1.0, 1.0, 1.0, 1.0]
    unbalanced = [1.0, 1.5, 2.0, 1.0]

    balanced_result = run_scenario("BALANCED PIPELINE", balanced)
    unbalanced_result = run_scenario("UNBALANCED PIPELINE", unbalanced)

    print("\nExperiment completed.")
