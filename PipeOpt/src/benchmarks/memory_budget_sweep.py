from src.schedulers.microbatch_optimizer import optimize_microbatches


def main():
    budgets = [16, 32, 48, 64, 96]
    stage_times = [1.0, 1.5, 2.0, 1.0]

    print("\nPIPEOPT - MEMORY BUDGET SENSITIVITY EXPERIMENT")
    print("=" * 65)

    summary = []

    for budget in budgets:
        print(f"\nTesting memory budget: {budget} MB")

        result = optimize_microbatches(
            num_stages=4,
            activation_mb=16,
            memory_budget_mb=budget,
            candidates=[1, 2, 4, 8, 16, 32],
            forward_times=stage_times,
            backward_times=stage_times,
            communication_time=0.1,
        )

        if result:
            summary.append({
                "budget": budget,
                "microbatches": result["microbatches"],
                "makespan": result["makespan"],
                "memory": result["memory"],
                "utilization": result["utilization"],
                "throughput": result["throughput"],
            })

    print("\n\nFINAL MEMORY BUDGET COMPARISON")
    print("=" * 85)
    print(
        f"{'Budget':>10} | {'Microbatches':>12} | {'Makespan':>10} | "
        f"{'Memory':>10} | {'Utilization':>12} | {'Throughput':>12}"
    )
    print("-" * 85)

    for row in summary:
        print(
            f"{row['budget']:>10} | {row['microbatches']:>12} | "
            f"{row['makespan']:>10.2f} | {row['memory']:>7.2f} MB | "
            f"{row['utilization']:>11.2f}% | {row['throughput']:>12.4f}"
        )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
