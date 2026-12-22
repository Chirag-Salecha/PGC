
from src.schedulers.pipeline_simulator import PipelineSimulator


def inspect(name, results):
    print(f"\n===== {name} TASK TIMELINE =====")
    print(
        f"{'Stage':<8}"
        f"{'Microbatch':<12}"
        f"{'Direction':<12}"
        f"{'Start':<10}"
        f"{'End':<10}"
    )

    tasks = sorted(
        results["tasks"],
        key=lambda task: (task.stage, task.start)
    )

    for task in tasks:
        print(
            f"{task.stage:<8}"
            f"{task.microbatch:<12}"
            f"{task.direction:<12}"
            f"{task.start:<10.1f}"
            f"{task.end:<10.1f}"
        )


sim = PipelineSimulator(
    num_stages=4,
    num_microbatches=8
)

gpipe = sim.run_gpipe()
inspect("GPIPE", gpipe)

onef1b = sim.run_1f1b()
inspect("1F1B", onef1b)
