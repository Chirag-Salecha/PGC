# Repository preparation audit (22 Dec 2026)

## Verification (Linux, Python 3.12, CPU-only PyTorch 2.15.0)
| Check | Result |
|---|---|
| pytest | PASS: 118 passed, 2 skipped (GPU required) |
| `run_demo.py --simulation-only` | PASS |
| `demo.py --skip-gpu` | PASS |
| Dashboard initial render | PASS (controls not clicked through) |
| Imports and CSV/graph generation (simulation) | PASS |
| GPU benchmarks, CUDA profiling | NOT VERIFIED (no GPU) |
| Multi-GPU pipeline | NOT VERIFIED |
| Windows execution after these changes | NOT VERIFIED |

## Code changes (no algorithm changed)
1. `run_demo.py`: a missing `nvidia-smi` no longer crashes the demo.
2. `src/visualization/benchmark_plots.py`: creates `results/` before saving.
3. `demo.py`: runs the tests with pytest (unittest discovered 0 tests).

## PPT versus repository
- Slide 1 still contains the placeholder "[Guide name]".
- Slide 10 is numbered 9/19.
- Slide 16's 2.77x uses stage times [1, 1.5, 2, 1] and communication 0.1; slide 15 uses unit times and zero delay (3.66x there). State this on the slide.
- Slide 13's 37 to 30.25 matches the run log; `results/stage_imbalance.txt` is an older, unequal-work comparison (37 vs 22).
- Slide 14 matches the `demo_full` summary CSV; other recorded runs differ (see docs/experiments.md).
- Slide 13's "119 passed, 1 skipped" fits a one-GPU machine; this CPU check gave 118 passed, 2 skipped.
- Files under docs/history are earlier documents, kept unedited; some statements or paths there may be outdated.
- docs/diagrams images were not checked against the code.

## Excluded
| Item | Reason |
|---|---|
| docs/diagrams/demo.py, docs/diagrams/src/ | Stray code copies (demo identical; modules older) |
| docs/diagrams/INSTALL_FIX.txt | Temporary patch instructions |
| results/demo.py | Stale copy of demo.py |
| results/DEMO_GUIDE.md, reports/PROJECT_AUDIT.md | Exact duplicates |
| screenshots/evidence_logs/ | Exact duplicates of the logs (now in reports/evidence_logs) |
| Presentation .pptx | Contains student USNs and roll numbers |
| Caches | Regenerated automatically |

Duplicate files inside results/ are kept because they are recorded outputs.
Evidence logs contain the local path C:\Users\dell\PipeOpt.

## Included files
```
.gitignore
CHANGELOG.md
LICENSE
README.md
app.py
check_gpu.py
demo.py
docs/algorithms.md
docs/architecture.md
docs/diagrams/Activation Memory Analysis Workflow..png
docs/diagrams/Complete PipeOpt Execution Workflow..png
docs/diagrams/GPU Benchmarking Workflow..png
docs/diagrams/GPipe vs Simplified 1F1B Scheduling Comparison..png
docs/diagrams/Memory Analysis and Microbatch Optimization Workflow..png
docs/diagrams/Overall system architecture.png
docs/diagrams/Pipeline Schedule Validation Workflow..png
docs/diagrams/Pipeline Scheduling Workflow.png
docs/diagrams/Pipeline Task Dependency Workflow..png
docs/diagrams/Results Analysis and Visualization Workflow.png
docs/diagrams/activation_memory_analysis.md
docs/diagrams/complete_execution_workflow.md
docs/diagrams/gpu_benchmarking_workflow.md
docs/diagrams/memory_analysis_optimizer.md
docs/diagrams/pipeline_scheduling_workflow.md
docs/diagrams/pipeline_task_dependencies.md
docs/diagrams/results_visualization_workflow.md
docs/diagrams/schedule_strategy_comparison.md
docs/diagrams/schedule_validation_workflow.md
docs/diagrams/system_architecture.md
docs/experiments.md
docs/github_upload.md
docs/gpu_microbatch_experiment.md
docs/hardware_optimizer_experiment.md
docs/history/ALGORITHMS_original.md
docs/history/BUG_REPORT.md
docs/history/DEMO_GUIDE.md
docs/history/DEMO_GUIDE_reports_version.md
docs/history/EXPERIMENTAL_RESULTS.md
docs/history/FUTURE_SCOPE.md
docs/history/IMPLEMENTATION_STATUS.md
docs/history/LIMITATIONS_original.md
docs/history/PROJECT_AUDIT.md
docs/history/README_original.md
docs/history/REPRODUCIBILITY.md
docs/history/SYSTEM_ARCHITECTURE.md
docs/history/TECHNICAL_ROADMAP.md
docs/history/screenshots_README.md
docs/installation.md
docs/limitations.md
docs/rtx5060ti_microbatch_experiment.md
docs/rtx5060ti_optimizer_experiment.md
graphs/activation_comparison.png
graphs/communication_overhead.png
graphs/memory_comparison.png
graphs/microbatch_throughput.png
graphs/model_comparison.png
graphs/optimizer_comparison.png
graphs/pipeline_schedule_1f1b.png
graphs/pipeline_schedule_comparison.png
graphs/pipeline_schedule_gpipe.png
graphs/pipeline_schedule_interleaved_1f1b.png
graphs/stage_imbalance_comparison.png
graphs/utilization_comparison.png
inspect_schedule.py
pyproject.toml
reports/FINAL_VALIDATION_REPORT.md
reports/GITHUB_PREPARATION_AUDIT.md
reports/RESEARCH_CONTRIBUTION.md
reports/TEST_REPORT.md
reports/evidence_logs/demo_full_20261221_225046.log
reports/evidence_logs/demo_full_20261221_233334.log
reports/evidence_logs/demo_quick_20261221_225249.log
reports/evidence_logs/demo_quick_20261221_233258.log
reports/memory_analysis.md
requirements.txt
results/activation_comparison.png
results/adaptive_optimizer.txt
results/communication_overhead.txt
results/demo/demo_schedule_comparison.csv
results/experiments/demo_full/gpu_microbatch_repeated_raw.csv
results/experiments/demo_full/gpu_microbatch_repeated_summary.csv
results/experiments/demo_quick/gpu_microbatch_repeated_raw.csv
results/experiments/demo_quick/gpu_microbatch_repeated_summary.csv
results/experiments/demo_schedules_full.csv
results/experiments/demo_schedules_quick.csv
results/experiments/gpu_microbatch_repeated_raw.csv
results/experiments/gpu_microbatch_repeated_summary.csv
results/experiments/model_comparison.csv
results/experiments/schedule_comparison_v2.csv
results/gpipe_baseline.txt
results/gpu_microbatch_benchmark.csv
results/gpu_microbatch_benchmark_run2.txt
results/gpu_microbatch_memory.png
results/gpu_microbatch_repeated.txt
results/gpu_microbatch_repeated_raw.csv
results/gpu_microbatch_repeated_summary.csv
results/gpu_microbatch_throughput.png
results/hardware_optimizer_budget_tests.txt
results/makespan_comparison.png
results/memory_budget_sweep.txt
results/memory_comparison.csv
results/microbatch_optimizer.txt
results/optimizer_scenario_comparison.txt
results/pipeline_schedule_comparison.png
results/rtx3050/gpu_microbatch_benchmark.csv
results/rtx3050/gpu_microbatch_benchmark_run2.txt
results/rtx3050/gpu_microbatch_memory.png
results/rtx3050/gpu_microbatch_repeated.txt
results/rtx3050/gpu_microbatch_repeated_raw.csv
results/rtx3050/gpu_microbatch_repeated_summary.csv
results/rtx3050/gpu_microbatch_throughput.png
results/rtx3050/hardware_optimizer_budget_tests.txt
results/rtx3050/sequential_baseline.txt
results/rtx5060ti/gpu_microbatch_memory.png
results/rtx5060ti/gpu_microbatch_repeated_raw.csv
results/rtx5060ti/gpu_microbatch_repeated_summary.csv
results/rtx5060ti/gpu_microbatch_throughput.png
results/schedule_comparison.txt
results/sequential_baseline.txt
results/simulation/activation_comparison.png
results/simulation/adaptive_optimizer.txt
results/simulation/communication_overhead.txt
results/simulation/gpipe_baseline.txt
results/simulation/makespan_comparison.png
results/simulation/memory_budget_sweep.txt
results/simulation/microbatch_optimizer.txt
results/simulation/optimizer_scenario_comparison.txt
results/simulation/pipeline_schedule_comparison.png
results/simulation/schedule_comparison.txt
results/simulation/stage_imbalance.txt
results/simulation/throughput_comparison.png
results/simulation/utilization_comparison.png
results/stage_imbalance.txt
results/throughput_comparison.png
results/utilization_comparison.png
run_demo.py
src/__init__.py
src/benchmarks/__init__.py
src/benchmarks/communication_overhead.py
src/benchmarks/gpu_microbatch_benchmark.py
src/benchmarks/gpu_microbatch_repeated.py
src/benchmarks/hardware_microbatch_optimizer.py
src/benchmarks/memory_budget_sweep.py
src/benchmarks/model_comparison.py
src/benchmarks/optimizer_scenario_comparison.py
src/benchmarks/schedule_comparison.py
src/benchmarks/stage_imbalance.py
src/distributed/__init__.py
src/distributed/pipeline_executor.py
src/models/__init__.py
src/models/architectures.py
src/models/sequential.py
src/schedulers/__init__.py
src/schedulers/memory_analysis.py
src/schedulers/memory_estimator.py
src/schedulers/memory_profiler.py
src/schedulers/microbatch_optimizer.py
src/schedulers/pipeline_simulator.py
src/schedulers/stage_balancer.py
src/visualization/__init__.py
src/visualization/benchmark_plots.py
src/visualization/gpu_microbatch_plots.py
src/visualization/plots.py
src/visualization/timeline.py
test_1f1b.py
tests/test_hardware_and_distributed.py
tests/test_memory_and_profiler.py
tests/test_microbatch_optimizer.py
tests/test_pipeline_simulator.py
tests/test_stage_balancer.py
```
