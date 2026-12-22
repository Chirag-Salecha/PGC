from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple


@dataclass
class Task:
    microbatch: int
    stage: int
    direction: str
    start: float
    end: float
    chunk: int = 0
    virtual_stage: Optional[int] = None

    def __post_init__(self):
        if self.virtual_stage is None:
            self.virtual_stage = self.stage


@dataclass
class ValidationResult:
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    checked_tasks: int = 0
    expected_tasks: int = 0
    schedule_name: str = ""

    def __bool__(self) -> bool:
        return self.is_valid


def estimate_communication_time_ms(
    tensor_bytes: int,
    bandwidth_gbps: float = 16.0,
    latency_ms: float = 0.02,
) -> float:
    """
    Analytical alpha-beta communication latency model (in milliseconds).
    t_comm = latency_ms + tensor_bytes / (bandwidth_gbps * 1e9) * 1000.

    Default bandwidth (16 GB/s) reflects approximate PCIe 3.0/4.0 effective
    interconnect throughput; NVLink would be substantially higher.
    This is a modeled estimate, not a hardware measurement.
    """
    if tensor_bytes < 0:
        raise ValueError("tensor_bytes cannot be negative")
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")
    if latency_ms < 0:
        raise ValueError("latency_ms cannot be negative")

    transfer_ms = (tensor_bytes / (bandwidth_gbps * 1e9)) * 1000.0
    return latency_ms + transfer_ms


class PipelineSimulator:
    """
    Discrete-event simulator for GPipe, simplified non-interleaved 1F1B,
    and Megatron-LM-style virtual-stage Interleaved 1F1B.

    Simulates multiple pipeline stages in software; it does NOT execute
    training across multiple physical GPUs.
    """

    def __init__(
        self,
        num_stages: int,
        num_microbatches: int,
        forward_times: Optional[List[float]] = None,
        backward_times: Optional[List[float]] = None,
        communication_time: float = 0.0,
    ):
        if not isinstance(num_stages, int) or isinstance(num_stages, bool) or num_stages < 1:
            raise ValueError("Stages and microbatches must be positive integers")
        if (
            not isinstance(num_microbatches, int)
            or isinstance(num_microbatches, bool)
            or num_microbatches < 1
        ):
            raise ValueError("Stages and microbatches must be positive integers")
        if communication_time < 0:
            raise ValueError("Communication time cannot be negative")

        self.P = num_stages
        self.M = num_microbatches
        self.communication_time = float(communication_time)

        self.forward_times = (
            [float(t) for t in forward_times]
            if forward_times is not None
            else [1.0] * self.P
        )
        self.backward_times = (
            [float(t) for t in backward_times]
            if backward_times is not None
            else [1.0] * self.P
        )

        if len(self.forward_times) != self.P:
            raise ValueError("forward_times must match num_stages")
        if len(self.backward_times) != self.P:
            raise ValueError("backward_times must match num_stages")
        if any(t <= 0 for t in self.forward_times):
            raise ValueError("Forward times must be positive")
        if any(t <= 0 for t in self.backward_times):
            raise ValueError("Backward times must be positive")

        self.tasks: List[Task] = []
        self.num_chunks: int = 1
        self.last_schedule_name: str = ""

    def _virtual_to_physical(self, virtual_stage: int) -> int:
        return virtual_stage % self.P

    def _virtual_to_chunk(self, virtual_stage: int) -> int:
        return virtual_stage // self.P

    def _build_gpipe_sequences(self) -> List[List[Tuple[int, int, str]]]:
        """Return per-device list of (microbatch, virtual_stage, direction)."""
        sequences = []
        for stage in range(self.P):
            operations = [(mb, stage, "forward") for mb in range(self.M)]
            operations += [(mb, stage, "backward") for mb in range(self.M)]
            sequences.append(operations)
        return sequences

    def _build_1f1b_sequences(self) -> List[List[Tuple[int, int, str]]]:
        """Return per-device list of (microbatch, virtual_stage, direction)."""
        sequences = []
        for stage in range(self.P):
            operations = []
            warmup = min(self.P - stage - 1, self.M)

            for mb in range(warmup):
                operations.append((mb, stage, "forward"))

            for i in range(self.M - warmup):
                operations.append((warmup + i, stage, "forward"))
                operations.append((i, stage, "backward"))

            for mb in range(self.M - warmup, self.M):
                operations.append((mb, stage, "backward"))

            sequences.append(operations)
        return sequences

    def _build_interleaved_1f1b_sequences(
        self, num_chunks: int
    ) -> List[List[Tuple[int, int, str]]]:
        """
        Build Megatron-LM-style round-robin virtual-stage Interleaved 1F1B sequences.

        With P physical stages and v = num_chunks virtual stages per device,
        there are V = P * v virtual stages mapped round-robin:
            physical_stage = virtual_stage % P
            chunk_index    = virtual_stage // P

        Microbatches are grouped in batches of size P (with the final group
        containing any remainder) so forwards sweep chunks 0 -> v-1 and
        backwards sweep chunks v-1 -> 0.
        """
        if num_chunks == 1:
            return self._build_1f1b_sequences()

        sequences = []
        num_groups = math.ceil(self.M / self.P)
        groups = [
            list(range(g * self.P, min((g + 1) * self.P, self.M)))
            for g in range(num_groups)
        ]

        for p in range(self.P):
            fwd_ops: List[Tuple[int, int, str]] = []
            bwd_ops: List[Tuple[int, int, str]] = []

            for group_mbs in groups:
                for c in range(num_chunks):
                    vs = c * self.P + p
                    for mb in group_mbs:
                        fwd_ops.append((mb, vs, "forward"))

            for group_mbs in groups:
                for c in range(num_chunks - 1, -1, -1):
                    vs = c * self.P + p
                    for mb in group_mbs:
                        bwd_ops.append((mb, vs, "backward"))

            total_fwd = len(fwd_ops)
            # Standard Megatron-LM warmup count scaled safely for any M, P, v.
            group0_size = len(groups[0])
            warmup = (num_chunks - 1) * group0_size + (self.P - p - 1) * 2
            warmup = max(0, min(total_fwd, warmup))

            # Ensure forward of every (mb, vs) precedes its backward on the same device.
            # When M < P or M is not divisible by P, verify ordering lazily via scheduling.
            operations: List[Tuple[int, int, str]] = []
            fwd_idx = 0
            bwd_idx = 0

            for _ in range(warmup):
                operations.append(fwd_ops[fwd_idx])
                fwd_idx += 1

            while fwd_idx < total_fwd and bwd_idx < len(bwd_ops):
                operations.append(fwd_ops[fwd_idx])
                fwd_idx += 1
                operations.append(bwd_ops[bwd_idx])
                bwd_idx += 1

            while fwd_idx < total_fwd:
                operations.append(fwd_ops[fwd_idx])
                fwd_idx += 1

            while bwd_idx < len(bwd_ops):
                operations.append(bwd_ops[bwd_idx])
                bwd_idx += 1

            sequences.append(operations)

        return sequences

    def _execute_schedule(
        self,
        sequences: List[List[Tuple[int, int, str]]],
        schedule_name: str,
        num_chunks: int = 1,
        strict_order: bool = True,
    ) -> Dict:
        self.tasks = []
        self.num_chunks = num_chunks
        self.last_schedule_name = schedule_name

        V = self.P * num_chunks
        stage_available = [0.0] * self.P
        forward_finish: Dict[Tuple[int, int], float] = {}
        backward_finish: Dict[Tuple[int, int], float] = {}
        comm_events = 0

        # For strict_order=True (GPipe, 1F1B), only the head of each device queue is eligible.
        # For strict_order=False (Interleaved 1F1B edge cases where M is not a multiple of P),
        # prefer the head of the queue; if blocked, pick the earliest ready op in queue order.
        remaining = [list(seq) for seq in sequences]
        total_operations = sum(len(seq) for seq in remaining)
        completed_operations = 0

        while completed_operations < total_operations:
            candidates = []

            for p in range(self.P):
                if not remaining[p]:
                    continue

                search_limit = 1 if strict_order else len(remaining[p])
                chosen_for_stage = None

                for idx in range(search_limit):
                    mb, vs, direction = remaining[p][idx]
                    dependencies = []
                    hop_comm = 0

                    if direction == "forward":
                        if vs > 0:
                            prev_key = (mb, vs - 1)
                            if prev_key not in forward_finish:
                                continue
                            prev_p = self._virtual_to_physical(vs - 1)
                            delay = self.communication_time if prev_p != p else 0.0
                            if prev_p != p:
                                hop_comm = 1
                            dependencies.append(forward_finish[prev_key] + delay)
                        duration = self.forward_times[p] / num_chunks
                    else:
                        local_fwd_key = (mb, vs)
                        if local_fwd_key not in forward_finish:
                            continue
                        dependencies.append(forward_finish[local_fwd_key])

                        if vs < V - 1:
                            next_bwd_key = (mb, vs + 1)
                            if next_bwd_key not in backward_finish:
                                continue
                            next_p = self._virtual_to_physical(vs + 1)
                            delay = self.communication_time if next_p != p else 0.0
                            if next_p != p:
                                hop_comm = 1
                            dependencies.append(backward_finish[next_bwd_key] + delay)
                        duration = self.backward_times[p] / num_chunks

                    dependency_finish = max(dependencies, default=0.0)
                    start = max(stage_available[p], dependency_finish)
                    chosen_for_stage = (start, idx, p, mb, vs, direction, duration, hop_comm)
                    break

                if chosen_for_stage is not None:
                    candidates.append(chosen_for_stage)

            if not candidates:
                raise RuntimeError(
                    "Scheduler deadlock: no operation is ready. "
                    "Check the scheduling dependencies."
                )

            # Tie-break by earliest ready time, queue priority (idx), then physical stage.
            candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            start, idx, p, mb, vs, direction, duration, hop_comm = candidates[0]
            end = start + duration

            self.tasks.append(
                Task(
                    microbatch=mb,
                    stage=p,
                    direction=direction,
                    start=start,
                    end=end,
                    chunk=self._virtual_to_chunk(vs),
                    virtual_stage=vs,
                )
            )
            stage_available[p] = end
            comm_events += hop_comm

            if direction == "forward":
                forward_finish[(mb, vs)] = end
            else:
                backward_finish[(mb, vs)] = end

            remaining[p].pop(idx)
            completed_operations += 1

        return self.metrics(schedule_name, comm_events=comm_events)

    def run_gpipe(self) -> Dict:
        return self._execute_schedule(
            self._build_gpipe_sequences(), "GPipe", num_chunks=1, strict_order=True
        )

    def run_1f1b(self) -> Dict:
        return self._execute_schedule(
            self._build_1f1b_sequences(), "1F1B", num_chunks=1, strict_order=True
        )

    def run_interleaved_1f1b(self, num_chunks: int = 2) -> Dict:
        """
        Execute Megatron-LM-style virtual-stage Interleaved 1F1B schedule.

        Each physical stage is partitioned into `num_chunks` equal virtual chunks
        so total compute work matches GPipe and non-interleaved 1F1B.
        """
        if not isinstance(num_chunks, int) or isinstance(num_chunks, bool) or num_chunks < 1:
            raise ValueError("num_chunks must be a positive integer")

        strict = (num_chunks == 1)
        name = "1F1B" if num_chunks == 1 else f"Interleaved 1F1B (v={num_chunks})"
        return self._execute_schedule(
            self._build_interleaved_1f1b_sequences(num_chunks),
            name,
            num_chunks=num_chunks,
            strict_order=strict,
        )

    def validate_schedule_detailed(self) -> ValidationResult:
        """
        Validate completeness, uniqueness, timestamp integrity, physical-stage
        non-overlap, and all forward/backward dependencies (including comm delay).
        """
        eps = 1e-9
        errors: List[str] = []
        V = self.P * self.num_chunks

        expected = {
            (mb, vs, direction)
            for mb in range(self.M)
            for vs in range(V)
            for direction in ("forward", "backward")
        }

        task_map: Dict[Tuple[int, int, str], Task] = {}

        for task in self.tasks:
            vs = task.stage if task.virtual_stage is None else task.virtual_stage
            expected_p = self._virtual_to_physical(vs)

            if not (0 <= task.microbatch < self.M):
                errors.append(f"Invalid microbatch id {task.microbatch} (expected 0..{self.M - 1})")
                continue
            if not (0 <= task.stage < self.P):
                errors.append(f"Invalid physical stage {task.stage} (expected 0..{self.P - 1})")
                continue
            if not (0 <= vs < V):
                errors.append(f"Invalid virtual stage {vs} (expected 0..{V - 1})")
                continue
            if task.stage != expected_p:
                errors.append(
                    f"Virtual stage {vs} assigned to physical stage {task.stage}, expected {expected_p}"
                )
                continue
            if task.direction not in ("forward", "backward"):
                errors.append(f"Invalid direction '{task.direction}'")
                continue
            if task.start < -eps or task.end <= task.start:
                errors.append(
                    f"Invalid timing for (mb={task.microbatch}, vs={vs}, {task.direction}): "
                    f"[{task.start}, {task.end}]"
                )
                continue

            key = (task.microbatch, vs, task.direction)
            if key in task_map:
                errors.append(f"Duplicate task {key}")
                continue
            task_map[key] = task

        missing = expected - set(task_map.keys())
        extra = set(task_map.keys()) - expected
        if missing:
            errors.append(f"Missing {len(missing)} task(s), e.g. {sorted(missing)[:3]}")
        if extra:
            errors.append(f"Unexpected {len(extra)} task(s), e.g. {sorted(extra)[:3]}")

        # Check no overlap on any physical stage.
        for p in range(self.P):
            stage_tasks = sorted(
                [t for t in self.tasks if t.stage == p],
                key=lambda t: (t.start, t.end),
            )
            for prev_t, curr_t in zip(stage_tasks, stage_tasks[1:]):
                if curr_t.start < prev_t.end - eps:
                    errors.append(
                        f"Overlap on physical stage {p}: "
                        f"(mb={prev_t.microbatch}, {prev_t.direction}, end={prev_t.end:.4f}) vs "
                        f"(mb={curr_t.microbatch}, {curr_t.direction}, start={curr_t.start:.4f})"
                    )

        # Check forward and backward dependencies only when expected tasks exist.
        if not missing and not extra:
            for mb in range(self.M):
                for vs in range(V):
                    fwd = task_map[(mb, vs, "forward")]
                    if vs > 0:
                        prev_fwd = task_map[(mb, vs - 1, "forward")]
                        delay = (
                            self.communication_time
                            if self._virtual_to_physical(vs - 1) != self._virtual_to_physical(vs)
                            else 0.0
                        )
                        required = prev_fwd.end + delay
                        if fwd.start < required - eps:
                            errors.append(
                                f"Forward dependency violated for (mb={mb}, vs={vs}): "
                                f"start={fwd.start:.4f} < required={required:.4f}"
                            )

                    bwd = task_map[(mb, vs, "backward")]
                    if bwd.start < fwd.end - eps:
                        errors.append(
                            f"Local F->B dependency violated for (mb={mb}, vs={vs}): "
                            f"bwd_start={bwd.start:.4f} < fwd_end={fwd.end:.4f}"
                        )
                    if vs < V - 1:
                        next_bwd = task_map[(mb, vs + 1, "backward")]
                        delay = (
                            self.communication_time
                            if self._virtual_to_physical(vs + 1) != self._virtual_to_physical(vs)
                            else 0.0
                        )
                        required = next_bwd.end + delay
                        if bwd.start < required - eps:
                            errors.append(
                                f"Backward dependency violated for (mb={mb}, vs={vs}): "
                                f"start={bwd.start:.4f} < required={required:.4f}"
                            )

        return ValidationResult(
            is_valid=(len(errors) == 0),
            errors=errors,
            checked_tasks=len(self.tasks),
            expected_tasks=len(expected),
            schedule_name=self.last_schedule_name,
        )

    def validate_schedule(self) -> bool:
        return self.validate_schedule_detailed().is_valid

    def metrics(self, schedule_name: str = "Pipeline", comm_events: Optional[int] = None) -> Dict:
        if not self.tasks:
            return {
                "schedule": schedule_name,
                "tasks": [],
                "makespan": 0.0,
                "compute_time": 0.0,
                "total_compute_time": 0.0,
                "utilization_percent": 0.0,
                "idle_time": 0.0,
                "bubble_fraction": 0.0,
                "throughput": 0.0,
                "num_chunks": self.num_chunks,
                "communication_events": 0,
                "communication_time_per_hop": self.communication_time,
            }

        makespan = max(task.end for task in self.tasks)
        compute_time = sum(task.end - task.start for task in self.tasks)
        total_capacity = self.P * makespan
        utilization = 100.0 * compute_time / total_capacity if total_capacity else 0.0
        idle_time = total_capacity - compute_time
        bubble_fraction = idle_time / total_capacity if total_capacity else 0.0
        throughput = self.M / makespan if makespan > 0 else 0.0

        if comm_events is None:
            V = self.P * self.num_chunks
            comm_events = 0
            for vs in range(V - 1):
                if self._virtual_to_physical(vs) != self._virtual_to_physical(vs + 1):
                    comm_events += 2 * self.M

        return {
            "schedule": schedule_name,
            "tasks": self.tasks,
            "makespan": makespan,
            "compute_time": compute_time,
            "total_compute_time": compute_time,
            "utilization_percent": utilization,
            "idle_time": idle_time,
            "bubble_fraction": bubble_fraction,
            "throughput": throughput,
            "num_chunks": self.num_chunks,
            "communication_events": comm_events,
            "communication_time_per_hop": self.communication_time,
        }

    def print_results(self, results: Dict):
        print(f"Schedule: {results['schedule']}")
        print(f"Makespan: {results['makespan']:.2f}")
        print(f"Compute time: {results['compute_time']:.2f}")
        print(f"Utilization: {results['utilization_percent']:.2f}%")
        print(f"Idle time: {results['idle_time']:.2f}")
        if "throughput" in results:
            print(f"Throughput: {results['throughput']:.4f} microbatches/time unit")
        if "communication_events" in results:
            print(f"Inter-stage comm hops: {results['communication_events']}")


if __name__ == "__main__":
    sim = PipelineSimulator(num_stages=4, num_microbatches=8, communication_time=0.0)
    for label, res in [
        ("GPipe", sim.run_gpipe()),
        ("1F1B", sim.run_1f1b()),
        ("Interleaved 1F1B (v=2)", sim.run_interleaved_1f1b(num_chunks=2)),
    ]:
        val = sim.validate_schedule_detailed()
        print(f"\n=== {label} (valid={val.is_valid}) ===")
        sim.print_results(res)
