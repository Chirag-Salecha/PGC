"""
PipeOpt — Offline Interactive Streamlit Dashboard

Launch command:
    streamlit run app.py

All values originate from actual simulator runs, analytical models, or real
saved/live single-GPU measurements. Never uses placeholder data or network calls.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.distributed.pipeline_executor import detect_hardware_capabilities
from src.schedulers.memory_analysis import (
    analyze_activation_memory,
    analyze_activation_memory_units,
)
from src.schedulers.microbatch_optimizer import optimize_microbatches_detailed
from src.schedulers.pipeline_simulator import PipelineSimulator
from src.schedulers.stage_balancer import compare_balanced_vs_unbalanced

st.set_page_config(page_title="PipeOpt | Pipeline Lab", page_icon="⚡", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1450px;}
    .hero {padding: 1.35rem 1.7rem; border-radius: 16px;
           background: linear-gradient(115deg,#0f172a 0%,#1e3a8a 55%,#0f766e 100%);
           color: white; margin-bottom: 1.1rem;}
    .hero h1 {font-size: 2.2rem; margin: 0 0 .3rem 0; color: white;}
    .hero p {font-size: 1rem; opacity: .92; margin: 0;}
    </style>
    <div class="hero">
      <h1>⚡ PipeOpt — Adaptive Microbatch &amp; Pipeline Scheduling</h1>
      <p>KLE Technological University · Parallel &amp; GPU Computing · Offline Interactive Lab</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar configuration
st.sidebar.title("Pipeline Configuration")
algo_choice = st.sidebar.selectbox(
    "Primary schedule",
    ["GPipe", "1F1B", "Interleaved 1F1B"],
    index=2,
)
num_chunks = st.sidebar.slider(
    "Virtual chunks (Interleaved 1F1B)",
    min_value=1,
    max_value=4,
    value=2,
    disabled=(algo_choice != "Interleaved 1F1B"),
)
stages = st.sidebar.slider("Pipeline stages (P)", 2, 8, 4)
microbatches = st.sidebar.slider("Microbatches (M)", 1, 32, 8)
comm = st.sidebar.slider("Communication delay (units/hop)", 0.0, 0.8, 0.0, 0.05)
timing_mode = st.sidebar.selectbox("Stage timing profile", ["Balanced", "One slower stage"])
slow_stage = st.sidebar.selectbox(
    "Slow stage index",
    list(range(stages)),
    index=min(2, stages - 1),
    disabled=(timing_mode == "Balanced"),
)
slow_factor = st.sidebar.slider(
    "Slow-stage multiplier",
    1.25,
    4.0,
    2.0,
    0.25,
    disabled=(timing_mode == "Balanced"),
)
activation_mb = st.sidebar.number_input(
    "Modeled activation size (MB/microbatch)",
    min_value=1.0,
    max_value=256.0,
    value=16.0,
    step=1.0,
)

fwd_times = [1.0] * stages
bwd_times = [1.0] * stages
if timing_mode == "One slower stage":
    fwd_times[slow_stage] *= slow_factor
    bwd_times[slow_stage] *= slow_factor


def _run_all_schedules(P, M, fwd, bwd, comm_delay, v):
    out = {}
    for label in ["GPipe", "1F1B", "Interleaved 1F1B"]:
        sim = PipelineSimulator(P, M, forward_times=fwd, backward_times=bwd, communication_time=comm_delay)
        if label == "GPipe":
            res = sim.run_gpipe()
        elif label == "1F1B":
            res = sim.run_1f1b()
        else:
            res = sim.run_interleaved_1f1b(num_chunks=v)
        val = sim.validate_schedule_detailed()
        out[label] = {
            "result": res,
            "validation": val,
            "raw_peaks": analyze_activation_memory(res, P, verbose=False),
            "norm_peaks": analyze_activation_memory_units(res, P),
        }
    return out


sim_data = _run_all_schedules(stages, microbatches, fwd_times, bwd_times, comm, num_chunks)
hw_caps = detect_hardware_capabilities()

tabs = st.tabs([
    "A. Overview",
    "B. Scheduling Demo",
    "C. Memory Analysis",
    "D. Microbatch Optimizer",
    "E. GPU Benchmark",
    "F. Results & Reports",
])

# ---------------------------------------------------------------------------
# Section A: Project Overview
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Project Overview & Active Hardware")
    st.write(
        "**PipeOpt** combines discrete-event multi-stage pipeline simulation (GPipe, non-interleaved 1F1B, "
        "and Megatron-LM-style Interleaved 1F1B), analytical memory modeling, real PyTorch CUDA memory "
        "profiling, adaptive microbatch optimization under memory budgets, stage-balancing analysis, and "
        "multi-model single-GPU benchmarking."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CUDA Available", "Yes" if hw_caps["cuda_available"] else "No")
    c2.metric("Physical GPUs", hw_caps["gpu_count"])
    c3.metric("PyTorch", hw_caps["pytorch_version"])
    c4.metric("Multi-GPU Pipeline", "Ready" if hw_caps["multi_gpu_pipeline_supported"] else "1 GPU (Simulated)")

    if hw_caps["gpus"]:
        st.dataframe(pd.DataFrame(hw_caps["gpus"]), use_container_width=True, hide_index=True)

    st.info(
        "**Scientific honesty note:** Multi-stage pipeline schedules are **simulated**. "
        "Analytical memory figures are **modeled**. CUDA throughput and memory values from `memory_comparison.csv` "
        "and benchmark CSVs are **measured on real single-GPU hardware**. Real multi-GPU execution requires >= 2 physical GPUs."
    )

# ---------------------------------------------------------------------------
# Section B: Scheduling Demonstration
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader(f"Interactive Schedule Timeline — {algo_choice} (Simulated)")
    selected_entry = sim_data[algo_choice]
    r = selected_entry["result"]
    vr = selected_entry["validation"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Makespan", f"{r['makespan']:.2f}")
    k2.metric("Utilization", f"{r['utilization_percent']:.1f}%")
    k3.metric("Idle / Bubble", f"{r['idle_time']:.2f}")
    k4.metric("Comm Hops", r["communication_events"])
    k5.metric("Validation", "PASSED" if vr.is_valid else "FAILED")

    tasks = r["tasks"]
    max_t = max((t.end for t in tasks), default=1.0)
    clock = st.slider("Simulation clock", 0.0, float(max_t), float(max_t), 0.1)

    rows = []
    for t in tasks:
        status = "Completed" if t.end <= clock else ("Running" if t.start <= clock < t.end else "Waiting")
        label = (
            f"{t.direction[0].upper()}{t.microbatch}"
            if r.get("num_chunks", 1) == 1
            else f"{t.direction[0].upper()}{t.microbatch}.c{t.chunk}"
        )
        rows.append({
            "Stage": f"Stage {t.stage}",
            "Start": t.start,
            "Finish": t.end,
            "Operation": label,
            "Direction": t.direction.title(),
            "Microbatch": t.microbatch,
            "Chunk": t.chunk,
            "Status": status,
        })
    df_tl = pd.DataFrame(rows)
    fig = px.timeline(
        df_tl,
        x_start="Start",
        x_end="Finish",
        y="Stage",
        color="Status",
        text="Operation",
        hover_data=["Direction", "Microbatch", "Chunk", "Start", "Finish"],
        category_orders={"Stage": [f"Stage {i}" for i in reversed(range(stages))]},
        color_discrete_map={"Completed": "#16a34a", "Running": "#f59e0b", "Waiting": "#64748b"},
    )
    fig.add_vline(x=clock, line_dash="dash", line_color="#ef4444")
    fig.update_traces(textposition="inside", insidetextanchor="middle")
    fig.update_layout(height=max(380, stages * 90), xaxis_title="Simulation time (abstract units)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Side-by-side Comparison (Simulated)")
    comp_rows = []
    for label, entry in sim_data.items():
        x = entry["result"]
        comp_rows.append({
            "Schedule": x["schedule"],
            "Makespan": round(x["makespan"], 2),
            "Utilization (%)": round(x["utilization_percent"], 2),
            "Idle Time": round(x["idle_time"], 2),
            "Comm Hops": x["communication_events"],
            "Sum Peak Activations (norm)": round(sum(entry["norm_peaks"].values()), 2),
            "Valid": "PASSED" if entry["validation"].is_valid else "FAILED",
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    if timing_mode == "One slower stage":
        bal = compare_balanced_vs_unbalanced(fwd_times, bwd_times, microbatches, comm, algo_choice)
        st.caption(
            f"Simulated stage balancing (equal total compute): makespan {bal['unbalanced']['makespan']:.2f} → "
            f"{bal['balanced']['makespan']:.2f} ({bal['speedup']:.2f}x speedup)."
        )

# ---------------------------------------------------------------------------
# Section C: Memory Analysis
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Modeled Activation Retention & Measured GPU Memory")
    mem_rows = []
    for label, entry in sim_data.items():
        for s, units in entry["norm_peaks"].items():
            mem_rows.append({
                "Schedule": entry["result"]["schedule"],
                "Stage": f"Stage {s}",
                "Normalized Peak Activations": units,
                "Modeled Activation Memory (MB)": round(units * activation_mb, 2),
            })
    df_mem = pd.DataFrame(mem_rows)
    f_mem = px.bar(
        df_mem,
        x="Stage",
        y="Modeled Activation Memory (MB)",
        color="Schedule",
        barmode="group",
        title=f"Modeled Peak Activation Memory per Stage ({activation_mb:.1f} MB assumed per microbatch)",
    )
    st.plotly_chart(f_mem, use_container_width=True)

    st.markdown("#### Measured vs Modeled GPU Memory (`results/memory_comparison.csv`)")
    mem_csv = ROOT / "results" / "memory_comparison.csv"
    if mem_csv.exists():
        df_cmp = pd.read_csv(mem_csv)
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)
        f_cmp = px.bar(
            df_cmp.melt(
                id_vars=["microbatch_size"],
                value_vars=["modeled_total_mb", "measured_peak_allocated_mb", "measured_peak_reserved_mb"],
                var_name="Metric",
                value_name="Memory (MB)",
            ),
            x="microbatch_size",
            y="Memory (MB)",
            color="Metric",
            barmode="group",
            title=f"Modeled Total vs Measured CUDA Memory ({df_cmp['gpu_name'].iloc[0]})",
        )
        st.plotly_chart(f_cmp, use_container_width=True)
    else:
        st.warning("Run `python run_demo.py --quick` to generate `results/memory_comparison.csv`.")

# ---------------------------------------------------------------------------
# Section D: Microbatch Optimizer
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Adaptive Microbatch Optimizer (Modeled Memory Budget)")
    col1, col2 = st.columns(2)
    with col1:
        budget = st.slider("Per-stage memory budget (MB)", 16, 512, 96, 16)
    with col2:
        cand_list = st.multiselect("Candidate microbatch counts", [1, 2, 4, 8, 16, 32], default=[1, 2, 4, 8, 16, 32])

    if cand_list:
        rep = optimize_microbatches_detailed(
            num_stages=stages,
            activation_mb=activation_mb,
            memory_budget_mb=float(budget),
            candidates=cand_list,
            forward_times=fwd_times,
            backward_times=bwd_times,
            communication_time=comm,
            schedule=algo_choice,
            num_chunks=num_chunks,
        )
        df_opt = pd.DataFrame(rep["candidates"])
        df_opt["Status"] = df_opt["feasible"].map({True: "FEASIBLE", False: "REJECTED"})
        st.dataframe(
            df_opt[["microbatches", "makespan", "memory", "headroom_mb", "utilization", "throughput", "Status", "rejection_reason"]],
            use_container_width=True,
            hide_index=True,
        )
        if rep["selected"]:
            st.success(rep["explanation"])
        else:
            st.error(rep["explanation"])
    else:
        st.warning("Select at least one candidate microbatch count.")

# ---------------------------------------------------------------------------
# Section E: GPU Benchmarking
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Single-GPU Benchmarking (Measured)")
    if hw_caps["cuda_available"]:
        st.success(f"Detected GPU: {hw_caps['gpus'][0]['name']} (CUDA {hw_caps['cuda_version']})")
        if st.button("Run Quick Live GPU Benchmark (MLP, 1 trial)", type="primary"):
            with st.spinner("Running PyTorch CUDA benchmark..."):
                from src.benchmarks.gpu_microbatch_repeated import run_repeated_benchmark
                out_dir = ROOT / "results" / "experiments" / "dashboard_live"
                run_repeated_benchmark(
                    output_dir=out_dir,
                    sizes=[16, 32, 64, 128],
                    trials=1,
                    effective_batch_size=128,
                    epochs=1,
                    num_samples=2048,
                )
            st.success("Live GPU benchmark finished!")
    else:
        st.warning("No CUDA GPU detected — displaying previously saved CSV results only.")

    candidate_csvs = [
        ("Live Dashboard Run", ROOT / "results" / "experiments" / "dashboard_live" / "gpu_microbatch_repeated_summary.csv"),
        ("Latest Quick Demo Run", ROOT / "results" / "experiments" / "demo_quick" / "gpu_microbatch_repeated_summary.csv"),
        ("Recorded RTX 3050 Baseline", ROOT / "results" / "rtx3050" / "gpu_microbatch_repeated_summary.csv"),
        ("Recorded RTX 5060 Ti Run", ROOT / "results" / "rtx5060ti" / "gpu_microbatch_repeated_summary.csv"),
    ]
    available = [(label, p) for label, p in candidate_csvs if p.exists()]
    if available:
        choice = st.selectbox("Select benchmark dataset", [label for label, _ in available])
        sel_path = dict(available)[choice]
        df_gpu = pd.read_csv(sel_path)
        st.dataframe(df_gpu, use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                px.bar(df_gpu, x="microbatch_size", y="mean_throughput", title="Mean Throughput (samples/s)"),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                px.line(df_gpu, x="microbatch_size", y="mean_peak_memory_mb", markers=True, title="Peak Allocated Memory (MB)"),
                use_container_width=True,
            )
    else:
        st.info("No GPU benchmark CSV files found yet.")

# ---------------------------------------------------------------------------
# Section F: Results & Reports
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Generated Graphs & Experiment CSVs")
    graphs_dir = ROOT / "graphs"
    if graphs_dir.exists():
        pngs = sorted(graphs_dir.glob("*.png"))
        if pngs:
            chosen_png = st.selectbox("Inspect generated graph", [p.name for p in pngs])
            st.image(str(graphs_dir / chosen_png), use_container_width=True)
        else:
            st.info("No graphs in `graphs/` yet. Run `python run_demo.py --quick`.")
    else:
        st.info("`graphs/` directory not found yet. Run `python run_demo.py --quick`.")

    model_csv = ROOT / "results" / "experiments" / "model_comparison.csv"
    if model_csv.exists():
        st.markdown("#### Multi-Model GPU Benchmark (`results/experiments/model_comparison.csv`)")
        st.dataframe(pd.read_csv(model_csv), use_container_width=True, hide_index=True)
