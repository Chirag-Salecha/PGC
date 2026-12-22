# PipeOpt — Algorithms & Mathematical Formulations

## 1. GPipe Scheduling
With $P$ physical stages and $M$ microbatches, each stage executes all $M$ forward passes followed by all $M$ backward passes:
- Forward dependency: $F(m, p)$ waits for $F(m, p-1) + c$ (for $p > 0$).
- Backward dependency: $B(m, p)$ waits for $F(m, p)$ and $B(m, p+1) + c$ (for $p < P-1$).
- Peak retained activations per stage (uniform times, $c = 0$): $M$. Total across stages: $P \cdot M$.

## 2. Simplified Non-Interleaved 1F1B
Each stage $p \in \{0, \dots, P-1\}$ executes three phases:
1. **Warm-up:** $\min(P - p - 1, M)$ forward passes.
2. **Steady state:** alternate 1 forward and 1 backward pass for $M - \text{warmup}$ iterations.
3. **Drain:** execute the remaining backward passes.

For uniform stage times ($c = 0$):
- Makespan matches GPipe: $2(M + P - 1)$.
- Pipeline utilization: $\frac{M}{M + P - 1}$.
- Peak retained activations on stage $p$: $\min(P - p, M)$, bounded independently of $M$ when $M \ge P$. Total across stages (when $M \ge P$): $\frac{P(P+1)}{2}$ (e.g., $10$ for $P=4$ vs $4M$ for GPipe).

## 3. Interleaved 1F1B (Virtual Pipeline Stages)
Following Megatron-LM [4], each physical device $p$ hosts $v$ virtual stages (`num_chunks`), yielding $V = P \cdot v$ virtual stages mapped round-robin:
$$\text{physical}(vs) = vs \bmod P, \qquad \text{chunk}(vs) = \lfloor vs / P \rfloor$$
To preserve equal total compute work with GPipe and 1F1B:
$$F^{\text{virtual}}_{p} = \frac{F_p}{v}, \qquad B^{\text{virtual}}_{p} = \frac{B_p}{v}$$
Communication delay $c$ is applied only across distinct physical devices ($\text{physical}(vs) \neq \text{physical}(vs \pm 1)$).
Microbatches are grouped in batches of size $P$ so forwards traverse chunks $0 \to v-1$ and backwards traverse $v-1 \to 0$.
- **Bubble reduction (ideal, $c = 0$, $M$ multiple of $P$):** bubble time shrinks by a factor of $v$ (verified in PipeOpt for $P=4, M=8$: idle time drops from $24.0 \to 12.0$ at $v=2$ and $6.0$ at $v=4$).
- **Communication trade-off:** cross-device transfers increase by roughly $v\times$, so when $c$ is high, interleaving can worsen makespan compared to GPipe/1F1B.

## 4. Analytical Memory Model
Per stage (assuming evenly sharded parameters $N_p = N / P$, byte width $b$):
- **Parameters:** $M_{\text{param}} = N_p \cdot b$
- **Gradients:** $M_{\text{grad}} = N_p \cdot b$
- **Optimizer states:** $M_{\text{opt}} = k \cdot N_p \cdot \max(b, 4)$, where $k=2$ for Adam/AdamW, $k=1$ for SGD+momentum, $k=0$ for SGD
- **Activations:** $M_{\text{act}} = \max_p \left(\text{peak\_chunks}_p / v\right) \cdot A_{\text{mb}}$
- **Temporary buffers (heuristic):** $M_{\text{temp}} = 0.10 \cdot (M_{\text{act}} + M_{\text{grad}})$

## 5. Alpha-Beta Communication Latency Model
$$t_{\text{comm}}(\text{bytes}) = \alpha + \frac{\text{bytes}}{\beta}$$
Implemented in `estimate_communication_time_ms()`, where $\alpha$ is startup latency (ms) and $\beta$ is effective interconnect bandwidth (GB/s).

## 6. Budget-Constrained Microbatch Optimization
$$\max_{M \in \mathcal{C}} \; \frac{M}{\text{makespan}(M)} \qquad \text{s.t.} \qquad M_{\text{stage}}(M) \le B_{\text{mem}}$$
Feasible candidates are ranked by throughput, then utilization, then lowest peak memory. Over-budget candidates are explicitly rejected with reasons.

## 7. Stage Balancing (Contiguous DP Partitioning)
Given sequential layer costs $[c_0, \dots, c_{n-1}]$ and $P$ stages, dynamic programming finds contiguous stage boundaries minimizing the maximum stage cost $\max_p \sum_{i \in S_p} c_i$, preserving layer order required by pipeline parallelism.
