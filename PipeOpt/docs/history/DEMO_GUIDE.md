# PipeOpt demo guide

## Before the review (do this a day early)
1. Copy `demo.py` into the project root (next to `README.md`).
2. In WSL:
   ```bash
   cd /mnt/c/Users/dell/PipeOpt
   source .venv-linux/bin/activate
   nvidia-smi
   python demo.py
   ```
3. Check that step 0 says `CUDA available: True` and that step 8 finishes. Plug in the charger and close other GPU apps.

## On the day
| Command | When to use |
|---|---|
| `python demo.py --pause` | Main demo; press Enter between steps |
| `python demo.py --pause --open` | Also opens the graphs at the end |
| `python demo.py --skip-gpu` | Backup if the GPU misbehaves |
| `python demo.py --stages 3 --microbatches 6` | If faculty ask you to change values |

`--stages` and `--microbatches` affect steps 1–6 only. The optimizer, graphs and GPU benchmark keep their original settings. New output goes to `results/demo/` (replaced on each run; not in `.gitignore`).

## Step by step: meaning and what to say

**0. Dependencies and tests.** `OK` means both unit tests passed.
> “First we check the environment and run our tests.”

**1. Configuration.** A stage is a part of the model; a microbatch is a slice of a batch.
> “We simulate 4 stages and 8 microbatches. Each operation takes one time unit.”

**2. GPipe.** Each row is one stage’s order of work. F = forward, B = backward.
> “GPipe finishes all forward passes before starting backward passes.”

**3. 1F1B.** After warm-up, a stage alternates forward and backward.
> “Our simplified, non-interleaved 1F1B starts backward work earlier.”

**4. Comparison.** Default: makespan 22, utilization 72.73%, idle 24 for both. Utilization = 64 / (4 × 22).
> “With equal stage times and no delay, both take the same time. With a slow stage 1F1B was a little faster (52 vs 54), and with delay 0.5 it was slower (30 vs 25).”

**5. Validation.** PASSED means all tasks exist once, stages never overlap and dependencies hold. The corrupted copy must be REJECTED.
> “To show the validator really checks, we break one schedule on purpose.”

**6. Activation memory (modeled).** GPipe retains 8 per stage; 1F1B retains 4, 3, 2, 1. At an assumed 16 MB each, the sums are 512 MB and 160 MB.
> “This is where 1F1B helps: fewer activations are held. These are estimates, not GPU readings.”

**7. Modeled optimizer.** Rejects candidates above the per-stage budget, then picks the highest microbatches per time unit. 96 MB selects 32; 32 MB selects 2.
> “A tighter memory budget forces a smaller microbatch count.”

**8. GPU benchmark (measured).** Throughput = samples per second. Read your own numbers from today’s table; they will differ from the recorded ones.
> “This is a real run on one RTX 3050. It measures gradient accumulation, not a multi-GPU pipeline.”

If it did not run, say so and show the recorded results as earlier measurements.

**9. Hardware-aware optimizer.** Uses the saved CSV. 48 MB: nothing fits. 52 MB: microbatch 128 (34,166.69 samples/s, 49.20 MB).
> “This one selects from measurements we recorded earlier.”

**10. Outputs.** CSV tables and graphs. In the timeline, blue is forward and orange is backward.
> “All results are saved so they can be checked.”

## Likely faculty questions
**Did you implement multi-GPU pipeline parallelism?**
No. Multi-stage execution is simulated. The real benchmark uses one GPU.

**What is a pipeline bubble?**
Time when a stage is idle because it is waiting for its input or gradient.

**Why is 1F1B not always faster?**
It mainly reduces retained activations. Its speed depends on stage times and delays, and our version is simplified.

**What does “non-interleaved” mean?**
Each stage is one contiguous block of the model on one device; a device does not hold several separate chunks.

**What does the validator not check?**
It checks completeness, overlap and dependencies. It does not check that the order follows the GPipe or 1F1B policy, or that each duration matches the configured time.

**Why are modeled and measured memory so different?**
The model counts activations at an assumed 16 MB each. The GPU figure is PyTorch’s peak allocation for a small MLP, including its data and weights.

**Why did microbatch 128 win?**
It needs one forward and backward per batch. Smaller sizes need more steps, which adds overhead on this small model.

**Why does the modeled optimizer favor 32 while the GPU favors 128?**
They measure different things. 32 is a number of microbatches in the simulator; 128 is samples per microbatch on the GPU.

**What is a limitation of the modeled optimizer?**
Time per microbatch stays fixed as the count grows, so it models more work, not one batch cut into smaller pieces. Its memory estimate also uses a fixed activation size.

**How would you extend it?**
Run real stages on multiple GPUs, measure stage times to feed the simulator, and test larger models.
