# What was tested

21 December 2026, Sydney. AP1 world 1 reconstruction from checkpoint 10, the held-out Classic sensor archives, and the separate control and privileged-law continuations in [law demand](../20261220_law_demand/RESULTS.md). Plans precede the corresponding comparisons. [Original questions](PLAN.md) · [Forecast consumer](OUTCOMES.md) · [Prior lives](PRIOR.md) · [Delayed read](STRESS.md) · [Mamba](INSIDE.md) · [Transfer](TRANSFER.md) · [Visual guard](VISUAL.md) · [Forecast location](OUTPUT.md) · [Private replay](SWORD.md).

## Boundary of the claim

These are experiments on captured features and short continuations. No AW1 retraining. No from-scratch learning comparison, release, policy selection, long dream qualification or modification to canonical Saccade. The law-data control is a continuation of AP1 with the physical-only spatial reader, frozen perception and acquisition, and ordinary AP1 losses. Its inputs and learned weights differ from the AP1 reference. The activation archive and measurement code never enter an actor. No held-out simulator labels enter the prediction fits. The diagnostic law classifier alone uses law labels for training, is reported separately, and has no role in the proposed system.

## Eye and motor

[repeat.py](repeat.py) uses the previous paired gaze study's active heads at initialization 9219, the same world and a new shuffle. Each arm receives its chosen fixations. Their final states and their gaze policies are exchanged in both directions to compare like with like. CPU-only [frozen.py](frozen.py) verifies historical action histories, saved logits and eligibility alignment. It perturbs inputs across state rows matched by time and, where indicated, previous command. Its effects measure reliance under interventions that can be unnatural. A previous command is never the current label. [transfer.py](transfer.py) runs the older trained policies on simultaneous observations from the AP1 and continued worlds, always with the newer motor's recorded gaze and demonstrations. The CPU recurrence approximates CUDA rounding. The older sight:goal label refers to an internally predicted displacement, not a supplied task or a requested destination.

## Access to history

A prior-life control starts with the frozen forecast features of the trained control world after each factual action and before the next observation. Every key and query is a learned softmax over eight channels. Store the association of the pre-outcome key and the observed AP1 categorical reward bin. For an eligible set E and query q, the probability read is

```
S = sum over i in E of k_i times one_hot(y_i) transposed
read = (q transposed S) / sum(q transposed S)
```

An empty set gives the zero vector. This is exactly the normalized read with scalar weights q·k_i. The F32 table is 8 × 256 or 8 KiB before the delay queue, one per world. The implementation takes a square-root embedding of frequencies scaled by the square root of the number of bins, with a small constant for stability. A linear, SiLU, linear residual sees the normalized query feature and the embedded read. Its final matrix and bias start at zero. The no-history comparison has the same residual, always with zero evidence. The pooled control averages the exact same earlier values. It does not form a learned content address.

[prior.py](prior.py) allows only completed lives. [scan.py](scan.py) includes earlier transitions of the same life as well. Target at observation t+1 after action t uses observed outcomes through t−5, hence action rows through t−6. At a signalled reset, pending completed transitions from the old life are admitted. All memory resets at a new world. An artificial cut at the life boundary or a denial of all evidence changes only availability. The batched scan checks against a single-step loop at float precision, including gradients and future perturbations. The main descriptive comparisons use 12 passes at six worlds per update, full credit and a truncated variant. Full credit here recomputes the entire history with fixed weights within an update. It does not simulate stale addresses while the model changes. In [disrupt.py](disrupt.py) a wrong previously completed life is available only through the donor's same elapsed time. Its matched-damage analysis uses 94 of 96 recipients. Donors can recur, making those intervals descriptive.

## Recurrent and output checks

[inside.py](inside.py) caches the first three frozen mixers' factual hidden states, omits terminal states with no legal command and preserves the reset before the next legal observation. It injects the residual on the action token before mixer four, executes the three remaining real Mamba mixers, and uses the frozen reward head and continuation conditional on the actual reward. A recurrent control omits past evidence. A pooled candidate omits learned addressing. The fit updates only the reader. The replay with the adapter disabled checks the full native log scores, with small errors due to half-precision storage and re-chunking. [output.py](output.py) adds the same type of residual to the forecast feature after Mamba, immediately before the two original heads. Its own keys and queries are learned at that boundary. The early 12-pass calibration applied a correction to logits and used only reward. The two consumer checks instead use the existing one-step joint score.

All consumer tests use three passes with 12 concurrent worlds, 128-transition chunks, a short final chunk, ordinary per-transition objective, no oversampling, and the same 216/96 world split. A short last update therefore has relatively high weight. Earlier state carries across updates detached. During an actual read, new keys reflect the updated weights and previously stored keys keep their original encoding. We use the same first seed for the direct comparison, plus two additional output fits. A query can receive gradients from a read long after the writer has lost its gradient. Only completed transitions are visible. The 96 transfer worlds have disjoint map hashes and a different distribution. Their variable laws concern yields. We do not equate their aggregate forecast benefit to learning those yields.

Intervals resample entire worlds 10,000 times, preserving paired rows. The primary memory comparisons use two-sided 97.5% intervals. Scores in nats are higher when their log probability is higher. Tables of positive losses reverse this sign. The same DEV maps were used in multiple prior experiments. The subsequent comparisons are not independent replications of pretraining. Seed variation is reported separately where available.

## Private replay and engineering checks

[recovery.py](recovery.py) reproduces AP1's archived reconstruction and real-token species classifications exactly. Interventions use a fixed sequence of four reconstructed observations in each eight under true actions, fixations and poses. For the first subsequent prediction the input is pure noise and the model estimates the clean percept once. Clean temporal inputs, clean belief tokens, clean pre-observation record or clean place replies can be restored one at a time, keeping the other inputs at their corrupted values. This measures path sensitivity. It is neither a full sampler nor a direct measure of a trained recovery algorithm. The entity use case requires a continuing simulator slot in consecutive observations. We score exact-cell classification as well as token error. [visibility.py](visibility.py) additionally breaks slot continuity on implausible position jumps and resets.

[bench.py](bench.py) estimates the incremental cost of extra gradient work. AP1 receives a normal update. The denoiser's student outputs on selected fine-grid rows are detached. Private copies of the incoming carry, prefix and true observations give matched real and reconstruction replays. Only unmodified targets following replacements are scored. We measure the private forward and backward and discard their gradients before the normal AP1 update, preserving the same trajectory for the cost comparisons. This is not a trained Sword arm. The shared baseline includes capture overhead. Neither the sparse exposure nor the total effective loss weight matches a dense rollout. The first 256-step smoke exceeded a 4.23 GiB process limit by holding all outgoing microbatches. The repaired version commits real microbatches immediately and retains only the needed incoming lanes. The 64-step series includes a slow update. Report both mean and median. The engineering measurement excludes release, evaluation, hardware contention and future architectural changes.

## Reproduction in this checkout

Use a clean private run directory and the same local archives. The anonymous scratch includes model checkpoints, traces and deterministic feature arrays. Job scripts place completion markers in this experiment only. Do not reuse a marker from a different revision.

```bash
D=artifacts/experiments/20261221_ap1_decision
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$D/run"
for f in frozen transfer visibility scale; do .venv/bin/python "$D/$f.py"; done
.venv/bin/python "$D/outcomes.py" prepare
for job in ap1 memory sword stress inside alternate output; do bash "$D/$job.sh" || break; done
.venv/bin/python "$D/final_check.py"
.venv/bin/python "$D/chart.py"
.venv/bin/python "$D/audit.py"
```

Data and previous large checkpoints are deliberately outside Git. All reports and paired core outcomes are available without regenerating them.

[final_check.py](final_check.py) tests two more controls on the candidate forecast read. In one it makes the current query uniform. In the other it breaks key/outcome pairing within donor lives only after each such life is complete. Mean log-score disagreement between the parallel measurement and chronological scoring was under 9e-8 nats. It also times the incremental adapter and gradient work on the existing forecast head. Those figures omit optimizer maintenance, feature generation and integration.

The [scale trial](scale.py) used 8,192 sampled raw TRAIN observations and verified byte equality after decompression. Its projection includes actual recorded observations, before the full storage requirements of the new acquisition and evaluation jobs. [audit.py](audit.py) checks episode totals, stage timing checks, checkpoints and active stream masks. Tables keep extra precision in paired totals.

For cache regeneration after scratch removal, [rebuild.py](rebuild.py) reconstructs the intermediate state arrays from the local frozen checkpoints and factual archives. It performs no optimization. A full repeat should use a fresh run directory as above.

At the end, the 37 state, lower-block and action-prior .npy matrices produced by this experiment were released after verification, saving 4.29 GiB. Source materials, per-example scores, the small fitted adapters and raw outcome summaries remain. Scoring and CPU checks were run as separate script processes to isolate the experimental module patches.
