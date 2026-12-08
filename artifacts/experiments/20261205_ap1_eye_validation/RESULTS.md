# Checkpoint validation of the AP1 gaze handoff

## Paired handoff and persistent learning

The earliest archived P1.5 checkpoint is after 2.56M frames, beyond the proposed 1.024M LR warm-up. The mature checkpoint is the 3,000-update strictly-past-glimpse continuation used by the previous eye work. These worlds stayed frozen. Their comparison changes both age and the trained temporal route, so the within-world schedule contrast is the evidence.

For each checkpoint, a common uniform-acquisition bootstrap scored four randomized crops at 603 sites and fitted the shared score head for 700 updates. The three subsequent policies selected actual sharp crops on 96 disjoint training clips. Every round gave each arm the same 210, 207, 210 and 207 labelled sites respectively and 160 head updates, with paired actions, targets and noise. The current head selected each clip's gaze. The arms used uniform roll-in, an 80% learned mixture from round one, and a ramp of 20%, 40%, 60%, 80%. All finalists used the same 80%-learned mixture on the held-out natural and event replays. Future predictions use independent real next-frame fine probes. There are 64 test clips in each panel.

| Held-out contrast, ramp minus abrupt | Earliest P1.5 | Mature continuation |
|---|---:|---:|
| Natural future fine score, nats / RGB value | +0.00049 [−0.00025, +0.00127] | +0.00041 [−0.00089, +0.00167] |
| Negative-anchor reward score, nats | +0.035 [−0.111, +0.175] | −0.063 [−0.148, +0.004] |
| Natural moving-hostile reacquisition, points | +2.55 [+0.64, +6.19], 26 opportunities | −6.54 [−20.46, +6.78] |
| Largest single-window share of looks during training rounds | 24.35% → 11.00% | 33.07% → 20.18% |

The ramp limits concentration during the transition. It does not yield a consistent final prediction gain. The first checkpoint's ramp improved natural fine score by +0.01596 [+0.01368, +0.01834] over uniform. At the mature checkpoint the same change was +0.00029 [−0.00094, +0.00153]. All three learned heads on the mature world gave negative-point-estimate reward changes at selected negative anchors versus the old chooser. The abrupt arm was −0.062 [−0.121, −0.012], and the ramp −0.125 [−0.237, −0.033]. This is a regression to keep in the decision.

The final mature ramp head also loses rare reward prediction in the archived fixed-state panel, −0.045 [−0.087, −0.008] versus the chooser. The original learned eye, on the same cache-free features, gains +0.037 [+0.0002, +0.082]. Matching the two score scales and reselecting temperature on the archived validation tape does not rescue the ramp head (−0.075 [−0.124, −0.033]). This makes the mature problem more than a compounding gaze-history effect or a simple output-temperature mismatch.

## Canonical four-place-store integration

The four learned stores were loaded from the 3,000-update checkpoint and mapped to canonical Saccade. The integration splice enabled AP1's strictly-past glimpse route and removed the historical chooser forecast together with its harmonizer group. These are checkpoint continuations under the prototype, not resumed AP1-from-scratch runs. The memory's regular reads and writes run through the real world loss. On labelled microbatches, the scorer uses detached factual per-cell place values from the same forward and rebuilds the compact native temporal prefix. It moves the same raw read values to each alternative crop and gives each crop its own Mamba and native temporal branch. Labels finish before the world optimizer changes weights.

Across 18 actual interventions at times 14, 23 and 32, re-placing shared values was bit-equal to separately running each branch at the source frame and its successor, for all four stores. Later reads diverge after the write delay, which establishes both that the intervention mattered and the scope of sharing. Branch swapping passed the matched-score tolerance in the optimizer smoke. The head's next update after restoring its weights, optimizer and RNG was bit-equal in that smoke. Whole production-run resume was outside that head check.

At 16 streams × 64 steps, 9 updates per arm, the five post-ramp updates averaged 2.593 s under uniform gaze and 3.023 s with learned gaze, including the live sparse labels and head updates. This is +16.6%. Peak CUDA allocated rose from 3.70 to 3.81 GiB. All physical episode, action and reward tape hashes match between arms. The first update used identical uniform gaze and G1 was bit-equal. The first 256-step attempt hit a 1.31 GiB record allocation before label scoring. The next test tiles the gaze record while carrying the same recurrence and explicitly checks the resulting decisions.

The 32-frame gaze-record tiling eliminated the 256-step allocation failure. The untiled and tiled computations returned bit-equal policy tensors and every sampled fixation on three matched 64-step chunks (3,072 looks). The tiled implementation preserves the absolute time, record state and Mamba state at the boundary. Both long-chunk arms completed all nine ordinary optimization updates. The head restart and branch checks passed at both shapes. The first 256-step G1 values were within 1.2e-7 under uniform acquisition rather than bit-equal across the separate processes.

| 16 streams, five post-ramp updates | Uniform | Adaptive gaze + fresh labels | Overhead | Adaptive peak CUDA allocation |
|---|---:|---:|---:|---:|
| 64 steps | 2.593 s | 3.023 s | +16.6% | 3.81 GiB |
| 256 steps | 9.677 s | 11.728 s | +21.2% | 3.54 GiB |

Extrapolating equal 12.8M-frame halves with these short-run warm means gives 17.40 h uniform versus 20.68 h learned, +3.27 h or +18.8%. This is a schedule-weighted projection of the checkpoint continuation, not a training log for a full AP1 run. The labelled update computes 16 four-alternative sites. Its steady scoring plus head fit is around 0.13 s on either chunk shape. The 64-step smoke's first optimizer attempt was fixed by removing the retired G5 from both the model head and the harmonizer; the recorded timing excludes that aborted attempt.

## What the retained-label control changes

The single-window spike is a transition effect. The mature prediction deficit also has a supervision effect. In a repeat with the same warm bootstrap and AdamW budget, retaining recent older labels alongside fresh labels recovered +0.00143 [+0.00022, +0.00263] natural fine log score over fresh-only updates. It recovered the bootstrap-level point estimate. Negative-anchor reward improved by +0.090 [−0.014, +0.217] against fresh-only updates and was +0.013 [−0.088, +0.129] against uniform. The independently trained original head, run on the same cache-free path, scored +0.097 [−0.013, +0.224] against uniform on those anchors. The buffer removes evidence of a large loss in this repeat but gives no reliable rare-event advantage.

The narrow 603-site bootstrap had 33 negative examples. Subsequent 210/207/210/207-site rounds gave 22/16/21/16 negative examples. In the previous frozen count-matched audit, a 512-site cohort with 126 negatives gained +0.040 nats [ +0.012, +0.072] over an equally large cohort with five negatives. The independent broad-bootstrap follow-up holds the bootstrap size at 603 and includes 150 negatives. It uses the existing archived four-look labels on the same mature predictor. The reduced update budget and retained bootstrap half-batches are tested together against the broad-bootstrap head and fresh-only updates.

On 64 new natural clips, broad-bootstrap fresh-only updates gained +0.00186 [+0.00072, +0.00303] fine nats/RGB against the chooser, and the replay variant gained +0.00114 [−0.00006, +0.00239]. On 64 new negative anchors the replay variant scores +0.050 [−0.040, +0.131] against uniform, −0.021 [−0.114, +0.060] against the chooser and −0.011 [−0.100, +0.061] against the original learned eye. Its change against its own broader bootstrap is −0.003 [−0.037, +0.030]. The revised recipe gives a more promising starting point than the narrow recent-only tutor. The independent reward test remains too wide to certify parity or a benefit from continuing the head. Keep recent-only publishing off the launch recommendation.

## Credit scorer equivalence

Two mature reference requests and four alternatives per request reproduce the original scorer's reward and image scores bit for bit when the branch batch shape, crops, conditioning and all noise are matched. The earlier comparison against the original 49-look layout produced maximum absolute changes of 0.00113 and 0.06525 in reward and fine log score respectively. Matching the execution shape resolves that discrepancy. Comparisons of fitted heads and strategies use common layouts within each evaluation. The small parity smoke shows scorer equivalence under matched execution, not that batching changes are numerically invisible.

## Schedule decision

Use a gradual mixture as a coverage measure if the learned eye qualifies to act. The mechanism is a mixture of distributions over real looks. It borrows the roll-in idea from [DAgger, §3](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf), whose mixing is optional and supervised by an expert. It does not change the world target or supply an expert for Saccade. At a fixed score head, an increment of 0.2 changes the gaze distribution's total variation by at most 0.2. An abrupt move can spend most of the gaze budget on the head's current preferences before the data coverage stabilizes.

Earliest release should depend on a held-out real-prediction result, not the end of the global LR warm-up. Initial uniform acquisition lets the head accumulate broad examples across episode time and reward bins. The next candidate maintains a short replay buffer with underrepresented outcomes and feeds it alongside fresh trajectories. Increase the learned fractions 0.2, 0.4, 0.6 and 0.8 while the independent prediction and coverage checks support it. Shadow updates and continued uniform acquisition are the fallback before any reliable transfer. Preserve the 20% uniform floor at full handoff.

The actual learning schedule was exercised on frozen worlds and the record/cache implementation through real short continuation updates. The experiment code is an opt-in prototype outside the canonical trainer. The earliest available Craftax checkpoint is already at 2.56M frames. A 1.024M automatic activation, robust rare-outcome parity, and production whole-state restart are unverified. The full AP1 run stayed unlaunched.

[Handoff summary and optimizer timings](run/summary.json) · [Retention control](run/replay_learning.json) · [Independent broader-bootstrap evaluation](run/balanced.json) · [Fixed-layout credit check](run/credit_parity.json)

## Same-frequency controls

The replay fixes each original policy tensor to its original frame and exactly reproduces all 4,096 natural and 2,560 event gaze draws per arm. Its shuffled twin uses the same distribution multiset within episode and lighting band, moved across frames, and acquires its own sharp observation sequence. The strongest fixed window among the five declared candidates was selected on a separate 24-episode CAL set for each world. It was window 6 in both worlds.

| Candidate minus its own shuffle | Natural future fine score | Negative-anchor reward score |
|---|---:|---:|
| Early, narrow ramp | +0.00879 [+0.00655, +0.01149] | +0.366 [+0.099, +0.652] |
| Mature, narrow ramp | +0.00031 [−0.00091, +0.00156] | −0.073 [−0.157, −0.006] |
| Mature, broader bootstrap plus retained labels | +0.00169 [+0.00036, +0.00305] | −0.035 [−0.132, +0.043] |

The revised mature head therefore recovers context-sensitive visual selection. It beats the validation-selected fixed window by +0.00436 [+0.00234, +0.00632] natural fine nats/RGB and +0.055 [+0.016, +0.098] on negative-anchor reward. Against its own shuffled policy, the rare-outcome advantage remains unresolved. These broader-bootstrap controls use the independent held-out panel. They support the revised learner for shadow validation and a gated ramp, with continued monitoring of negative outcomes. They do not justify automatically promoting a new head on AP1 at a preset frame count.

[Early controls](run/early_controls.json) · [Mature narrow controls](run/mature_controls.json) · [Independent candidate controls](run/balanced_controls.json)
