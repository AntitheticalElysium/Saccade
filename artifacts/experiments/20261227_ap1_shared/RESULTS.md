# A motor-free shared memory world

The 16:06:55 UTC launch on 26 December is an isolated Craftax experiment. The timestamp in the run directory is local to Sydney, the morning of the 27th. The canonical package, December pilot and its continuations stay unchanged. Use [progress.py](progress.py) for live observations and [the preflight](PREFLIGHT.md) for timing, hard limits and risks. The files here are a working record until the last checkpoint and its monitor finish.

## What counts

The parent must complete its 25.6M observations, ten eye decisions, ten monitor readings and a full recovery point with its original random streams. No command is graded by a teacher during AP1. A change in the training monitor cannot say whether the agent retrieved the right memory. The [evaluation](EVALUATION.md) compares those questions on real histories. [Field checks](DECOMPOSE.md) distinguish the available earlier evidence from how it is used.

## Calibration

On four fixed pairs of held-out worlds, I checked the numerical CPU recurrence and the rebuild of the memory answer against the existing GPU evaluations of both 5,000-update models. The absolute discrepancy of the late mean under the own-past condition was 0.000043 nats on AP1.5 and 0.000095 nats on the shared prototype. For the latter, the contrasts to foreign and empty memory differed from their native references by 0.000112 and 0.000101 nats. Use these checks to gauge small contrasts, especially those near zero. They are not a worst-case bound for a new world. The analytic reconstruction is also checked separately against an end-to-end CPU replay in every world. [Calibration data](calibration.json)

For the older **finished** AP1.5 model, the paired CPU reconstruction across 144 persistent DEV worlds gives a late reward negative log likelihood of 0.10135. Denying its history entirely costs 0.00424 [0.00273, 0.00578], while another world's history costs 0.00019 [−0.00006, 0.00047]. That distinction is why the actual past, a plausible substitute, and silence are all needed.

## Run outputs

The [report on compute and depth](../20261226_query_speed/RESULTS.md) and [motor and gaze study](../20261226_motor_and_eye/RESULTS.md) concern the 25 December pilots. The [new action study](../20261227_aw1_refinement/PLAN.md) can only use the completed parent. It never changes this directory's inputs.

## The first checkpoint

The first 2.56M observations used the original uniform tape. The candidate trained on 6,928 sites, version 396, passed the existing release at its first attempt. Relative to uniform it gained 0.03089 [0.02563, 0.03624] on visual log score and 0.07634 [0.03082, 0.12290] on terminations. Its ordinary continuation score fell 0.00069, within the 0.01005 allowance. On the first 40,960 observations after release, 40,841 fixation propensities differed from uniform by more than 0.000001. The 80% mixture was really in use. [Recovery point and stream verification](../20261227_aw1_refinement/parent_1.json)

**A slower visual start.** The held-out monitor was 0.003771 against 0.003317 on AP1.5 and 0.003369 on the shared pilot at the same age. After seeing this, I drew a separate 32-episode monitor sample. Three targets in each of the first 64 observations, all eight noise levels, and a common CPU reference for each pair. Masking place answers throughout the new prediction pass keeps the same visual evidence, Mamba and earlier recorded history. These short observations occur before Mamba can consult another block. The decomposition uses the same full denominator for all components and is checked against the actual per-level loss.

| Contribution to the new minus AP1.5 loss, millionths | Normal | Spatial answers denied |
|---|---:|---:|
| Periphery | +244.2 | +322.1 |
| Fine crop | +232.5 | +239.6 |
| Light | +1.5 | +1.2 |
| Total | +478.3 [410.3, 546.4] | +562.9 [485.6, 648.7] |

Both image channels contribute. The gap is larger at high signal, +697 millionths on the two least noisy levels, against +292 at pure noise. The young spatial read **narrows** the total gap within this test. Neither simultaneous testing of several changes nor this diagnostic can identify a single training cause. The result also exists on CPU without the new CUDA kernels active at inference. [Implementation](levels.py) · [AP1.5 comparison](levels_new_old_1_32.json) · [Prototype comparison](levels_new_pilot_1_32.json)

**First outcome signal.** Late in 144 persistent worlds the true past forecast loss was 0.212166 nats, versus 0.212389 on AP1.5, unresolved. Giving this world a different history cost 0.001304 [0.000664, 0.002061]. 92.5% of that aggregate came from sleep. The first checkpoint is just *before* the consequence and prediction-error channels join. A useful difference between real and foreign histories can already be computed from the other channels. There is no reliable first-checkpoint effect of masking just the new command field.

Correction to my own analysis. The initial action check looked up the field at the unpadded observation index. It failed before reporting any field results on the new model. I corrected it to use the eight leading storage positions and strengthened it to check the entire set of settled entries. Every one of the 60,480 real transitions across the 24 diagnostic worlds had exactly its recorded outgoing action, with no extra settled rows. This affected the separate diagnostic only. [Reward and continuation](outcomes_1_old_1.json) · [Joint prototype](outcomes_1_pilot_1.json) · [Field interventions](demand_new_1_24.json)
