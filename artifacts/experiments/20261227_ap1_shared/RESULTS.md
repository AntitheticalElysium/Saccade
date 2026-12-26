# A motor-free shared memory world

The 16:06:55 UTC launch on 26 December is an isolated Craftax experiment. The timestamp in the run directory is local to Sydney, the morning of the 27th. The canonical package, December pilot and its continuations stay unchanged. Use [progress.py](progress.py) for live observations and [the preflight](PREFLIGHT.md) for timing, hard limits and risks. The files here are a working record until the last checkpoint and its monitor finish.

## What counts

The parent must complete its 25.6M observations, ten eye decisions, ten monitor readings and a full recovery point with its original random streams. No command is graded by a teacher during AP1. A change in the training monitor cannot say whether the agent retrieved the right memory. The [evaluation](EVALUATION.md) compares those questions on real histories. [Field checks](DECOMPOSE.md) distinguish the available earlier evidence from how it is used.

## Calibration

On four fixed pairs of held-out worlds, I checked the numerical CPU recurrence and the rebuild of the memory answer against the existing GPU evaluations of both 5,000-update models. The absolute discrepancy of the late mean under the own-past condition was 0.000043 nats on AP1.5 and 0.000095 nats on the shared prototype. For the latter, the contrasts to foreign and empty memory differed from their native references by 0.000112 and 0.000101 nats. Use these checks to gauge small contrasts, especially those near zero. They are not a worst-case bound for a new world. The analytic reconstruction is also checked separately against an end-to-end CPU replay in every world. [Calibration data](calibration.json)

For the older **finished** AP1.5 model, the paired CPU reconstruction across 144 persistent DEV worlds gives a late reward negative log likelihood of 0.10135. Denying its history entirely costs 0.00424 [0.00273, 0.00578], while another world's history costs 0.00019 [−0.00006, 0.00047]. That distinction is why the actual past, a plausible substitute, and silence are all needed.

## Run outputs

The [report on compute and depth](../20261226_query_speed/RESULTS.md) and [motor and gaze study](../20261226_motor_and_eye/RESULTS.md) concern the 25 December pilots. The [new action study](../20261227_aw1_refinement/PLAN.md) can only use the completed parent. It never changes this directory's inputs.
