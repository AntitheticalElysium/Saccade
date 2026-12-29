# Exposure locked for the integrated tests

The [teacher controls](DEVELOPMENT.md), [direction experiment](LOCAL.md), [motivation](READING.md), [tests](JUDGE.md), [hardware trial](trial.json), [extended timing check](replay_extended_cuda.json) and [restart test](resume_cuda.json) precede this decision. No new agent has been scored on DEV.

## Proceed

Use the hard cell and its continuous derivatives, retaining the existing eligibility rule. The spatial displacement gradients of the visual flow term passed the preflight at 25 cm. The three trial levels favored moving back in 92 of 96 opposed pairs, or 173 of 192 directions considered individually. The smooth alternative sometimes moved in the wrong direction at 1 m. Use the fixed temporal metric proportional to period. Both its direct and learned trials on 24 development walks support it. No temporal period was fitted by looking at the evaluation walks. The proposed clocks are part of the experimental inductive bias and are shared by all consumers.

## Fits

[Exact settings](study.json). First, the actual joint arm. Continue each arm from AP1.6 checkpoint 10, including Mamba's AdamW state. The same six walks, in the same three pairs, yield 64 scored frames each per update. Fifteen updates per group, 120 groups, 1,800 updates, **691,200 frames**. Use all 240 TRAIN walks of shards 10–19 once per instrument, in a common randomized order (seed 61093) and the first 960 observations of each. These are continuations with fresh streams and a controlled uniform eye tape. The world keeps its recurrent optimizer and learning rate, original heads, context, three memory reads and flow, bootstrap and outcome targets. The Mamba parameters and the new components learn. The rest stays frozen. Keep the parent's loss normalizers fixed. Reuse the belief in both ordinary branches since the sensor gradients are off. No cross-boundary gradient through the carried state. The spatial loss can address *any* earlier eligible date directly, with a delay of five frames or more. Clip the two parameter groups' gradient norms separately at 1.0. The spatial loss weight of 0.01 produced similar-order derivatives in a short training check. It is not tuned for any one arm.

| Name | Additional path from image error | Measured movement lesson | Estimate |
|---|---|---|---|
| joint | yes | yes | active state updated with Mamba |
| scene | yes | no | same |
| motion | no | yes | same |
| neither | no | no | same, initially constant uncertainty and zero displacement |
| local | yes | yes | same update without general belief input |
| direct | yes | yes | spatial coefficients expressed from Mamba itself |
| parent | none | none | unchanged AP1.6, inference only |

Ordinary belief prediction, including the adapter for sensory discrepancies, remains trainable even in the blocked control. The extra visual derivative and the direct measurement lesson have independent switches. The two forms of state are a design comparison. They are not parameter-matched and should not be read as a one-weight intervention. The local version is a closer control for the contribution of general belief to the structured update. Compare the recordings of shared derivatives on selected updates, and retain the checkpoints after thirds for diagnostics. Decisions use the final update only. If the two primary claims (improvement beyond weighting and a difference arising from the general recurrence) warrant another fit, use a second initialization with the same exposure. The independent axis is initialization unless explicitly varied. Make a new record before any additional analysis. No continuation to canonical AP1, AW or AL.

## Judgment and sharing

Follow [the judgment plan](JUDGE.md). Four draws per view and the same ordered pairs of walks and real contexts per condition. Include the [earlier estimator](REFERENCE.md). Distinguish matched effects on the same earlier notes from whole-arm differences. As a transfer test, evaluate the combined candidate on yaw-only and gain-only disturbances, and follow the [delayed evidence protocol](AFTER.md) when assessing hidden relationships. Keep all camera test scores separate from navigation. No post-processing of the answer using its own target. Use no privileged cue as a training target for what to query.

A short timing run on the shared RTX 3060 took 18.5 seconds for the second 5,760-frame group, 20.4 seconds for the first, and peaked near 2 GB allocated. That projects about 37–41 minutes per arm at that rate before evaluation, with timing dependent on sensor coverage and competing work. The device is checked on entry and repeatedly during fitting. Exit if a separate job needs it and resume from the last completed group. The active script makes no changes to anyone else's processes or checkpoints.
