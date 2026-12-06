# AP1 predictive-eye integration preflight

## Staged implementation

The opt-in `predictive_eye.recipe(base)` uses the validated current-frame eight-block gaze calculation. It keeps the normal world predictor and trains a persistent candidate on four-look comparisons of actual next evidence. The factual place values from the same world update are staged for the sparse labels. The alternative crops affect branch-local belief and temporal state. Label and pre-look feature versions are kept together by finishing credit before the world optimizer step.

The candidate learns in shadow, initially with the original stream's uniform draws. Later batches combine fresh credit with the retained, qualified label cohort. The active head and the learning head are separate. The real trainer supplies one publication hook for an independent evaluation of the current candidate. A failed, stale or too-early check leaves the active mixture alone. A passed check copies the candidate and advances a single rung through 0.2, 0.4, 0.6 and 0.8. The default P1 configuration has not been switched. No automatic production qualification evaluator is installed, so the staged recipe by itself stays in shadow. The publication fixture below verifies mechanics, not acquisition merit.

The checkpoint saves both heads, the label cohorts, normalization, optimizer, served/candidate versions, learned fraction and the trace positions along with ordinary training state. Checkpoint replacement is atomic. Resume cuts trace and controller-log entries appended after the save. Legacy fixed or chooser control continues to take its usual route when the opt-in configuration is absent. [Controller](../../../saccade/predictive_eye.py) · [Rollout](../../../saccade/gaze_rollout.py) · [Detached sparse credit](../../../saccade/gaze_credit.py)

## Whole-run restart

A fresh 16-stream four-store AP1 candidate ran through the real P1 entry point. The run uses the pinned P1.5 family, the AP1 memory configuration and strictly-past fine attention. A deterministic fixture first rejected publication at 1,024 frames, then allowed it after the subsequent checks. The interrupted run stopped after update 3 at 3,072 frames with nonzero learned gaze. The next real update switched from 64 to 256 steps. The split runner appended a bogus row and log entry before resuming, to exercise truncation after an interrupted write.

At update 4 and 7,168 total real frames, the complete sampled-window and probability trace is bit-equal. Streams, carried Mamba, predicted belief cache, spatial record, four-store state, global RNG states and the complete controller state are bit-equal as well. The controller's published version and ramp position agree. The strict bitwise check of the world parameters and optimizer fails: maximum differences are 4.89e-7 and 2.08e-7 respectively. Two fresh processes started from the exact same update-3 checkpoint also differ in continuous world state, by up to 4.32e-7 and 2.07e-7, while keeping the same exact gaze and carried state. The strict mismatch is reproduced without changing the restart state. This demonstrates numeric reproducibility at roughly that observed envelope for this test, rather than bitwise GPU training.

The tiled selector and all four memory stores ran at both actual chunk sizes. The new unit checks compare native and optimized physical activations and verify same-frame glimpse isolation, reject stale or failed publication evidence, and prove a partial save preserves the preceding checkpoint. Existing CPU Saccade suite: 79 passed and 8 CUDA tests skipped; the three additional focused tests pass. GPU tests used actual P1 optimizer and restart paths and a capped single-GPU service.

[Resume comparison](run/qualified_controller/resume.json) · [Second cold restart comparison](run/qualified_controller/two_cold_restarts.json) · [Test log](run/restart_final.log)

## Release guard on a larger independent panel

192 fresh DEV games, disjoint from the earlier handoff, balanced replay, and fixed-tape DEV panels. Record actual commands and score the next negative outcome after each policy's own acquired sharp history. The candidates share real targets and seeded acquisition draws. One anchor per episode gives independent episode resampling. The broader-bootstrap retained-label candidate changes next-reward log score by −0.035 nats [−0.123, +0.044] versus uniform, −0.090 [−0.173, −0.020] versus the previous chooser, and **−0.111 [−0.191, −0.044] versus the original learned eye**. It does not clear the rare-outcome guard. The earlier small independent panel gave a near-zero point difference with a broad interval.

The deficit survives restriction to the 184 anchors at episode times ≤255 (−0.092 [−0.164, −0.033]). The median paired change is −0.00055 nats, while deleting any single episode leaves the mean between −0.116 and −0.088. The issue is consequential mistakes in the tail, distributed over multiple episodes, rather than a uniform drop on every event or a single outlier. This supports holding learned publication, even though the staged acquisition and resume mechanics work. The current experiment cannot declare an early from-scratch release or infer that another fit over the same teacher schedule will fix these events.

[192-episode guard](run/rare_guard.json) · [Age and reward strata](run/rare_strata.json)

## Warm timing through the real trainer

Both modes continued from the same smoke checkpoint, used the same frame budget and enabled the ordinary shortcut bootstrap passes. The active arm used the full 80% mixture and the proposed 16-site/4,096-frame labelling rate. Six updates per control, mean of the last five. Save and monitor costs are outside this throughput comparison. The fixture supplies weights to exercise the active path; it does not qualify the policy.

| Shape | Uniform | Active controller | Overhead | Active peak allocation |
|---|---:|---:|---:|---:|
| 16 × 64 | 2.809 s | 3.284 s | +16.9% | 3.81 GiB |
| 16 × 256 | 10.742 s | 12.655 s | +17.8% | 3.52 GiB |

Weighting the two half-budgets gives +17.4%, with absolute workload projections of 19.08 h versus 22.39 h at the observed warm rates. These are the staged entry-point timings, not a full P1 timing record. I would keep the candidate in shadow. The independent rare-outcome deficit is a release blocker, and production must supply its own held-out qualification before a ramp can act. A candidate config is available for review; the default remains as checked in. [Measured timing](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261205_ap1_canonical_preflight/run/port_timing.json) · [Staged config](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261205_ap1_canonical_preflight/shadow_candidate.yaml)
