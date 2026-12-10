# P1-F3 review, 2026-11-05

Reviewed commits `62194b19` and `ff4841b3`, current files and saved preflight states. No sealed implementation or
plan was edited, and no training was launched by this review.

The agreed physical-only loss change is implemented correctly. The run is a useful matched test against F2.
The remaining corrections concern its readout and evidence binding, not a redesign of the learner.

## Independently verified

- All 117 current source/input hashes match SOURCE_PINS.json.
- Actual recipe/control checkpoint SHA, configuration parity except g1_weighting, training provenance and chooser
  configuration checks pass.
- Stored straight/resumed checkpoint states compare exactly for model, streams, carry, cache, state, RNG and
  fixation controller. Optimizer maximum absolute difference is 5.684341886080802e-14.
- Reran the GPU algebra check: inactive and unit-weight losses bitwise equal the original; active vs the specified
  physical-x/glimpse-EDM expression relative error 1.0130884930958928e-07. This small check used 0.089 GiB.
- Relevant existing launcher/contract/queue tests: 15 passed, 1 unrelated membership test deselected.
- Inspected the 200-update and 256-step preflight logs/check code, fresh-process launch, monitor-invariance check,
  checkpoint-selection implementation and all ten readout commands. Did not repeat the entire 464-second preflight.

## Findings

### P2: neither existing B4 column represents the actual F3 loss

PLAN.md lines 36-37 proposes reading x_space_weighting for F3. trace.objective_summary multiplies BOTH physical and
glimpse errors by their c_out squared and omits F3's physical-only 3.425 relative scale. It is an all-parts x-space
counterfactual. The as_trained column is all-parts EDM, also not F3.

On identical saved F2 random-frame errors:

| Readout | Glimpse share | Loss share below sigma 0.3 |
|---|---:|---:|
| Actual F3 hybrid, evaluated on frozen F2 errors | 23.4258% | 18.8342% |
| Existing x_space_weighting column | 13.6419% | 4.3457% |

Correct per-draw contributions are `physical = 3.425 * (peri + light) * co_p`, `glimpse = glim`, and
`consequence_cells = 3.425 * cells * co_p`. Recompute totals, band shares and cell shares from those contributions.
This can be a local F3 postprocessor; shared trace code need not change. Keep the old columns explicitly labelled
as counterfactuals. This error affects explanation of the result, not training or the field measurements.

### P2: the declared automatic comparisons are incomplete

The readout runs the native instruments, but its three CPU commands only summarize the consequence trace. The
own-history instrument saves raw.npz and identity.json without computing the declared S2.1 8-kind/mode guard.
No queued command computes the F3-minus-F2 actor-facing thresholds or the stated guard comparisons either.

Add one small final comparison summary using the already declared populations, thresholds and episode-level
uncertainty, including the own-history count guard. Check it on the saved F2 baseline before launch. Raw data are
valuable, but a successful queue exit currently does not mean all declared readings were calculated.

### P2: the new comparison baselines are not in the source seal

The seal includes the F2 checkpoint but omits the outcome artifacts used by the new comparison:
`readings/evening/interface_f2_steps.json`, `readings/recursion/f2_steps16/{raw.npz,identity.json}`,
`readings/f2/results.json`, `readings/stone/f2/results.json` in the consequence-trace folder, and F2's
`run/s1/results.json`. Pin the actual reference artifacts needed by the final comparison helper, then reseal.

### Recovery note

readout.py resumes based only on stage-name strings. It does not bind its status to the selected checkpoint SHA,
command or output identity. The first one-shot invocation is not affected, but a manual retry can silently retain
completed stages from another requested checkpoint. Reuse the simple checkpoint-binding guard from the earlier
evaluation recovery rather than adding a new scheduling system.

## Interpretation limits

- Early G1 values in F2 and F3 use different loss units; their curves crossing at update 200 does not establish
  superior learning. Use the unchanged EDM monitor and the semantic/actor-facing measurements.
- The primary F2 field-at-sigma-20 references were checked: coal 0.1244453, iron 0.0464772, wood 0.7038468. The plan's
  rounded references are appropriate. These are normalized continuous functionals, not event probabilities.
- More sampler steps improve some minority outcomes and expose false positives; reporting 3 and 16 steps on both
  worlds is appropriate. The field, native heads and recursion remain separate readings.
- The full training preflight passed mechanically; none of its short-run losses proves the science hypothesis.

## P2/P3 discussion

The observed recursion jobs generated 24,576 frames (128 windows x 4 samples x 16 world steps x 3 modes) in
100.695 and 339.670 seconds: 244.1 and 72.35 frames/s end-to-end. These include encoding, belief updates, readers
and heads, not an isolated sampler benchmark. 2.56M / 72.35 is about 9.83 hours per actor seed, generation workload
only; three actor seeds multiply that work. P2 backward time/memory remains unmeasured because no P2 trainer exists.

Heun/few-step testing on frozen worlds is sensible before redesigning P1. Shortcut/consistency distillation is a
candidate, not a guarantee of four-step fidelity. Self Forcing truncates inside the denoising chain, unlike the
current proposal to retain all sampler gradients through the last two world steps. A proper energy score can
legitimately fit the finite-step sampler distribution; truncated gradients and rare-branch variance are practical
limits, not proof the objective is ill-posed. Detached reward/termination credit and terminal-window admission in
CURRICULUM.md remain open P2 design questions independent of sampler speed.
