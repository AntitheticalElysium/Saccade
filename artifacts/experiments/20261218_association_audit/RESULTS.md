# Recall during an observation or during a later decision?

18 December 2026 · [Predeclared question](SCOPE.md) · [Method](METHODS.md) · [Evidence and theory](RESEARCH.md) · [Design for discussion](DESIGN.md)

**Changing what AP1 recalled while encoding a clear observation had a small effect through that observation's later write.** The earlier-history contrast caused a much larger change when presented directly at the final query. On the original panel the primary accuracy interval includes zero. The second panel favors updated evidence by 0.21 percentage points. Withdrawing the normal read at encoding had no resolved accuracy benefit or cost through this one path on either panel.

This frozen intervention addresses only one part of the question. It asks how much a prior retrieval can influence a later prediction through the pending write at the same place. It does not test novel relational inference, whether other experience links were learned, or the benefits of a future associative index.

## Test

AP1 world 1 checkpoint 10 with the previously fitted place blend, factual sensor history and published eye. Use the original 310 changed returns plus the 256 other-game panel of [Phase 1](../20261217_phase1_evidence/RESULTS.md). Require earlier clear old and updated evidence to be eligible at least five steps before the last clear witness B. This leaves 295 and 236 sites in 111 and 236 disjoint games, 403 distinct return frames. The final query C is 9–1,297 steps after B, with median gaps 37 and 28.5. The updated evidence was typically just eligible at B (median five steps in both panels).

1. At B, replay the real clear observation with an old or updated memory value supplied from its own past at the corresponding slot. Use the same gaze, noise, actions, record, belief and recent context. Record the change to B's pending projected value. A separate comparison uses the reconstructed factual read and the empty prior.
2. At C, release **only the resulting change through B's one local contribution** to the saved learned read. Hold the other evidence, write strength, key, later history and current noise fixed. Compare 16 common draws per case. This isolates the value pathway while disabling any change in the rest of the trajectory.
3. In a second comparison, supply B's new value alone for that slot at C. Finally give C the original old or updated references directly to confirm sensitivity. Those controls differ in route, so their sizes cannot be divided to estimate a percentage of memory stored or a decomposition of total behavior.

## Results

Correctly generated terrain, percentages. Difference is updated minus old in points, with paired 95% bootstrap intervals over games. The last row compares the reconstructed factual read vs the empty current prior at B.

| What differed at final query C | Original, left → right | Difference [95%] | Other games, left → right | Difference [95%] |
|---|---:|---:|---:|---:|
| Through B's contribution to the learned blend | 80.59 → 80.74 | **+0.15 [−0.02, +0.32]** | 85.73 → 85.94 | **+0.21 [+0.05, +0.40]** |
| Through B's projected value supplied alone | 88.41 → 88.81 | +0.40 [+0.17, +0.65] | 92.58 → 92.88 | +0.29 [+0.05, +0.56] |
| Old versus updated reference supplied directly at C | 12.16 → 90.68 | +78.52 [+74.16, +82.61] | 11.92 → 92.66 | +80.75 [+76.99, +84.45] |
| Through B's contribution, empty → factual at B | 80.68 → 80.64 | −0.04 [−0.19, +0.10] | 86.02 → 86.02 | 0.00 [−0.13, +0.13] |

Through B's contribution there were 10 rescued correct answers and 3 losses in 4,720 matched draws, then 11 and 3 in 3,776 draws. The predicted class changed on 19 and 21 draws, respectively. Mean squared error to the actual peripheral token decreased by 0.000139 [0.000006, 0.000323] and 0.000372 [0.000088, 0.000735]. The secondary metrics are descriptive. See [all results](results.json) and [per-site outcomes](paired.npz).

## Where the signal diminishes

| Measure | Original | Other games |
|---|---:|---:|
| Eligible aligned place read at B | 192/295 | 123/236 |
| B's slot had a positive coefficient at C | 292/295 | 236/236 |
| Relative change in B's pending value, store 0, median | 0% | 0% |
| Store 1 | 1.96% | 1.94% |
| Store 2 | 3.06% | 3.98% |
| Store 3 | 6.85% | 6.49% |
| Fraction of the local value difference reaching C, median ratio of vector norms | 5.93% | 7.32% |
| Correct readout of actual B sensory evidence | 96.95% | 98.73% |
| Correct readout of actual C sensory evidence | 97.97% | 97.46% |

The first writer is sampled before the first place injection. All later pending values changed in every case when we forced old vs updated earlier observations. Only a fraction of the local difference survived regression and attention at C. Even directly supplying the altered B vector yielded a small difference in accuracy. This could be appropriate behavior when the observation is clear. Other components of an encounter or sustained changes across many correlated writes could yield different effects.

The forced old vs updated comparison also includes cases where the learned route would not have supplied that aligned cue. On cases with an aligned read at B the primary point estimates were +0.07 and +0.10 points. A missing aligned route could still use a native exact-pose read. The factual vs empty comparison avoids forcing the two extreme references. Do not generalize the positive control to ordinary autonomous retrieval. It is a deliberately strong, privileged manipulation.

## Checks and limits

- Earlier eligibility, unmodified repeat, first-store invariance and independent normal-equation checks passed. Maximum inverse residual at B was 1.52×10⁻⁹ or less. The largest coefficient difference at C was 3.35×10⁻¹² or less. The five-case smoke and full run agreed on 880/880 sampled classes.
- One smoke implementation failed on shape before collecting measurements. Its correction and all approximations are described in [the method](METHODS.md). The complete frozen GPU pass ran in 335 seconds with peak PyTorch allocation about 1.23 GiB.
- One world, two previously inspected DEV panels, one common context draw per B and 16 new final draws. Statistical uncertainty concerns sampled games. Some interventions have small effects near the numerical resolution of mixed-precision execution. Exact repeat agreement excludes random within-pass drift on identical arms, not all quantization effects.
- We did not replace the entire temporal history or re-evaluate every downstream write. The agent never had to find an unobserved relation between two distinct events. An accurate account of a changing place can be produced by its newest valid evidence. This result cannot settle whether contextual binding improves a genuinely relational task.

Run `OPENBLAS_NUM_THREADS=1 .venv/bin/python artifacts/experiments/20261218_association_audit/verify.py` to recompute the 264 reported contrasts and their interval endpoints from the archived arrays without GPU access.
