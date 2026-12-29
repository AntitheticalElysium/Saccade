# Does settling work when Saccade has to estimate the surface as well?

Follow-up after [the newly chosen cheaper path](REPLAY.md) and the teacher test. This is an exploratory transfer study. The [source](../20261228_motion_teaches_sight/place.py) at 22571644 has a normalized evidence term, a trained GRU, and the option to run a fixed-lag smoother on two completed segments. Previous results agreed on input effects and on retroactive corrections separately. They did not measure the combination.

- Same 24 already inspected fresh mazes, all 1,000 steps, exact-teacher weights, 12 rays, 2,048 past samples, same random samples where legal. 64-step publication. Every learner starts from the origin. Optical fits unchanged. All use the same stored observer's encoding, fitted on measured geometry. There is **no** claim here to have trained the entire learner without metric supervision.
- First reproduce operating from count alone and full access. Cross no smoothing with two-block smoothing on real relative geometry and on estimated geometry while providing the poor step sensor. Include a clean instrument, the command-only step of the residual optical model and pure video with the previous step extrapolated. A contrast with misleading appearances tests representational specificity. Rotating or translating the internal initialization should not strongly change results.
- Use simultaneous timestamps for all contrasts, with steps available before looking and the same previous live state. Grade the newest physically eligible surface on long genuine absences. Project the point the learner actually estimates. Score addresses before observing the requested frame. Also grade with perfect local range for attribution. Include absolute error with a single common unit, the 95% coverage and an audit of the no-correction case. Truth may only establish scoring, the synthetic step sensor, and the explicitly designated oracle arms. Freeze command/video scales from MONITOR for anchored scores only.
- Paired intervals resample mazes. Do not select architectures on these exploratory intervals. Repeat evidence is useful if it increases the forecast-time score with inferred distances, spares accurate movement and preserves confidence. Keep the long rollout and training checks open regardless.
## Reading, 24 mazes, 2,455 eligible returns

[Pair runner](combined.py) · [independent scorer](score_combined.py) · [all scores, uncertainty and paired differences](combined.json). Staged after seeing the separate results. The denoiser can be offered a filed measurement even if the location reader ignored it. These percentages use the actual depth of the estimated ray for the estimate conditions. Eligibility is fixed by *true*, genuinely long-missing returns. An oracle pose and range scored 99.92%.

| What the reader was given | Count only | Read | Read and smooth | Position error, last arm | Within nominal 95% |
|---|---:|---:|---:|---:|---:|
| Poor motion, measured depth | 20.4% | 37.2% | 43.9% | 0.725 m | 74.7% |
| Poor motion, inferred depth | 17.5% | 23.3% | 23.8% | 0.940 m | 86.7% |
| Clean motion, inferred depth | 70.5% | 46.4% | 46.8% | 0.327 m | 97.9% |
| Movement and distance from recorded commands and RGB, command path | 34.5% | 35.2% | 36.2% | 3.210 m | 19.4% |
| Same, enabling the image update after exposure | 25.2% | 30.2% | 33.0% | 3.342 m | 22.7% |
| RGB only, last movement extrapolated before exposure | 1.5% | 1.5% | 2.0% | 15.237 m | 12.6% |

The benefit of smoothing itself is +6.64 [4.01, 9.44] points with the original inputs, +0.49 [−1.04, 2.08] with inferred range at the same motion noise. The latter still improves on counting steps by +6.27 [2.56, 9.98]. Switching to wrong appearances costs 3.91 [1.72, 6.47]. Rotating and translating the initial frame moved the answer by less than 0.1 point. Rotation changes the anisotropic features of the learned judge somewhat. The original small difference with [the previous fresh replay](REPLAY.md) is consistent with initializing relative to a zero heading.

**A failure.** When the motion signal really is correct, visual corrections with inferred ranges **lose 23.71 [17.28, 30.53] points** and add 0.327 [0.240, 0.424] m of error. There are also places where vision and commands make different errors. Starting with a correction that is good *on average* is insufficient. The prototype's aggregated covariance can be large enough to cover the true position even while its corrections degrade access.

### Testing the measurement rather than the pose alone

The old reference stores heights above the floor. The camera estimator uses height relative to the optical center. For projection a height relative to the camera is essential. An initial attempt to use the former instead failed the known-pose positive control. The independent judge now subtracts the true camera origin on the reference side. This affects no training or earlier [address audit](external.py), which already used the relative convention. The two location readers also use height when computing a 3D norm. I shifted both arriving and old heights by 0.9 m in opposite convention checks. The 23.8% inferred result became 23.5%, and the 43.9% measured result became 44.5%. This does not explain the failure.

There are two problems with estimated range. One is deciding whether an observation corresponds to a usable surface, the other is giving it a position. I replaced the reader's validity flags with truth while keeping its estimated distances. Accuracy rose only to 25.4% (+1.59 [0.16, 3.06]). Feeding estimated flags to the reader with measured points cut it to 36.0% (−7.90 [−11.70, −4.19]). Fixing only depth at the final projection raises the inferred result to 26.3%. The location reader has already built a worse trajectory before the last projection. The interventions overlap.

### Causal caution

The separate [time audit](../20261228_maze_clock/before.py) keeps the current image out of both the forecast pose and its uncertainty. The uncertainty of the fitted network's `bx, bP` pair uses `more`, a correction based on the *current* observation. It is valid in estimation after seeing. Do not choose which evidence reaches the picture forecast with that tensor. Keep the covariance used for smoothing separate.

### Reproduction

Run [combined.py](combined.py) on each tag in `score_combined.WALKS`, then [score_combined.py](score_combined.py), after [HOW](HOW.md). The normalized study code comes from git revision 22571644 and the combined fitted weights are pinned by digest. The camera origin is zero in each walk except for the explicit rotation test. No final smoothed coordinate can serve an earlier query. The thermal and timing behavior of a Python CPU reference is immaterial to a deployable accelerator. These are secondary crossovers on known DEV maps. They are evidence against assuming successful transfer, rather than a test of what a fully co-trained AP1.6 will discover.
