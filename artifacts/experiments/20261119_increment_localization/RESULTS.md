# Where the mining increment failed

## The run boundary

F4 to HUD-Change is the first large decline. On the broader native bank, coal 1→2 fell from 94.5% to 16.1% and iron 1→2 from 93.2% to 2.6%. Both recipes ran without a spatial record, on the same 25.6M physical frame and episode rows, with the same active shortcut-forcing objective, ramp and sampling ladder. See the [exact-increment and exposure audit](../20261119_p15_increment_audit/RESULTS.md) and the [paired HUD-Change review](../20261111_two_arm_audit/REVIEW.md).

The [source and initialization audit](PROVENANCE.json) matches the checkpoints' source hashes, instantiates those sources independently with world seed 1, and reconciles the result with the saved update-1 logs.

- The auxiliary changed from one map change target to two full-frame correspondence targets. Inputs, label grid, head shape and averaging changed together. The checkpoint selection monitor was also migrated. The comparison here uses checkpoint 10 for both runs.
- Seeded initialization is bitwise equal for belief (66 tensors), denoiser (98), perception (22), pixel decoder (9) and TSP (11). All ten trainable outcome-head tensors start at different values. The larger change head advances the global initialization RNG before the outcome head is constructed. The two outcome buffers are equal.
- Initial G1, TSP, reconstruction and noise are equal in the logged LR-zero update. Initial reward CE shifts from 5.60824 to 5.47497 and continuation BCE from 0.67826 to 0.71490. The chooser had identical saved settings, with different learned fixations thereafter.
- The [target-file audit](TARGETS.json) verifies both target files by their checkpoint SHA256 and checks all 2,555 coal, 1,718 iron and 8,496 stone 2→3 training increments. Both new faced-tile channels preserve the old label on these rows. The new digit target exceeds 0.5 on every one of these increments and is zero on matching feasible NOOPs. A mining row now averages over 162 rather than 62 valid targets. The two copies of the old faced-tile target therefore receive 76.5% of its former coefficient in the mean BCE on those rows. This coefficient describes the averaging, with the realized gradient depending on the logits and the rest of the loss.

## Frozen action intervention

Use 16 exact replay pairs per cohort with four paired noise draws. The recorded common prefix and simulator key produce both the DO and NOOP successor, and the DO successor matches stored pixels bitwise. In the denoiser, independently switch the direct action and the post-action belief. Every condition shares the noise in the query and all eight cached frames. The digit and faced-cell scores project the output onto the same world's encoded true NOOP→DO change, with 0 at the true NOOP and 1 at the true DO. The scores measure motion along the true delta, in units of that delta.

| Coal 1→2 at checkpoint 10 | F4 first call | HUD-Change first call | F4 fourth call | HUD-Change fourth call |
|---|---:|---:|---:|---:|
| Digit, both inputs use NOOP | −0.007 | 0.005 | −0.011 | −0.004 |
| Digit, direct DO with NOOP belief | 0.695 | 0.019 | 0.703 | −0.004 |
| Digit, DO belief with direct NOOP | 0.403 | 0.038 | 0.251 | −0.002 |
| Digit, both inputs use DO | 0.979 | 0.242 | 0.988 | 0.173 |
| Faced tile, both inputs use DO | 0.991 | 0.985 | 1.016 | 1.001 |

The first-call digit DO−NOOP contrast loses 0.748 [0.674, 0.815] of the true digit step between these recipes, while the map contrast changes by +0.002 [−0.023, +0.031]. In F4, either conditioning route alone moves the predicted digit. In HUD-Change both routes together move it only partway and either route alone has little effect. With both inputs set to DO it still predicts the map edit. Stone and first wood also show more dependence on the belief for their digits, retaining much stronger native digit responses than coal. Crossed routes are causal tests of the trained denoiser on deliberately disagreeing inputs.

| Checkpoint | F4 coal digit DO−NOOP | HUD-Change coal digit DO−NOOP | F4 tile DO−NOOP | HUD-Change tile DO−NOOP |
|---|---:|---:|---:|---:|
| 1 | 0.004 | 0.002 | 0.004 | 0.004 |
| 3 | 0.046 | 0.020 | 0.127 | 0.646 |
| 5 | 0.852 | 0.023 | 0.817 | 0.789 |
| 7 | 0.959 | 0.077 | 0.933 | 0.956 |
| 9 | 0.983 | 0.220 | 0.947 | 0.956 |
| 10 | 0.985 | 0.237 | 0.962 | 0.964 |

All checkpoint readings in this table are at the first call. On the measured checkpoints, HUD-Change learned to remove the tile sooner than F4 and never acquired F4's degree of control over the coal digit. The change was already large by checkpoint 5. The later sampler slightly widens the gap, from 0.748 at the first call to 0.822 [0.727, 0.911] at the last. This makes the learned first forecast the primary locus, under the same noise schedule in both worlds.

The [archive check](ARCHIVE_CHECK.json) reproduces all four action conditions bitwise for one fresh CPU replay using the actual pinned source of each F4 and HUD-Change checkpoint. The [P1.5 CPU check](CPU_REPLAY_CHECK.json) compares the PyTorch [Mamba-3 recurrence](https://arxiv.org/html/2603.15569v1#S3.SS1) against six production post-action beliefs. The maximum RMS error is 0.01591 and the minimum cosine is 0.999885. Bootstrap intervals resample parent episodes at fixed trained worlds.

## The record in P1.5

The target cell has two record routes: the denoiser's local read after its projection MLP, and the contribution of raw record features to Mamba. Independent interventions distinguish them. On coal 1→2, the native last-call digit scores are 0.000 NOOP and 0.155 DO. Suppressing the read into Mamba changes the DO−NOOP effect by +0.013 [−0.014, +0.052]. Zeroing the direct projected read instead gives 0.579 NOOP and 0.922 DO, with no material change to the faced tile. The boost on both actions requires exact NOOP checks before calling it a rescue. On stone 2→3, direct removal gives 0.014 NOOP and 0.571 DO, versus 0.065 and 0.598 natively. The full set of route interventions and intervals is in [SUMMARY.json](SUMMARY.json).

The frozen S2 HUD reader identifies both real digits on all 32 replay pairs. Here an exact increment is the realized count on DO, and a false change is any wrong count on NOOP. Each row has 64 draws per action over 16 distinct episodes per cohort.

| Direct projected record at the target slot | Coal correct DO | Coal false NOOP | Stone 2→3 correct DO | Stone false NOOP |
|---|---:|---:|---:|---:|
| Native | 10/64 | 0/64 | 38/64 | 4/64 |
| Half | 24/64 | 0/64 | 42/64 | 0/64 |
| Zero | 55/64 | 62/64 | 37/64 | 0/64 |
| Other-slot sham, zero | 9/64 | 0/64 | 39/64 | 4/64 |

Half strength improves coal by 21.9 points [10.9, 32.8] and stone by 6.25 [1.56, 12.5] in this bank. The samples are exploratory, and zero observed false changes gives limited information about rare errors. Full removal causes a severe false-change failure in coal. On the earlier 48-scene CUDA bank, halving only the contribution older than eight frames did not improve either count. That intervention left the recent record and the read's baseline intact. See [the older-history audit](../20261119_p15_increment_audit/RECORD_RESULTS.md).

The raw attenuation also scales the shared projection's output on a zero record. An additional [centered test](CENTERED_DIGITS.json) preserves that output and scales only the increment from the actual history. The native digits match the prior run exactly. At half strength, coal DO accuracy rises from 10/64 to 25/64 (+23.4 points [12.5, 35.9]), with 0/64 false NOOPs in both arms. Mean DO map score stays at 0.996. The sham gets 9/64 DOs, and full removal of the history contribution gets 55/64 with 58/64 false changes. This isolates one way the direct record read reinforces copying in the learned P1.5 checkpoint. Interventions are local to the measured cell and do not establish general attenuation as a safe policy. The coal route test also does not establish the route for iron.

## Interpretation and follow-up

The trained HUD-Change denoiser learned to act on the mining cue for the map while mostly leaving the old coal digit in place. This divergence is measurable before the sampler can refine the output, and it appeared before the spatial record was introduced. P1.5's direct record read reinforces that copy behavior for coal on the paired bank. Its contribution through Mamba is small on these same rows, and there is limited evidence for an explanation of the later stone 2→3 decline.

The checkpoints establish the failure and its location. The change in grounding, outcome initialization, and downstream gaze still travel together across training. A future causal test would replay F4's gaze and optimizer setup in both arms and hold all shared initial weights, including outcome, fixed while crossing only the grounding package. Checkpoint 5 is the earliest measured point with a large coal gap, so it is a justified first read. That experiment tests whether the grounding package is sufficient at fixed gaze. A null there would leave the initialization and feedback effects open. No run was launched and no canonical files changed.

Reproduce the CPU runs with `CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu` and the project Python. Run `localize bank`, then `localize f4 --step K --cap 16` and `localize hud --step K --cap 16` for K = 1, 3, 5, 7, 9, 10, with `--cohort coal_1` at 5, 7 and 9. Run `localize p15 --cap 16`, `digits` and `digits --centered`, then `summarize`. The modules are under `artifacts.experiments.20261119_increment_localization`. `provenance`, `targets`, `check_archives` and `check_replay` produce the supporting checks. Files without `_paired` in the per-world outputs are superseded smoke or earlier versions and were excluded from the analysis.
