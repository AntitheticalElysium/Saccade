# Sharing a movement decision between AP1 imagery and memory

**The learned layer with spatial RoPE passes the motion-control test. It fails the adoption checks for the accuracy of self-generated paths and the recall of old places.** Keep the four ridge stores and retain spatial RoPE in the experimental branch. Leave the canonical training recipe alone.

![Camera control compared with real path prediction](control.png)

## One draw, two consequences

At the start of each dream step the existing movement predictor reads the last percept, lighting and command, then draws one displacement. The same draw advances the ridge address and conditions the visual generator. The command remains available independently for other effects.

```text
   previous perception + command
               │
       draw one displacement
               ├──→ update location → read the ridge stores ─┐
               │                                             │
               └──→ camera phase + previous appearance ──→ denoiser → new perception
                                                             │               │
                      write at the committed address ←────────┘               │
                         next motion predictor ←──────────────────────────────┘
```

The last arrow matters. Changing the generated image also changes what the next motion predictor sees.

The new layer conditions the physical hidden stream after block 6, before the final temporal attention block and output projection. It uses a continuous phase embedding of the displacement and a soft read of the previous periphery with Saccade's learned camera, including its existing unmatched-location option. A shared MLP mixes these with the current hidden token and the previous feature at that screen cell. The spatial variant also uses the parent's place phases in temporal attention. The layer never measures the movement of a draft prediction, changes an image after sampling, runs an extra generation, or moves the address to fit the image. Its effect is learned. It can fail. The ordinary context pass still commits the finished percept as before.

See the [implementation](core.py), [fit](fit.py), [literature and assumptions](SOURCES.md) and [predeclared checks](PLAN.md). This tests a conditional generator fitted to a frozen parent. It does not establish joint learning of a latent distribution from scratch.

## What made the difference

Both native and spatial parents are the exact 280-update worlds from [the previous experiment](../20261214_spatial_motion/RESULTS.md). The movement predictor, four ridge stores, representation, visual readers and version-65 serving eye remain fixed. There is one new 117,473-parameter module per fitted world.

Each fit uses 176 TRAIN fragments of 40 observations, the first eight as history, giving 5,632 possible targets. Of these 1,745 moved. A batch picks 32 targets, reusing real observations with fresh noise. For the second view, permute the batch's sensed displacements independently of the target's command. The calibration maps each visible cell of the real next frame to its place in the alternate camera frame. All 972 possible overlapping correspondences in the 20 ordered pairs of distinct movement prototypes checked out against independent grid geometry. No occupancy, terrain class, command table or privileged position is needed for training these labels. The audit uses simulator geometry only for checking.

Both views use identical context, command, ridge evidence, noise and noise level. Only the second view's overlapping, calibrated cells receive a paired target. Missing cells keep factual noisy inputs with zero paired loss. Unchanged displacement pairs contribute no second-view term. Neither synthetic labels nor outputs enter future training history. This is a *viewpoint intervention over an observed scene*. It says nothing about whether the body could have taken another step or whether doing so would change contact, rewards or independent objects. Correspondence under real-world parallax and occlusion is untested.

The selected objective is factual latent MSE plus the masked paired-view MSE plus four times the factual latent MSE relative to the frozen parent's own prediction, divided by six. The preservation target uses matched noise and a second, factual-only teacher pass during fitting. That teacher is absent in dreams. The real and paired draws use the four physical sampler signal levels, with extra mass on pure noise. There are 960 AdamW updates. The test adapts the physical pathway only. The eye's separate credit and the motion predictor are untouched.

## One-step causal test

192 situations in 48 disjoint DEV games, each on two seeds. Each case is scored twice, with the actual movement and the opposite move/stay result that exists for that command in TRAIN. History, command and random noise are held fixed. Scoring both requires both the peripheral and the terrain readouts to confidently recognize the correct motion in both branches. Some contrary instructions would be physically impossible. They test conditional control, not physical plausibility.

| Fit | Both correct, native parent | Both correct, spatial parent | Factual pixel MSE relative to respective parent |
|---|---:|---:|---:|
| No added layer | 2/384 | 0/384 | reference |
| Same new layer, factual loss only | 2/384 | 1/384 | +2.6% / −8.5% |
| Paired viewpoints | 340/384 | 340/384 | +12.8% / +0.4% |
| Paired with factual preservation | **318/384** | **333/384** | **+0.16% / −2.00%** |
| Previous visual correction on native | 346/384 | — | approximately unchanged |

The 95% paired game intervals for the selected layer's factual error are [−4.03%, +4.63%] and [−5.43%, +1.07%]. The two selected variants achieved 302 and 312 paired successes with only the scene cue changed at a fixed bank address. Changing the bank address alone at a fixed scene cue gave zero for both. Using the raw peripheral reader alone gave 346 and 359 successes for the full intervention.

On the first seed, removing the aligned appearance input from paired training gave 141/192 on each backbone and raised factual error 33.4% and 20.7%. Conditioning only the first pass gave 10/192 and 16/192. The first two gave 92/192 and 100/192. Reweighting the factual target fourfold reached 152/192 and 164/192. Only the training-only preservation target met both development thresholds on both backbones. It was locked in commit `4ea49025` before the second seed or long replays. The confirmation seed independently reached 154/192 and 166/192, with factual errors −1.1% and −1.9% relative to its parents. Both seeds use the same screen games and share earlier pretraining.

[Fit comparison](run/screens.json) · [Geometry audit](run/labels.json) · [Intervention code](screen.py)

## Is spatial RoPE doing anything?

With the selected layer, the spatial recipe improved paired switches by 3.91 percentage points over the learned native recipe [1.56, 6.77]. These two worlds also differ in adapted weights. Holding the spatial weights and learned layer fixed and restoring ordinary time-only rotations, including in the prefix, gave 326/384 instead of 333/384. The rotations added seven successes and lost zero, +1.82 points [0.78, 3.13]. That is direct evidence for a small causal effect on this screen. Removing the trained rotations after fitting is a distribution shift.

On the original sampled paths at both 15 and 32, the two learned recipes differed by +2.60 points, with intervals [−0.78, +6.51] and [−1.82, +7.55]. There is no established independent RoPE advantage over those longer horizons. RoPE alone had previously failed. Paired supervision is the dominant lever.

## Matched dreams

All five methods ran on the same 64 episodes. The primary comparison uses the 384 original paths, 64 episodes × two seeds × three original sources of motion. Each driver supplies one step, one gaze and one reward and continuation sample to all methods. Noise is shared. Each method has its own recurrent state and ridge writes. The two new drivers add 256 paths, reported separately to avoid changing the old comparison. Recorded motion and 31 verified alternative game forks supply independent image targets. Each game is one cluster for the 6,000 paired bootstrap resamples. Intervals account for repeated paths but do not establish generalization to new training lineages. The old panels were reused, with no access to FINAL.

| Scene and ridge address agree | Native | Spatial only | Correction | Learned | Learned + spatial |
|---|---:|---:|---:|---:|---:|
| Original drives, 15 steps | 79.4% | 79.9% | 83.3% | 83.1% | **85.7%** |
| Original drives, 32 steps | 61.5% | 58.6% | 75.0% | 74.7% | **77.3%** |
| Each leads its own path, 15 | 80.5% | 82.8% | 83.6% | 82.8% | **87.5%** |
| Each leads its own path, 32 | 66.4% | 66.4% | 75.0% | 71.9% | **78.9%** |
| Recorded movement, 15 | 65.6% | 70.3% | 82.0% | 82.8% | **85.9%** |
| Recorded movement, 32 | 38.3% | 39.1% | 74.2% | 68.8% | **75.0%** |
| Alternate game, 15, 54 paths through horizon | 59.3% | 64.8% | 81.5% | 81.5% | **90.7%** |
| Alternate game, 32, 38 paths through horizon | 50.0% | 50.0% | 86.8% | 84.2% | **86.8%** |

The original-drive primary result for learned + spatial against native is **+6.25 points [1.04, 12.24] at 15** and **+15.89 [9.11, 23.44] at 32**. Per-seed differences were +8.85 and +3.65 points at 15, +20.83 and +10.94 at 32. Both readers tracked every step without interruption on 85.7% and 77.3% of these paths. Scoring only paths through the first sampled termination retained the gain. Restricting to the 48 DEV games gives +4.86 [−0.69, +11.11] and +15.62 [7.29, 25.35]. The primary result uses the additional 16 high-load monitor episodes.

Against visual correction the differences were +2.34 points at each horizon with intervals [−2.34, +7.03] and [−3.39, +8.59]. The point estimates are competitive. The intervals do not prove superiority or equivalence. Pooling all five sources exaggerates the effect against native, because native struggled on the newly generated paths. The two camera readers share evidence and are imperfect even on real frames. The original-drive endpoint test counts every path, without a confidence filter.

[All estimates](run/results.json) · [Independent recount](run/verified.json) · [Replay implementation](matched.py)

## What still fails

| Each method makes its own decisions | Native | Spatial only | Correction | Learned | Learned + spatial |
|---|---:|---:|---:|---:|---:|
| Address equals real position at step 15 | 75.0% | 78.1% | 75.0% | 58.6% | 62.5% |
| Address equals real position at step 32 | 43.8% | 40.6% | 43.8% | 36.7% | 35.2% |
| Both camera readers end at the real position at step 32 | 37.5% | 39.1% | 35.9% | 28.1% | 28.9% |

At 15 and 32, learned + spatial lost 12.50 [−21.88, −3.91] and 8.59 [−16.41, −0.78] points of real endpoint accuracy against native. Through 15 the first mismatch happened on 50/128 runs instead of 34. In 35 of those 50 the game moved while the predictor sampled a stop, compared with 20 of 34 for native. Both visual readers followed the sampled motion on every one of the 50 erroneous steps, and agreed on all earlier steps in 47 of 50. The camera was generally executing the movement it had been given. Independent futures can legitimately diverge from one recording. These are tests of replay fidelity at fixed commands.

The learned spatial variant's image cost through 32, compared with native, depends on what is held fixed.

| Test | Relative map pixel MSE, 95% paired interval |
|---|---:|
| Recorded displacement supplied | −1.2% [−14.7%, +14.5%] |
| Alternate game displacement supplied | −15.9% [−34.5%, +10.8%] |
| Original sampled paths at matching real positions | +11.0% [−2.5%, +27.9%] |
| Each model drives itself, all steps | **+24.4% [+8.6%, +46.8%]** |

On matched original paths at 32, revisited terrain last observed more than eight frames ago was correctly identified on 87.15% of cells for native, 85.36% for spatial alone, 87.35% for correction, 83.35% for learned and 83.07% for learned + spatial. The last arm lost 4.08 points [−6.94, −1.90] versus native. At matching real positions the corresponding archived-cell pixel error rose 16.8% [3.3%, 31.0%]. This is a readout of what gets drawn. It cannot establish corruption of the ridge weights. Recorded creature error (+6.5%) and newly seen cell error (+14.7%) were unresolved. On alternate game trajectories the learned version without spatial RoPE had lower creature-cell error than the learned spatial version by an amount corresponding to +9.5% [3.2%, 18.3%] for spatial relative to time-only. These secondary diagnostics have unadjusted intervals.


## Where path accuracy was lost

**The preceding view is sufficient to change the next motion decision.** On the 89 first misses of learned + spatial by step 32, substituting the real preceding view and lighting, with the same command, head and random quantile, recovered the recorded step 84 times. The motion predictor was fixed throughout. On the entire set of 4,096 real transitions, this replay reproduced 99.73% of steps. [Same-quantile substitution](run/first_departure.json).

I then ran two secondary probes on the ordinary 32 episodes only. These mechanism checks were added after seeing the initial results. They do not select another recipe.

1. Force all methods along the recorded route with the same gaze, sampled reward, terminal and noise. Read what the motion head would have sampled before each next view. A different read cannot change subsequent states. Through 15 steps, the count of paths on which every draw matched reality fell from 46 to 36 out of 64 for spatial and from 41 to 31 for time-only. Swapping **only the features for places visible in consecutive views** from the learned method into its own parent reproduced the learned pass/fail vector exactly in both cases. Substituting only newly exposed cells, non-geographic tokens or lighting left every pass/fail decision at the parent value. The motion head sees a coarse representation. The test manipulates those tokens, not their rendered pixels.
2. That conclusion survives averaging over motion draws. On this fixed sequence of visual inputs the product of correct-step probabilities through 15 fell from 71.2% to 57.4% for spatial and 63.5% to 48.7% for native. The paired losses are 13.8 [3.5, 25.4] and 14.7 [5.5, 24.6] points. The overall average correct-step probability on the entire 32-step forced route actually increased for spatial. Average single-step accuracy can hide earlier departures followed by easier steps. The feedback probe originally stored each batch of four parent identifiers and then four probabilities under one key. The scorer checks and separates those alternating fields. The current writer gives them separate keys.

[Input swaps and survival estimates](run/feedback.json) · [Probe](feedback.py) · [Scoring](feedback_stats.py).

## Cost, reproducibility and scope

One selected fit took 60.8–61.3 seconds of optimization and about 11 seconds to construct the reusable context cache on the 6 GiB RTX 3060 Laptop GPU. Peak allocated memory was 3.58 GiB or less. This is the cost of fitting the extra layer on frozen checkpoints. It is **not** a measurement of online joint training or an estimate for a fresh 25.6M-frame AP1 run.

Full four-stream dream steps including movement, eye, outcomes, denoising, context commit and memory took 140.8 → 143.3 ms for native (+1.8%) and 144.5 → 147.5 ms for spatial (+2.1%) in short synchronized runs. Every measured branch made nine block-0 calls, including the glimpse-only passes and commit. Turning the new module off reproduced the parent exactly. The causal checks and computational limits are in [the reproduction notes](REPRODUCE.md).

Every archived field of all 18,432 previous time-step rows matched exactly in the principal replay. This required pinning Mamba-3 kernel choices on one seed. The first, unpinned replay differed on six movement rows and 791 fixation rows. That replay also found +6.25 and +14.84 points for the learned spatial method at 15 and 32, and a real endpoint regression. It is retained as a [sensitivity analysis](run/sensitivity.json). No parameters were tuned during this recovery. The archived controls were used to identify execution settings independently of the new arms.

These results concern a fixed action schedule, a calibrated discrete movement sensor and short fitted continuations. They say nothing directly about policy return, long online adaptation, camera calibration under rotation and occlusion, or a full AP1 run from scratch. The next question is whether the hidden layer can leave behaviorally important features unchanged when motion and appearance already agree. Correct camera motion is necessary for place memory, and by itself it does not guarantee useful visual predictions.

## Localizing the false stops

I repeated independent dreams for the ordinary 32-game panel. The 64 independent control traces per model matched the original movement, gaze and sampled termination records. For each first false stop I swapped each of the 81 preceding percept tokens separately with the real token for the same location, holding every other token, the lighting, command, predictor and sampling quantile fixed. No replacement ever entered a generated state.

At the 17 first false stops of learned + spatial through 15, replacing just the destination token fixed **17 of 17** draws. It raised the mean probability of the real step from 13.2% to 99.99%. Swapping just the central token or just lighting fixed zero. Across 32 steps the destination substitution fixed 26 of 28. This is a causal test of what input was sufficient to change a decision. The cell was identified using the executed movement for diagnosis. A live agent has no such oracle.

The real terrain labels reveal what changed. Over the full 128 independent paths, 21 of 35 first false stops through step 15 followed an immediate change at the tile the player was about to enter. The game had just replaced a tree with grass in 17 cases and stone with path in four. Native had **zero of 20** false stops on such changes and spatial alone one of 18. In the ordinary-panel subset, all 12 of 12 affected destination tokens were classified as the old terrain by the trained terrain reader. Single-token replacement fixed all 12. This implicates failure to express a just-completed world change. It does not demonstrate that a particular head literally copies pixels, or that all remaining stops have this cause.

[Per-token interventions](run/cell_stats.json) · [First failures against actual game labels](run/changed_terrain.json). The simulator geometry and object labels appear only in evaluation.

## The targeted follow-up

The two tests below are exploratory. The primary comparison above was locked and scored first. Here I tested whether the movement pathway was interfering with a command's effects when the command itself already determined body displacement in the sample. There are 13 commands with one observed displacement in the training fragments and four with two. No game action identities or labels were provided to either intervention. Each follow-up driver reproduced all 18,432 archived reference rows on its relevant paths. These tests reuse the same games.

**Rescale the hidden layer by the deviation from the expected movement.** I trained the same paired layer with the same preservation loss and replaced the output projection with a bias-free one. A bias-free linear map of displacement minus the empirical TRAIN mean displacement for the command multiplies the preceding layer's activations. It gives exactly zero added hidden signal at that mean. This rescales the signal on ambiguous commands too. It retained terrain accuracy (87.41% with time, 86.87% with spatial, through step 32) but lost control. On the spatial parent it followed only 26/192 contrary moves and 178/192 contrary stays. Both instructions succeeded on 192/384. The native version had 186/384. The spatial variant's camera agreement versus native gained 2.60 points [−1.30, +7.29] at 15 and reached 65.9% at 32. **Reject that rescaling.** [Screen](run/contrast_screen.json) · [Replays](run/followup.json).

**Remove only the extra hidden signal on commands with one observed displacement.** This intervention leaves the original spatial adapter and all its learned weights intact. I suppressed its contribution for the 13 empirically constant commands only. All commands tested in the move/stay intervention have variation. That screen is therefore unchanged by construction. This is a diagnostic using a finite sample, with a hard distinction that would be inappropriate for noisy continuous odometry.

| Spatial model with paired training | Full layer | Selectively disabled | Native AP1 |
|---|---:|---:|---:|
| First false stop just after a clearing through step 15, out of 128 paths | 21 | **0** | 0 |
| All first false stops through step 15 | 35 | **18** | 20 |
| Scene agrees with address on the original paths, 15 | 85.7% | **86.5%** | 79.4% |
| Same, 32 | 77.3% | 76.3% | 61.5% |
| Independent address agrees with game, 15 | 62.5% | **75.0%** | 75.0% |
| Same, 32 | 35.2% | 39.8% | 43.8% |
| Revisited terrain correct through 32, original paths | 83.1% | 83.6% | **87.1%** |

The path recovery at 15 compared with the unrestricted layer was +12.5 points [5.47, 20.31]. At 32 it was +4.69 [−1.56, 11.72]. Six of 57 first false stops by 32 still followed a clearing. On original movement paths the camera gains over native were +7.03 [2.08, 12.76] and +14.84 [8.85, 21.61] points. Remaining costs include −3.53 points [−6.23, −1.47] on returning terrain and +16.9% [4.9%, 32.2%] on full self-fed image error through step 32.

The comparison isolates interference from applying the module to the empirical constant-displacement group. It changes that whole group and hence subsequent histories. It cannot assign all of the effect to any single command. Terrain recall still falls when this interference is removed. A robust solution needs to keep independently changing scene content and remembered places intact, including during motion. The finite-support switch is useful for diagnosis and is not a canonical design.

[Fixed-weight isolation](run/lesion.json) · [Change cohorts](run/followup_changes.json) · [Implementation](contrast_replay.py)
