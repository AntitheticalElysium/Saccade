# Can localization start with AP1 if nobody supplies pose or distance?

28 December 2026 · [Plan](PLAN.md) · [Short optical fits](LOCAL.md) · [Actual world integration](BRIDGE.md) · [Estimated inputs to the motion teacher](XFER.md) · [Combined inputs](COMBINED.md) · [Matched teaching](MATCHED.md) · [Step cues](INNOVATION.md) · [Uncertainty](PRECISION.md) · [Imperfect teaching instrument](BETWEEN.md) · [Unknown calibration](INTRINSICS.md) · [Joint learner](../20261228_camera_world/RESULTS.md) · [Clock](../20261228_maze_clock/RESULTS.md)

![How a view is predicted, observed and remembered, with the measured depth, drift and old-address results](camera.png)

**Yes for learning local geometry. Global reliability is still an open problem.** Give the model one way of describing the camera, and distinguish what it believes before a view from what it believes after seeing it. Train from the first observations. A relative motion sensor, when available, supplies a physical unit. Two images also contain a teaching signal, without a separate depth model trained elsewhere. The 96-maze test shows that this can recover useful surface distances from the coarse view. It also shows why success at distance estimation can coexist with very poor access to the right old evidence.

This work is isolated. The staged parent in [99ac427d](../20261227_ap16_mazes/PLAN.md) already includes Mamba's three reads before layers four, five and six. That parent still uses exact geometry. I built a separate from-scratch CPU integration reference. The four layers before the look and four after it belong to **AW1**, as clarified by the user. **No motor, imitation or recommended actions** enter any AP1 test here. The executed command can be part of the physical record even when there is no expert.

## 1. One spatial estimate at two times

| When | Available information | What Saccade does |
|---|---|---|
| After taking an action, before the new picture | Earlier belief, action history and any independently measured step already available | Advance the last estimate. Predict the view and ask the store from this prior |
| Once the current picture exists | Actual sensory samples, prior, previous views and older filed evidence | Estimate what shifted, how distant the surfaces might be and whether to revise the estimate |
| When writing | Corrected pose, camera-relative surface information, uncertainty, actual observation and interpreted state | Append one encounter, retaining which parts were sensed or inferred |
| On later observations | The old rows and the new estimate | Test whether a correction made later information more predictable. Make a new correction if warranted |

This is a relative localizer. Choosing a different origin or north should change no behavior. It does not infer planetary coordinates from scenery. Nor should an imagined observation count as independent confirmation of an imagined step.

**Two separate failure modes.** When one coordinate frame is wrong, a better alignment may make many old observations useful again. When an object moved, the right response may be to discount a particular old observation without moving the camera. The [preceding test](../20261227_localization_review/RESULTS.md) showed a third way to get a better picture score by simply moving to a pose with fewer conflicting memories. That is why I would retain ordinary G1 but avoid asking it alone to discover camera geometry through the current hard candidate lookup.

### What the existing maze system assumes

I traced more than the position column. The loader exposes a fourth image channel in the periphery and the sharp glimpse. Its geometry includes world points, the camera transform, camera location and an exact short displacement. That motion is copied into the felt input, memory and movement target. The range readout is fitted against the exact log depth at the cell center. The pose and points also affect the temporal rotations, long recall, the eye's history, credit and the evaluator. Zeroing an absolute position alone would leave several ways of supplying the answer. [Loader](../20261227_ap16_mazes/build.py) · [Sensor convention](../20261222_maze_3d/convert.py) · [Embodied design](../../../saccade/design/EMBODIED.md)

I separated quantized RGB, commands and the substitute instrument into physically distinct tensors. The video fit opens RGB alone. Colors reach it at the same 27 × 27 samples Saccade sees before fixation, the rounded 3 × 3 adaptive pooling of every 7 × 7 cell, with no extra view of the full picture. The optical module never sees rewards, semantic categories, requested objects or a previous network trained with privileged geometry. [Sensor boundary](data_view.py) · [Fit](fit.py)

## 2. A teaching signal available immediately

The proposed addition is one short-range consistency check. A single motion of the camera has to explain how many different surfaces appear in a neighboring view. For an observed ray, predict the distance, transform its point into the other camera using one shared relative movement, and compare the two observations at corresponding image positions. Train both directions. Fitting point correspondence inside a real image can provide local derivatives even when long memory still retrieves the wrong place.

```text
point in this camera       = depth × calibrated ray
point in the other camera  = rotate(point) + translation
predicted source pixel     = project(point in the other camera)
loss                       = robust color mismatch at that pixel
```

I used a small edge-aware smoothness prior on log depth and omitted out-of-frame projections in the fit. I kept the coverage and a copy fallback for judging. No fabricated view or simulator position is the target. This is **additional self-supervision** from real observations, not a finding that the unchanged AP1 loss teaches everything. The prototypes use small convolutional range and displacement readers, 51–100 thousand parameters, outside the actor. [Geometry](optics.py) · [Optical readers](view_model.py)

The calibration was available from the camera definition, including its fixed pitch and intrinsics. Translation is planar and rotation is yaw. I verified the forward projection against stored geometry separately. The rigid transformation generalizes to 3D, but these learned estimators have not been validated on moving cameras with variable pitch, roll, nonconstant height, rolling shutters, terrain or moving objects. The video motion estimator in particular measures horizontal displacement profiles suitable for this body.

### What can and cannot be recovered without a sensor

Perspective projection divides by distance. Multiply every depth and translation by the same positive constant and the observed pixels stay put. With pure rotation the same is true for an independent rescaling along each ray. Both checks moved normalized pixel coordinates by at most 7.2 × 10⁻⁷ in float32. More data alone cannot break this symmetry for an arbitrary recording. [Numerical check](evidence.py)

- **Calibrated camera with relative motion.** A short measured baseline supplies scale. A global position is unnecessary. A drifting wheel estimate is useful over short intervals. It can carry systematic error, so train and evaluate on both reliable and unreliable readings.
- **RGB and commands.** Learn a prior from executed commands and a retrospective correction using the actual view. Commands alone do not report collision, slip or an external push. A command in metres is an anchor only to the extent that its execution is known.
- **RGB alone.** Estimate relative motion after seeing the pair. Use a common arbitrary unit per coherent trajectory. Expect ambiguity on pure turns, textureless regions, independently moving foregrounds and cuts. The motion-conditioned world still needs a prior that does not see the missing frame. For a recording without commands use a masked command or separate observation-only exposure, with uncertain future motion. Do not silently use the realized image motion as an input to a scored forecast.
- **Later metric information.** Calibrate the unit when trusted stereo, a motion baseline, known camera-to-body geometry with an observable reference, or an adequate inertial/odometric stream becomes available. A gravity direction constrains tilt but supplies neither metric distance nor an absolute heading by itself.

## 3. The measured local results

All primary fits used the same 96 TRAIN maps, 2,400 updates and 48 adjacent pairs per update. The 24 MONITOR maps were used for the initial checks. The four DEV shards contain 96 different 1,000-step walks, equally split by size. FINAL was left alone. This is one fit per condition. The intervals in [the evidence table](evidence.json) resample mazes.

For the unanchored models I report one common multiplicative conversion per model from the MONITOR set solely for physical scoring. It is applied identically to motion and depth and never goes into a model. There is no per-map alignment or scale fit on DEV. The address score is invariant to the unit if both quantities move together. The raw distance numbers below make the difference clear. Range success uses ratios strictly between 0.8 and 1.25 on finite samples under 25 m. These are approximately 71% of the rays. Severe errors still occur.

| What estimates a step | Distance success | Mean step error | Yaw error per step | Error at 64 steps | Error in heading at 64 |
|---|---:|---:|---:|---:|---:|
| Video only | 73.6% | 10.7 cm | 1.56° | 4.37 m | 29.28° |
| Recent commands only, RGB still predicts depth | 89.1% | 4.1 cm | 0.18° | 1.37 m | 3.73° |
| Commands plus observed image pair | 89.1% | 4.0 cm | 0.23° | 1.26 m | 3.94° |
| Noisy local instrument | 89.0% | 2.6 cm | 0.22° | 0.56 m | 1.87° |
| Exact local instrument | 91.2% | 0 by construction | 0 | 0 | 0 |

These are camera tests over real recorded histories. The step inferred from a pair uses the second image. That column cannot be sold as predicting movement from the first image. The position test composes the estimated steps over 64-step segments. The exact condition uses a displacement calculated by the simulator as a reference instrument. The noisy condition adds a random scale bias per trajectory, step noise proportional to distance and turn noise. It does not model every rover fault. The strong fixed range baseline, a per-ray median learned from **true** ranges on MONITOR, scores 57.3% on DEV. [Baseline](address_benchmark.json)

The commands-plus-images model scored **74.9% without any scale adjustment**, and 89.1% with the single monitor conversion. As a separate test I set the unit using only the ratio of distances traveled in the first 64 steps of a noisy movement stream and the estimated movements. On subsequent frames the score was 87.5%, with no true range or global position used to set that unit. Mean subsequent path error was still 2.72 m. On video alone that calibration did not solve drift. [Calibration method](calibrate.py) · [Numbers](calibration.json)

### Blind control and alternative losses

On 20,059 ordinary open movements, the command reader erred by 4.2 cm. On 62 executed first contacts where a wall changed motion it erred by 17.2 cm, and by 41.9 cm on another 152 contacts. Adding the observed pair gave 4.1, 16.8 and 35.6 cm. This corpus is easy to predict blind over most steps. The rare contacts are where the agent most needs to recognize a failed movement. These are actual executed transitions. The full six-way simulator fork is a separate prediction test.

I also trained on four-frame groups with the same observation count. The additional baseline spanning three movements slightly improved the video-only distance score to 75.7% without resolving long drift. Adding a direct range-agreement pressure as a normalized difference between projected and estimated range hurt. Video-only success fell to 41.3%, and combined to 65.8%. The noisy instrument retained 90.2%, but its mean absolute relative distance error rose from .309 to 1.398. The common percentage alone would conceal that tail. [Implementation](chords.py) · [All cases](evidence.json)

A single pose estimator with random withholding of the image or command signal fared worse at mixed inference. The explicit command prior and visual residual were better at range and movement. Yet using the command prior alone to carry position preserved more old addresses than accepting the visual update on every step. I would make corrections optional. [Controlled inputs](AVAILABLE.md) · [Learner](joint_view.py)

### Direct alignment is a check, not a universal correction

I tried three local robust geometric updates of the same brightness residual. For weak video-only initial estimates, mean path error went from 14.91 to 12.70 m, the same comparison with a wrong source image reached 19.18 m. With the command prior it rose from 3.19 to 4.29 m, with noisy movement from 1.26 to 2.59 m. Even **one** update made the latter worse at 1.56 m despite improving individual step error. Repeated small biases matter. In every unshuffled case measured brightness mismatch fell. These means cover the whole trajectory. [Protocol](ALIGN.md) · [Direct solver](align.py) · [Camera](align_video.json) · [Wrong source](align_video_wrong.json) · [Command](align_residual.json) · [Noisy instrument](align_noisy.json)

## 4. What that means for shared memory

The earlier position test could count a surface even when it had been visible recently. Here the [independent rendered-surface judge](../20261223_maze_judge/panel.py) defines old returns by visibility and absence for at least 65 steps. There are **11,349** such cells. For 9,944, at least one previously recorded cell center lay within 25 cm of the true surface point and projected into this cell using correct geometry. Some earlier sightings simply lacked such a center. I froze those 124,693 eligible source–target pairs before checking each alternative geometry.

The first column below shows whether the **newest eligible** occurrence still reached its original cell under estimated geometry. The second asks whether *any* eligible occurrence reached it. These are geometrical opportunities for recall, conditional on having a usable previous sample. Neither measurement says how the learned attention used the result.

| Estimate used before the new exposure | Newest reaches cell | Any reaches cell |
|---|---:|---:|
| Perfect motion and depth | 99.95% | 99.99% |
| Perfect motion, fixed per-ray median | 61.3% | 85.3% |
| Video only, last step extrapolated | 1.7% | 4.5% |
| Command history estimates motion | 22.4% | 38.9% |
| Both cues update the trace, command model predicts the next move | 20.5% | 37.9% |
| Noisy movement, learned depth | 26.9% | 48.6% |
| Exact movement, learned depth | 77.5% | 93.9% |

The mixed-cue diagnostic uses two independent fits. I converted between their units using the ratio of their predicted mean travel on a training shard, with no test distance as input. The separate [single-system residual fit](address_residual_2401_2400.json) reached 25.5% newest and 44.3% any using its own prior. Its command-only path reached 34.8% and 55.3%. A naive visual correction can undermine an accurate command model.

**What is missing?** With video-only estimated motion and accurate range, only 1.8% of the latest eligible samples reached the cell when judged after seeing the frame. With the video range reader and accurate motion, 58.8% reached it. For RGB and actions, the corresponding figures were 20.4% and 74.3%. These surgical controls change one field and grade after observation. They identify trajectory drift as the major bottleneck for this camera. Range precision still matters a great deal to *correcting* that drift.

**Why report the newest and the union?** If position never advances and range is fixed, about 40% of these returns still get some candidate by coincidence, but only 7.5% get the latest one. Permuting estimates of depth between mazes of the same size while holding true motion also retains many candidates. Spatial structure and redundancy make an uncalibrated coverage number optimistic. [Physical scorer](addresses.py) · [Controls](controls.py) · [Paired summary](evidence.json)

## 5. What Claude's movement teacher establishes

The teacher uses one estimate of a short walk, corrupts that trace further and asks how to recover by looking at already filed views. The attractive part is the direction of transfer. Where short movement is trustworthy, it can teach the correspondence. When the movement later fails, the correspondence can help. A shared bias in both traces remains unobservable.

The original task still supplied the fourth channel to the visual code, the correct 3D point to registration, and a validity mask obtained from the true distance. Agent weights were also trained in the presence of depth. I changed the live inputs one at a time. This checks whether already acquired skills transfer. It does not establish learning from a camera alone.

### First transfer, 20 small mazes

Same seeded noisy steps from reset, 12 cells, 1,024 past samples, single-step walk and the 3,000-update pilot-exact reader. Mean position error after step 200:

| What was supplied | Error |
|---|---:|
| Integrate steps only | 1.690 m |
| Measured range everywhere | 0.711 m |
| **Inferred range in the visual code**, true points and mask | 0.700 m |
| True range in visual code, **inferred points and mask** | 1.249 m |
| Inferred range everywhere | 1.256 m |
| Inferred everywhere and shuffle visual associations | 1.650 m |

With entirely accurate steps and no need for correction the first reader still introduced 0.127 m with measured geometry and 0.866 m with estimated geometry. With both visual and geometric inputs inferred, the cost relative to measured input on noisy steps was 0.545 m [0.354, 0.767]. This is the second snapshot on which the same effect occurred. It localizes the main cost to constructing and judging the 3D evidence, rather than needing a perfect depth channel for recognition. The cause could involve both the points and the eligibility mask. [Protocol](XFER.md) · [1,000 updates](transfer-1000-1024-12.json) · [3,000 updates](transfer-3000-1024-12.json)

### Teaching on the available signals

I trained three diagnostic readers from scratch, each on the same 96 training mazes. All used a fixed randomly initialized visual encoding with the depth channel blank. For each fit the uncorrupted teacher is only a less degraded *estimate* from either a noisy motion instrument or the learned command model. No true trajectory is used as a position label. The controls are in [the protocol](TEACH.md). The small GRU is Claude's stand-in for Mamba and has its own training budget. All figures here use 40 walks, half small and half large.

| Inputs to the diagnostic | Integrate only | Consult all history | Shuffle the old looks | Only recent observations |
|---|---:|---:|---:|---:|
| Noisy movement and learned range | 2.115 m | **1.637 m** | 1.807 m | 2.123 m |
| Commands, RGB and no movement sensor | 3.170 m | **3.071 m** | 3.087 m | 3.192 m |

On the instrument condition the improvement over recent-only was 0.485 m [0.393, 0.575] and over shuffled appearance 0.170 m [0.133, 0.210]. Those contrasts overlap and cannot be summed. Training with inferred points instead of measured ones and then testing both on inferred points saved only 0.036 m [0.021, 0.050]. The reader still introduced 0.281 m [0.243, 0.319] on clean motion. Only 13% of actual positions were in the heuristic 95% circle, and the share of older corresponding points aligned within 25 cm rose from 5.6% to 7.4%. This is not sufficient evidence for dependable localization.

In the command-only teaching condition the benefit of the right appearance versus shuffled appearance in physical accuracy was just 0.016 m [−0.0002, 0.0325]. However, older-point alignment improved 2.32 percentage points [1.60, 3.12] against that control. Internally aligning previous sightings and locating the agent in the true world are different skills. [Detailed results](own_teacher.json) · [Contrasts](evidence.json)

The surface-consistency diagnostic here uses the original old-voxel convention. It places the true local rays at the estimated camera positions for grading, isolating trajectory quality from depth. It can include surfaces seen again recently and has a different denominator from the earlier rendered-surface test. Only the previous section measures the actual opportunity to retrieve the correct filed point before the image arrived.

### A data-lineage warning

The original `walk-pilot-exact.log` said 52.73% and 1.43 m. The later file with the same walk name, generated after the evaluation code changed, scores 42.90% and 0.647 m when read through Claude's evaluator. The filename omits the retrieval budget, block schedule and source version. I kept the readouts separate and recorded the [hash of the latter trajectory](gauge-pilot-exact-own-old-poor.json). On that file a post-hoc rigid alignment using the full trajectory lowers 0.647 to 0.393 m. Such an alignment is a diagnosis of correlated frame error, not a legal input. The 95% Gaussian-style circle covered 50.9% of the original anchored errors. Allowing a heavier-tailed two-dimensional Student scale brings it to about 67.5%, still well below 95%. For a precise uncertainty test retain the full covariance and evaluate the specified scoring distribution, not only a circle based on its mean diagonal.

### The stronger reader and replay

I repeated the transfer on Claude's later reader, trained partly on its own filings and run in 64-step blocks. With matched draws, noisy steps gave 1.69 m mean error uncorrected, **0.50 m with measured depth** and **0.67 m with estimated depth**. Old-point alignment fell from 41.2% to 20.7%. Replacing only the depth channel used for appearance gave 0.50 m again. The main issue is where and how reliably each surface is placed. On perfect movement the later version introduced 0.045 m with measured range and 0.214 m with inferred range. The same reader, given a command-based path with no movement instrument, reduced error from 2.59 to 1.60 m. These are transfer results from a privileged reader. The high-level lesson survived the changed test.

I also evaluated the addresses in Claude's separate replay outputs. Two retrospective updates raised the fraction of newest physically eligible samples reaching their intended cell **before the next observation** from 47.7% to 57.7%. At the same time, coverage of the nominal 95% ring dropped to 31.9%. Every graded request uses the older positions as they were filed at that time. [Replay, versions and controls](REPLAY.md)

## 6. A real AP1.6 wiring test

I ran an isolated integration with the staged six-layer Mamba, three successive retrievals, the actual record and belief, the full denoiser and four spatial read rounds, the pixel grounding losses, reward, continuation, movement and distance readouts, all starting fresh. The shared field projections and the spatial estimate participate in the same backward pass. No actor was instantiated. The reference uses the existing recurrent CPU equations and a literal differentiable version of the camera's segmented softmax. This first prototype has no active eye. The [second integration](../20261228_camera_world/RESULTS.md) exercises the GPU learner, active rollout and time of publication separately.

The camera uses just the real coarse color view and the previous eight commands. A prior is produced before the new view and the visual update after it. A small spatial question accompanies each of Mamba's existing retrievals. The current code uses learned surface similarity and a geometric fit with an empty choice. Mamba can admit or withhold the geometric update. A causal filter advances from the **same incoming estimate** each round. Earlier evidence is read from the world store. There is no separate recurrent map network. An uncertainty signal is exposed to the belief, but this short test does not establish calibration. The original distance and displacement readouts use detached estimates as targets for future imagination, with no depth or move labels. The optical readers in this fixture receive their separate view-consistency gradient. Hard candidate selection has no path back into a metric pose. A nonzero gradient on a learned message should never be mistaken for a guarantee that the corresponding pose is right.

| Check | Observation |
|---|---|
| Drop the simulator geometry array and invert every depth byte | Identical training input |
| First backward, empty store | Range and both motion paths received gradients. No old candidate was used |
| Later backward with history | Nonzero question, value and spatial update gradients at all three depths |
| Replace the current and later images and later commands, score the unobserved prediction at zero signal | Earlier outputs and the current prior unchanged, including the current coarse prediction |
| Same intervention after the image is seen | The filed estimate at that cue changed, and subsequent predictions changed |
| Withhold old spatial evidence | Zero acceptance in the spatial question, different posterior |
| New world with identical local observation | Pose and prior equal. Maximum early picture discrepancy 1.5 × 10⁻⁸ |
| Save and restore | CPU update loss, gradients, optimizer, geometry carry, memory, model and RNG all agreed |

This is a short test on one real stream over four eight-frame updates plus a matched next update. The checkpoint was serialized and reconstructed in memory. It tests **the existence, direction and timing of the pathway**. There is no endpoint learning result here. The eight-frame prefix remains, and all scored comparisons of forecasts are made before using the actual new observation. The reference is deliberately in a different folder from the planned run. It does not support a production launch, the full long-block eye or a rollout.

[Bridge](bridge.py) · [Training fixture](exercise.py) · [Backward measurements](fixture.json) · [Adversarial checks](causal.py) · [Results](causal.json)

## 7. What the literature contributes

- **Movement can teach visual stability.** In flies, the relation between visual cues and heading changes with sensorimotor experience. This motivates maintaining the compass while learning which cues can correct it. The experiments concern heading and say little about metric translation. [Fisher et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7753972/) · [Kim et al.](https://pubmed.ncbi.nlm.nih.gov/31748750/)
- **Vision and self-motion constrain each other.** Macaque MT responses combine retinal motion with eye-movement signals for interpreting motion parallax. Visual landmarks can also change the gain of path integration in rats. This motivates treating discrepancies over several views as potential evidence of a change in the sensor, even before recognizing a specific place. [Nadler et al.](https://pubmed.ncbi.nlm.nih.gov/19709633/) · [Jayakumar et al.](https://pubmed.ncbi.nlm.nih.gov/30742074/)
- **Memory can supply a corrective hypothesis.** The Tolman–Eichenbaum Machine retrieves candidates from observations and combines them with an integrated state. The landmark inference in appendix D of GTM-SM is close to our question. These models do not validate our particular continuous filter, three rounds or treatment of depth. [Whittington et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/) · [GTM-SM](https://arxiv.org/pdf/1804.09401)
- **Previous engineering results put limits on the analogy.** Learning a camera and depths by rendering observations is established. Occlusion, stationary areas and moving surfaces make the objective ambiguous. Longer range consistency may reduce scale drift in a particular model. Our particular extra penalty worsened the two unanchored fits. Velocity measurements provide a useful independent source of metric scale. [Zhou et al.](https://arxiv.org/pdf/1704.07813) · [Godard et al.](https://arxiv.org/pdf/1806.01260) · [Bian et al.](https://arxiv.org/pdf/1908.10553) · [Guizilini et al.](https://arxiv.org/abs/1905.02693)
- **A drifting odometer is a partial teacher.** Nava and colleagues combine odometry with detections that can be sparse. Their evidence does not show that shared drift can be removed using the same odometer alone. [Nava et al.](https://arxiv.org/pdf/2103.12007)
- **Internal consistency can overstate physical confidence.** An uncertain observation and its later retrieval share error. Classical SLAM also has failure modes in which an estimator incorrectly gains confidence in unobservable directions. That is a reason to check anchored and relative errors separately. The specific theorem concerns a different filter. [Huang, Mourikis and Roumeliotis](https://doi.org/10.1177/0278364909353640) · [Direct visual odometry with learned uncertainty](https://arxiv.org/abs/2003.01060)

## 8. My recommendation for the two stages

**AP1.6.** Keep the three reads. Give the system one estimate and the right to decline a correction. Begin with real relative measurements when present, and the small cross-view lesson wherever the camera moved. Let uninstrumented clips teach shared visual structure without requiring them to supply absolute scale. Preserve which sources were present. During a short, reliable portion of an experience, hide or degrade some available evidence, and learn what can be recovered. A sensor-derived or video-derived target must carry its own uncertainty. Keep a clean, uncorrupted path in the comparisons. Do not train the long reader to treat an entire integrated walk as a precise target when the unobserved drift is the very thing that needs correcting.

One useful test is to compare a possible correction to staying on the next few independently observed views. Keep a separate way to decline a bad visual recall. Inspect whether evidence is being recovered, including on long returns at ordinary spatial resolution. Require low intervention on accurate movement, less drift than the appropriate blind baseline, a loss under plausible misleading evidence, proper uncertainty coverage and better actual future pictures. Repeated views of the same surface need not earn repeated independent confidence. I would start without a pose graph or additional map writer. No one of these short experiments justifies replacing the exact reference in an expensive headline run without such a check.

**AW1.** Use the proposed split motor, with one set of tokens advanced through four layers, then updated after the gaze through the last four. Only here does the demonstrator's desired action enter training. A goal or intention may direct a future fixation toward a discriminating landmark. That is a testable use for the existing motor–eye pathway, not evidence of a gain in action here.

**Rover.** Start inside a locally calibrated body frame. Anchor distance through measured motion, stereo, known physical baselines or appropriate sensor fusion. Distinguish individual displacement error from sustained changes in travel distance per wheel rotation. Recheck everything with uncertainty in depth, timing, pitch and roll, and with scenes where moving foreground objects disagree with a stationary background. A predicted image in a dream cannot be a fresh measurement of location.
