# When Saccade can recall the wrong physical place

The motion-drop result measures a world model receiving a corrupted trajectory. Both place writers receive that same trajectory. The canonical Craftax loader supplies displacement from simulator states. The frozen AP1 dream benchmark also supplies the recorded trajectory. Predicting the motion of a free dream and localizing a physical robot have different evidence available.

## What supplies the position today

[S0 replay](../../../saccade/eval/labels.py) records the simulator's player position. [The canonical loader](../../../saccade/data.py) supplies each frame's position minus the episode's starting position. Training and the monitor pass this to [the place memory](../../../saccade/train.py). The streaming interface accepts a caller-supplied position. The [AP1 dream evaluator](../20261211_orthogonal_place/dreams.py) calls it with the recorded position at every generated step, including when it samples its own gaze and outcomes. Decision 6 [records free-dream motion as open](../../../saccade/design/AGENT.md).

The loader matched the saved positions at all 2,566,509 TRAIN/monitor and 305,907 DEV frames, after subtracting the episode origin. Every one of the 2,863,338 transitions was stationary or a single-cell translation. In a separate check, we reran the game engine from its keys and recorded actions for 129 frames in each of 18 games across the three splits. All 2,322 positions and all 2,322 rendered images matched. The sensor records executed motion. In DEV, 29,512 of 137,166 movement commands produced zero displacement. [Census](run/cohorts.json) · [Independent engine replay](run/engine.json).

## What went wrong in the artificial outage

The learned camera correspondence compares the phase of an estimated body position plus a screen-cell offset against the same quantity at earlier positions. It scores agreement between two spatial estimates. Both can agree while referring to different physical cells. A constant error cancels between the two sightings. A change in error between them shifts the match. Corresponding old observations can also end up split across estimated addresses, or physically different observations can enter one estimated address.

| 16 high-load games, 341 archived cell targets | Correct physical donor / routed |
| --- | --- |
| Clean sensor | 341 / 341 |
| Same translation applied to the entire episode | 341 / 341 |
| One actual movement silently dropped at the median movement of each game | 188 / 338 |
| Same clean history, current query displaced by one cell | 0 / 279 |
| Original 10% unflagged drop mask | 32 / 317 |

Over that original corrupt panel, 1,622 of 5,788 distinct estimated addresses within episodes received more than one physical pose. These addresses accounted for 13,746 of 26,112 observations. Across all three cohorts, draws and interventions, the physical donor was correct exactly when the estimated error was the same at the two sightings (27,660 routed occurrences, with repeated episodes). A shared translation tests the correspondence only. The banks can still have position-dependent learned keys or priors. The donor audit scores the first eligible occurrence, the one that defines the router's choice. Looking at the latest eligible occurrence of those same chosen addresses yielded 64/317 physically correct. Across the contributing occurrences at each chosen address, the average correct fraction was 13.3%. The denoiser receives a learned aggregate and cannot be assumed to copy the first occurrence. Furthermore, 178/317 selected donor cells had the right terrain type, even though only 32 were the same physical place.

Tightening the geometric similarity threshold from 0.705 to 0.99 kept exactly the same 317 donors. Even a threshold of 0.999999 retained 153, only 26 physically correct. On 1,036 ordinary DEV targets and 439 previously untouched monitor targets the clean router was also physically correct on every target. Across three 10% drop tapes, the fraction correct among routed targets was 19.7% on the original high-load set, 25.4% on ordinary DEV and 14.0% on the other monitor set. These are imposed perturbations. [Per-episode audit](run/route.json) · [Overlapping addresses and score thresholds](run/collisions.json).

The frozen location frequencies, learned camera offsets and world-cell mask were bit-identical between the compact and ridge checkpoints for both training seeds. Switching the writer cannot change which prior physical occurrence this router nominates when given the same position tape. [Buffer comparison](run/buffers.json).

## Crossed prediction tests

We independently set the trajectory used for the router's donor selection and the one used for the writer's address binding. For an oracle-correct donor under corrupt storage we looked up the pose at which the writer had actually stored the selected old occurrence, including any entries sharing its estimate. Contextual writes can be affected by earlier reads, as in the real architecture. The crosses separate these two interventions across the entire history.

With the compact bank and noisy writes, restoring the correct donor selection reduced archived-cell pixel MSE by 63.5% [36.3, 78.5] and 59.5% [29.6, 77.1] across the two training seeds. Correcting only the write addresses under the wrong donor selection reduced it by 12.9% and 14.5%, with both intervals crossing zero. With an oracle router, the uncorrected binding still costs 23–27% versus clean memory. Native ridge follows the same ordering. Holding all slow weights fixed and swapping just the bank reverses the relative ranking under drift, across both slow-weight families and both seeds. The clean compact advantage ranges from 18.0% to 23.4%. Under drift the same bank swap costs 15.0–19.6%. [Factorial and same-weight comparisons](BENCHMARKS.md).

![Physical donors and crossed prediction losses](location_diagnosis.png)

### Why a better writer has a larger penalty under drift

On seed 73034 we held the ridge world's slow weights fixed, switched the fast writer, and replayed the same unflagged dropout. At each scored frame we changed only how much of the stored evidence the denoiser received above its learned empty prior. All deposits and their earlier contexts stayed intact.

| Physical donor and factual terrain | Cells | Empty, compact | Quarter-strength compact | Full compact | Full ridge |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct physical cell | 32 | 0.01522 | 0.01068 | 0.00596 | 0.00663 |
| Different physical cell, same terrain type | 146 | 0.00882 | 0.00686 | 0.00489 | 0.00515 |
| Different physical cell and different terrain type | 139 | 0.01886 | 0.02196 | 0.06321 | 0.05311 |

These are archived-cell RGB mean squared errors. On the 139 visibly conflicting cases full compact cost 19.0% [2.1, 43.4] against full ridge. They accounted for 104.4% of the net compact-minus-ridge excess squared error on this run because improvements elsewhere partly offset them. On wrong physical donors, the compact bank injected 16% more squared feature energy than ridge on the same weights. The dose intervention shows that increasing the wrong evidence actively worsens those predictions. Correct evidence helps more at full strength. Blanket attenuation sacrifices that benefit. The donor's terrain type here is the terrain at its nominated occurrence, not a decode of every historical value in the aggregate. The type is solely an evaluation label. [All doses and cohorts](BENCHMARKS.md).

## A shorter branch can encounter the same error

We ran the historical learned Classic motion head on its original P1.5 observation tokens from 120 DEV episodes. Each measured window starts at its correct location, receives the recorded commands and sees the real preceding view each step. On one sampled step it matched the recorded displacement 98.8% of the time. After 16 steps its cumulative pose matched 86.6% of the time, and after 32 steps it matched 77.3%. On the selected archived returns after 16 steps, 4,213/5,049 routed donor occurrences were physically correct across four draws. On the 32-step branches that was 3,811/5,008. These tests isolate motion errors with favorable visual inputs. A sampled trajectory can be a valid alternative to the recorded trajectory. The [historical world replay](../20261124_learned_location/RESULTS.md) additionally measured a 56.3% recorded-position match at step 16 using self-generated views in that different world. [Window and branch measurements](run/cohorts.json).

## An observable discrepancy in current AP1 dreams

On 32 ordinary held-out starts per writer, we ran 32 steps with two noise draws, the learned eye, sampled outcomes, recorded actions and a clean 128-frame warm-up. The bank received the recorded motion. We independently registered consecutive generated views using peripheral tokens and a fitted terrain readout. On every candidate camera displacement the same 30 interior background cells are compared. A high-confidence reading requires both methods to choose the same displacement and both best MSEs to be at most 80% of their runner-up MSEs. Raw pixel registration additionally checks the real controls. These readouts share a perceptual representation. No simulator truth exists for the generated frames.

| Apparent camera displacement | Ridge | Compact |
| --- | --- | --- |
| Clean real controls, correct / confident | 1,005 / 1,005 (1,024 possible) | 1,005 / 1,005 |
| Supplied pose, mismatches / confident dream steps | 151 / 1,992 (7.6%, episode interval 5.1–10.2%) | 147 / 2,009 (7.3%, 4.5–10.4%) |
| Starts with at least one confident disagreement | 23 / 32 | 23 / 32 |
| Among fully confident 32-step paths, apparent cumulative shift matches supplied endpoint | 16 / 36 | 18 / 38 |
| First frame of the held-position counterfactual, apparent moves with a stationary address | 25 / 61 confident draws | 25 / 61 |

Both models had zero high-confidence disagreements on the first frame of the unperturbed runs. In the held-position control, history, command, noise and starting memory are identical on that first frame. The pose supplied to the bank can be held still while the picture moves. The native sampler receives the command, temporal context, belief, record and place read. The current recipe has no separate input guaranteeing that its generated camera follows the displacement used for addressing. The full dream is generated on an overlay. These results test consistency inside the branch, and do not imply corruption of waking memory or that every alternative to a recorded action outcome is invalid. [Camera trajectories](run/camera_stats.json) · [Reader and coverage breakdown](BENCHMARKS.md).

## What can be recovered after a real observation

On the same historical 120 DEV games, we hid 4,871 readings with a fixed random 10% mask. Exactly 1,846 of these hid a real move. Treating missing as zero missed all 1,846. Supplying the older trained motion model's mode made 20 one-step mistakes. Combining the motion prior with the archived learned two-view verifier made six. On the post-observation trajectories the correct/routed counts were 640/3,258, 3,389/3,680 and 3,605/3,686 respectively, on 3,696 eligible cells. This test adapts the old verifier's continuous bin to the fitted motion prototypes and omits its old map-repair machinery. It uses the current frame to correct its motion after observing it.

An always-on version checking unflagged discrepancies corrected 1,811 hidden moves and spoiled 23 other steps. Applied to perfect odometry, the same rule introduced 24 errors across 49,338 transitions. Those 24 errors sufficed to reduce the physically correct return fraction on the causal read path to 3,431/3,676. Trusting the perfect sensor is the appropriate operating point for today's awake Classic setup. [Flagged outages](run/observed_correction.json) · [Unflagged and clean controls](run/silent_check.json).

### Causal recovery on the frozen AP1 worlds

On the original 16 high-load games we hid the same 10% of readings as in the adverse test and disclosed which readings were missing. The older motion head and verifier used their own P1.5 encoder on actual RGB frames. At prediction time the address used corrections only through the previous frame, plus the current sensed or predicted move. The current image can correct the following prediction. The memory kept the address under which it actually wrote each occurrence. No past entry was retrospectively relocated.

| Current AP1 pixel test | Silent zero | Missing flag and motion prior | Missing flag, prior and visual correction | Exact sensor |
| --- | ---: | ---: | ---: | ---: |
| Physically correct / routed | 32/317 | 278/341 | 331/341 | 341/341 |
| Ridge, seed 73034 | 0.02499 | 0.01844 | 0.01231 | 0.01215 |
| Ridge, seed 94673 | 0.02342 | 0.01866 | 0.01136 | 0.01124 |
| Compact, seed 73034 | 0.02948 | 0.02142 | 0.00897 | 0.00877 |
| Compact, seed 94673 | 0.02931 | 0.02309 | 0.00955 | 0.00934 |

Relative to the native silent-drop stress the visual recovery reduced pixel MSE by approximately 51% for ridge and 67–70% for the compact writer. Relative to clean motion it was within 1.1–1.3% for ridge and 2.2–2.3% for compact (one compact interval excluded exact equality). With 2,568 masked steps across 26,112 frames, nine prior-mode step errors dropped to four post-observation errors. Those four still had persistent effects. This is a bounded Classic recovery experiment with a known missing flag and real images. [Paired intervals](BENCHMARKS.md) · [Repaired routes](run/repair_routes.json) · [Causal pose traces](run/repair_poses.npz).

## Continuous deployment

The canonical feature map accepts a continuous displacement, while the current router combines pose coordinates, integer times and episode IDs in one sightings tensor. A floating-point trajectory, even integer-valued floats, raised a scatter dtype error in the tested canonical entry point. The compact experimental directory also matches stable learned tags by exact identity. In the older prototype sampler, the numerical spread floor adds tiny noise to Classic's otherwise discrete moves. On one draw per game there were 49,457 distinct sampled floating-point poses across 49,458 frames when counted within episodes. Across eligible writes the actual learned tagger produced 48,857 distinct tags within episodes from the sampled floats, versus 13,381 on the recorded trajectories. On 19/120 games the number of eligible sampled tags exceeded the 702-entry research directory. This is a prospective interface test. That sampler is outside canonical AP1's recorded-position path. [Interface test](run/precision.json) · [Raw sampled trajectories](run/motion.json).

For physical sensors the important distinction is between a smooth local odometry frame and a globally consistent map that may change after recognizing a previously visited place. Independently verified observation constraints can support both current localization and historical realignment. The tested canonical camera models planar translation with fixed screen-cell offsets. Rotating cameras, depth and continuous-motion uncertainty require explicit validation. No robotics field data were used. [ROS REP 105](https://github.com/ros-infrastructure/rep/blob/master/rep-0105.rst) · [Campos et al., ORB-SLAM3](https://arxiv.org/abs/2007.11898).

## Controls and decision

The first diagnostic mistook the query index for the selected donor's first timestamp. The clean identity check caught it, and those outputs were discarded. All 24 reported crossed arms were rerun with the historical timestamp. The eight clean/fully corrupted aggregate pixel endpoints reproduced the previous study to within 0.42% relative. Two fresh native, uninstrumented dropout repeats differed from the corresponding crossed endpoint by 0.002% (ridge) and 0.041% (compact) on archived pixel error. Individual outputs can differ across GPU processes. [Per-episode sufficient statistics](run/episode_costs.npz) · [Paired numerical receipts](run/paired.json) · [Reproduction](REPRODUCE.md).

For the current Craftax sensor contract there is no evidence for modifying awake localization. For free-running dreams, use a common sampled motion for addressing and visual dynamics, then verify that the scene depicts that motion with the real-frame-calibrated camera test. The results show that conditioning through the memory address alone does not enforce that behavior. For robots, require observation-checked relative poses and a way to reconcile older addresses after corrections, or a trusted external localization system providing those services. The experiments measure a fault response in Classic and do not determine the physical error rate or the architecture to deploy on a robot.
