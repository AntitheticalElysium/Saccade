# One movement decision for a dreamed scene and its spatial memory

**Decision. Keep ridge as the AP1 writer and take the shared visual prediction-error correction forward for dream evaluation.** The correction makes the generated scene follow the chosen displacement much more often. Its effect on the trained compact-minus-ridge terrain gap was −0.14 percentage points [−0.78, +0.41]. When just the bank was swapped, all four point estimates favored ridge, with a pooled compact-minus-ridge difference of −2.59 points [−8.98, +3.26]. This leaves the bank-only winner uncertain. The compact-trained worlds still deserve attention for high-load terrain retention.

![Matched path consistency and paired writer gaps](matched_dreams.png)

The left panel integrates each visual reader’s estimated movements from the same branch point. At each horizon both readers must end at the position the memory used. The right panel shows the compact-minus-ridge difference in the fraction of previously seen terrain drawn correctly. Bars give paired 95% episode-bootstrap intervals. The final row holds all slow parameters fixed within each bank swap.

[Paired decision tables](DECISION.md) · [Full per-seed results](BENCHMARKS.md) · [Source rationale](SOURCES.md) · [Reproduction](REPRODUCE.md)

## The design that worked

The learned motor model samples one displacement from the preceding dream percept and the intended command. That displacement advances the memory address. To make the picture follow it, the learned camera predicts how the last frame’s visual features would look under each possible displacement. The native denoiser also produces a provisional clean image at each step of its existing diffusion sampler. A small learned visual likelihood and the movement prior estimate which shift that image already represents.

On cells supported by the learned camera, the physical head adds the feature expected under the committed shift and subtracts the feature expected under the inferred shift. When those shifts agree, there is little to change. The other changes the denoiser predicted are still present. Newly exposed cells retain the native prediction. The correction is inside the diffusion loop and acts before the gaze and new frame are committed. It requires no additional denoiser pass. The movement direction is sampled once and is never inferred again to update the memory address.

The 17 fitted visual coefficients and the validation temperature use adjacent real TRAIN observations and the sensed step. Each cell’s correspondence comes from AP1’s existing calibration. The experiment uses the five observed discrete Classic outcomes. Continuous motion, uncertain odometry and joint training from scratch remain open. The analogy to predictive sensory processing motivates this design. Its particular feature subtraction is an engineered hypothesis.

## Does the camera stay with the memory over 32 steps?

The six primary evaluations used 64 distinct episodes at two training seeds. Each writer generated two motion sequences per episode and seed. Replaying those same 512 sequences into all four primary arms yielded 16,384 matched time points and 21,468 previously observed terrain-cell occurrences. The confidence intervals resample whole episodes with all draws and seeds together. Both seed families descend from one pretrained world.

| Metric with a common movement sequence | Native ridge | Corrected ridge | Native compact | Corrected compact |
| --- | ---: | ---: | ---: | ---: |
| Apparent camera shift equals the committed step | 92.9% | 96.5% | 93.9% | 97.8% |
| Both visual readers end at the integrated address | 51.8% | 72.7% | 54.9% | 79.7% |
| Every inferred camera shift matches across the 32 steps | 49.4% | 72.7% | 51.8% | 79.9% |
| Camera agrees on steps where the sampled move differs from the recording | 74.7% | 97.9% | 77.1% | 99.4% |
| Correct previously observed terrain | 84.7% | 85.8% | 88.1% | 89.1% |

The increase in endpoint agreement was 20.9 points [16.0, 26.0] for ridge and 24.8 [19.3, 30.5] for compact. Including only steps through the first sampled terminal gave camera gains of 3.43 and 3.72 points. Both writers also improved with paths supplied by the original worlds. This matters because a writer can otherwise supply movements that favor its own predictions. [Matched trajectories](run/trajectory.json)

## Did actual dynamics improve?

With motion supplied by the real game on 31 independently verified alternative starts, the correction reduced full-map pixel error by 18.0% [3.9%, 33.3%] for ridge and 21.1% [2.9%, 37.7%] for compact. Fine-glimpse pixel errors fell by 16.4% and 15.2%. The effect on creature-occupied pixels was much smaller and unresolved, +0.5% [−2.4%, +3.6%] for ridge and −2.4% [−7.8%, +2.5%] for compact. The recovered camera motion explains a visual advantage even when rollouts move away from the original recorded path. This control supplies the engine’s actual displacement. It tests execution of a given movement.

For a separate control, we let each native and corrected world generate its own sequence from the same initial state, commands and random schedule, using the first paired draw. In 256 paired paths, agreement between both visual readers and their own memory endpoint rose from 59.4% to 73.0% (+13.7 points [8.6, 19.5]). Agreement of the *sampled position* with the recorded endpoint was 40.2% versus 41.8% (+1.6 points [0.0, 3.5]). Matching the recorded displacement step by step was 91.6% versus 91.5%. Full-video replay error including diverged paths rose 3.7% [−0.4%, +7.9%]. These checks support internal coherence. They leave future-path selection and policy value open. [Independent feedback loops](run/own_path.json)

Across all 512 sampled paths, 317 first departed from the recording before the end. The first discrepancy followed an actual successful move on 220 paths. It followed a game-blocked step on 97, including 41 with a creature in the way, 40 with terrain and 16 during sleep. Up to the first discrepancy, 41/51 creature-blocked opportunities were missed versus 40/407 terrain-blocked and 16/707 sleep-blocked. These are repeated observations in the same episode set. A creature can take a different plausible action in a sampled future. These rates localize disagreement with the recording, without establishing that every divergent trajectory is physically invalid.

## What the trained writer comparisons show

| Original trained worlds, sampled motion | Ridge | Compact | Compact minus ridge |
| --- | ---: | ---: | ---: |
| Ordinary DEV, 6–56 prior poses | 95.44% | 95.61% | +0.17 pp [−0.22, +0.57] |
| Higher-load DEV, 190–284 | 77.07% | 83.32% | +6.25 pp [+2.53, +10.57] |
| Highest-load monitor, 284–508 | 75.32% | 81.74% | +6.42 pp [+2.53, +10.87] |

The high-load advantages stay above five points when any one contributing episode is removed. Adjusting descriptively for the readers’ difference on the corresponding real observations changes each gap by less than 0.22 points. Clearing the inherited store on the sampled high-load monitor controls reduced recall by 27.0 points for ridge and 29.1 for compact, confirming that both use their inherited memories.

Pooling the three deliberately selected cohorts by scored cell, the trained compact world led by 3.40 points without the scene correction and by 3.26 with it. The change was −0.14 points [−0.78, +0.41]. This comparison uses the same shared paths for all four conditions. The trained compact world's higher-load recall already appeared in the native comparison.

On the alternative game futures, compact recovered 5.0 points more archived terrain [2.1, 8.9] than ridge. Its error on creature-occupied cells was 20.1% higher [3.7%, 46.9%] and its overall pixel difference of +9.6% was unresolved [−18.9%, +51.5%]. Under the unaltered recorded motion its creature-cell penalty was 15.3% [7.5%, 26.2%]. These are differences between trained worlds with different encoders, decoders and priors. They do not prove that storage by itself caused the dynamic-object error. [Aggregate outcomes](run/overall.json) · [Sensitivity to episode selection](run/robustness.json)

## Which part of the high-load advantage belongs to the writer?

In the original continuations the two training streams had learned their own backbone, bank weights and eye. To isolate storage we froze each backbone and its motion model, eye and readouts. We then re-ran both writers within that backbone on the same movement, gaze, noise and outcome sequence. Each fixed world supplied one draw per source at 16 high-load starts. The first tests used the ridge-trained world from one seed and compact-trained world from the other. The reciprocal pair completed the grid as a follow-up. We checked both drivers separately and kept each episode’s draws together.

| Frozen backbone | Seed | Ridge bank | Compact bank | Compact minus ridge, pp |
| --- | --- | ---: | ---: | ---: |
| Ridge-trained | 73034 | 77.2% | 76.1% | −1.11 [−6.65, +3.12] |
| Ridge-trained | 94673 | 74.9% | 73.1% | −1.81 [−6.97, +5.31] |
| Compact-trained | 73034 | 85.2% | 83.4% | −1.81 [−8.64, +4.37] |
| Compact-trained | 94673 | 84.7% | 79.1% | −5.63 [−14.06, +1.76] |

In the pooled comparison ridge recalled 80.48% versus 77.89% for compact over 4,514 eligible occurrences. The gap changed by −0.51 points [−1.85, +1.24] when the scene correction was introduced. On the fixed recorded route the compact-minus-ridge gap was −1.51 points [−9.09, +6.38]. The larger positive results in the jointly adapted worlds cannot be assigned to the compact fast writer alone. A comparison of the values across rows additionally changes the slow model and can change the sampled paths. The slow-model effect may reflect training, representation or their interaction. These data do not identify its sole cause. [Writer swaps](run/slow_control.json)

## Cost and verification

The complete learned-eye sampler, including the movement model, memory, image generation, context commit, record and belief update, took the following time per step on the RTX 3060 Laptop GPU. The benchmark alternated two 32-step passes per condition, used a 128-frame real warm-up and excluded the judging heads. The two measurements give a short-run estimate. The compact implementation used the reference streaming code. These are dream timings, separate from the earlier training-cost measurements.

| Writer | Lanes | Native ms per batch | Corrected ms per batch | Change |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 1 | 137.47 | 142.87 | +3.9% |
| Compact | 1 | 142.16 | 146.54 | +3.1% |
| Ridge | 4 | 148.04 | 154.49 | +4.4% |
| Compact | 4 | 153.50 | 159.07 | +3.6% |

We checked every one of the 1,536 saved 32-step sequences across ten result files, including controls. Reconstructed poses, exposure masks, episode exclusions, paired terrain sums, changes in the writer gap and pixel ratios passed. The primary matched set is 512 sequences. The remaining sequences are comparisons and reuse roots. Substituting unrelated future pixels, positions and outcomes in a short replay at the same sampled controls left generated features and recurrent beliefs bit-identical. Follower batching failed a numerical parity test, so the scored paths used separate forwards. The complete timing benchmark ran on its own after quality evaluation.

[Timing receipt](run/clock_dream.json) · [Control checks](run/matched_extension.json) · [Verified tapes](run/verified_tapes.json) · [Recalculated sums](run/direct_sums.json)

## What had already been tested

The repaired November 25 world already drew a displacement from the motion predictor on its own previous generated view, updated its location, and passed that same displacement into the denoiser. A small MLP added the displacement to global conditioning alongside the requested action. This was the earlier frame-candidate memory. AP1's four-store ridge and compact writers inherited command conditioning and learned place correspondence, while the direct displacement network remained in the historical experiment.

On 16-step dreams with the earlier reader, short-gap terrain agreement was 88.8% with real memory, 63.4% with empty memory and 94.1% with recorded motion. Those numbers supported memory use. They did not compare the present writers or isolate the global input. When the experiment gave the world the opposite movement outcome to the recording, it followed “stay” on 62.4% of 5,692 steps and “move” on 39.2% of 1,532 steps. The 57.5% pooled headline concealed a 50.8% direction-balanced result. The incorrect mid-episode reset was fixed before this comparison. [Historical results](../20261125_place_memory/RESULTS.md) · [Source code](../20261125_place_memory/world.py).

## The common signal

At the beginning of each dream step, an action and the preceding dream percept give a distribution over bodily displacements. One outcome is sampled. Its integral supplies the current memory address. That same displacement supplies the scene model during physical denoising, gaze and the context pass. The finished frame enters the branch's recent history and its delayed place write carries the same address. The motor command remains available to generate action effects that can happen while stationary. Real sensory corrections end at the branch point.

The motion priors use the existing prototype model calibrated on each frozen current encoder. Fits used 60,061 real TRAIN transitions, model selection used 7,210 separate TRAIN transitions, and a DEV check used 13,666 real transitions. Each of the five learned Classic prototypes had zero observed within-mode variation. Dreams sample its category and take its learned displacement directly. Across four checkpoints the mean probability of the true outcome was 98.4–98.7% on movement commands and 96.0–97.5% on blocked commands. After 16 sampled moves using *real* intervening views, the pose matched the recorded trajectory on 90.4–92.6% of windows. Open-loop imagined views have a different error distribution.

## What the scene receives

The historical global-input arm and a spatial input arm were trained through the existing AP1 shortcut loss on the same 384 updates of four 32-step TRAIN streams (49,152 observations per fit). Only the new synapses learned. The previously trained backbones, perception, outcome heads, Mamba, eyes and slow bank weights stayed frozen during these fits. Spatial transport uses the learned pose frequencies, per-cell phases, calibrated world-cell set and existing null threshold. At zero displacement it supplied 62/63 physical map cells. For each nonzero observed movement it supplied 52 or 54 cells. Every selected correspondence agreed with the true overlap. The stationary-input control has the same new weights and access to the same past observation as the remapping arm.

A follow-up specified after the input screen asks whether changing the reference used by the prediction itself makes the signal effective. On a supported cell, the physical prediction is the aligned previous peripheral feature plus a learned correction. The correction reads the native denoiser's hidden state, its original estimate and that reference. It can alter every value channel. Exposed cells, HUD, avatar and lighting retain their native heads. The fine glimpse is sampled in the ordinary second stage. The zero-correction ablation is exact transport, and the stationary-reference model learns the same size correction without moving the reference. All of these connections are in the experimental package. [Biological and engineering rationale](SOURCES.md) · [Fixed inputs and earlier calibration checks](run/preflight.json) · [Residual readout checks](run/innovation_checks.json).

## The balanced intervention

| Current scene route | Forced move followed | Forced stay followed | Factual pixel MSE |
| --- | ---: | ---: | ---: |
| Native, memory address only | 0.0% | 3.9% | 0.006890 |
| Historical global conditioning design, refit on AP1 | 0.0% | 3.4% | 0.006917 |
| Previous view remapped at the visual input | 1.3% | 4.2% | 0.007078 |
| Rigid transport on supported cells | 100.0% | 97.9% | 0.010864 |
| Transport plus newly learned visual innovation | 94.8% | 95.8% | 0.009021 |
| Replace the expected component from the motor prior | 95.6% | 96.1% | 0.008142 |
| Replace the component supported by the provisional visual prediction | **96.4%** | **95.6%** | **0.006890** |

Values pool the four checkpoints on the same 48 episodes with two factual and two contrary cases per episode across directions. The last route was selected before the separate dream evaluation. Relative factual RGB MSE against native was −0.003% [−0.013%, +0.006%]. When only the scene received the contrary displacement at the original memory address, it followed 93.2% of forced moves and 94.3% of forced stays. Changing just the address yielded 0.0% and 3.9%. The effects can therefore be assigned to the sensory route. Rigid transport's strong camera score and 57.7% higher factual pixel error illustrate why camera obedience alone is insufficient. This intervention compares a direct conditional readout and frozen-backbone learning. The November joint fine-tune and its multi-step opposite-motion branch were different tests.

![The forced camera test and its factual pixel guard](motion_control.png)

## Judging imagined futures

The 192 held-out one-step tests balance move and stay within 48 episodes, with the action, observed history, noise and bank history matched. We independently change the displacement used by the scene, the displacement used for addressing, or both. Periphery and terrain registration must agree confidently. An abstention stays in the denominator. Opposing the observed outcome, including moving at an apparent obstacle, is a deliberate intervention. Control over those requests by itself does not establish that a branch is plausible.

At 32 steps each source writer samples repeatedly from its own preceding generated frames and its learned eye and outcome heads. The other arms receive identical displacements, action commands, fixation, sampled outcomes and diffusion noise on that tape. Both writers serve as source. Extra tapes begin from the native no-direct-input worlds. The ordinary panel has 32 DEV episodes. Independent high-load DEV has 16 episodes, with 190–284 distinct eligible poses at the branch. The higher-load monitor has 16 episodes with 284–508. These cohorts exclude the intervention screen. The four worlds used 100% learned gaze from their latest candidate heads (version 65). Their earlier served heads were version 49. This was a frozen diagnostic of the candidates, outside the AP1 publication gate. [Input identities](run/provenance.json). Frozen checkpoints share earlier pretraining. The two previous fine-tuning seeds and the two sources of each tape are shown separately.

The archived-terrain judge looks up the last real terrain observed before the branch, at the cell's place on the *sampled* route, after it has been out of view for over eight steps. The judge remembers where the branch looked but never uses a generated class as a target. Such a last-seen target is a retention test. Terrain can actually change. On the original recorded 32-step paths the reference matched the factual terrain on 99.8%, 99.8% and 100% of archived targets on the three panels. Fixed-slow-weight swaps and real-donor readout ceilings address calibration differences across checkpoint-specific probes.

The controlled game forks provide true alternative targets. Each begins in the exact game state, retains the first command already consumed at the shared warm-up, and borrows another episode's subsequent natural commands. Both worlds are given the resulting executed displacements. The engine reproduced all original positions/rewards/terminals. Of 1,024 original-action images, 1,023 matched the stored rendering byte for byte. A single color channel at one pixel differed by one intensity unit in one image. The whole start was excluded from engine scoring. Natural sampled dreams use no engine outputs after warm-up. We score the first actual terminal of an engine fork and exclude later steps. Natural diagnostic dreams feed back their sampled terminal and continue to the shared horizon. No autonomous action policy was tested. [Engine replay receipts](run/engine_forks.json).

The action command sequence comes from recorded play, with deliberate command substitutions restricted to the independent engine test. The word “driver” identifies which world generates each movement sequence. The motion sampled on that sequence is supplied to every follower before visual generation. The image quality of the followers measures control under matched evidence. To compare their own feedback loops separately, the source-only comparison pairs the first draw led by each corrected world with the corresponding draw led by its native counterpart. Those pairs can diverge in movement, gaze, reward and continuation. The independent pixel targets and the rigid-copy control guard against rewarding a moving background alone.

The two motion readouts share visual features. Their agreement is a confidence filter. In the main dream table, “camera” uses the best periphery registration on every scored step, and “confident success” requires the two readouts to agree confidently while retaining every scored step in the denominator. The one-step screen uses confident success throughout. The real camera controls themselves abstain on some cases. A high score on the deliberately contrary branches means the generator can honor an instruction even if that particular movement would be physically implausible.

![Original and alternative commands at a prespecified root](engine_comparison.png)

This example is the first eligible verified fork in manifest order with at least 16 valid steps and at least 12 positions different from the original recording. It shows map crops decoded from the actual peripheral latent, lighting and prior belief. The three dreams receive the second column’s commands and displacements. Individual creatures can differ even where terrain agrees.

[Detailed measurements](BENCHMARKS.md) · [Full experimental protocol](PLAN.md) · [Reproducing the tests](REPRODUCE.md).

## Why the extra output controls were necessary

Adding a global motion embedding or giving an aligned input to an otherwise frozen native denoiser had very little causal effect in the first interventions. We therefore tested two ways to retain the pretrained world's independent changes when predicting relative to the transported previous observation. One replaces the transported visual component expected under the motor prior with the committed one. It adds no parameters and conserves the mean of the correction under that prior. A targeted check on the first compact factual screen showed why the motor prior alone can be a poor reference: four cases with less than 0.5 prior probability for the observed step contributed 91% of its excess factual squared error. The native scene may have already drawn the correct rare outcome despite the motor prior.

The last version estimates the visual component already present in the denoiser's provisional clean prediction. A visual correspondence likelihood over the existing learned camera transforms updates the motion prior, and the committed reference replaces this estimated component inside the diffusion pass. It uses 16 nonnegative channel precisions and one nonnegative weight on the motor log prior, trained from adjacent real views and sensed displacements. A single validation temperature is absorbed into those coefficients. There is still only one sampled displacement and one integrated trajectory. The comparison never changes the branch position after seeing an image. This controlled extension was motivated by a measured failure of a different arm on the development screen. The separate dream panels and off-record engine futures judge its consequences.
