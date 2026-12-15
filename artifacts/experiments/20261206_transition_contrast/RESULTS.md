# Conditional changes across Craftax and Pac-Man

The new tests ran on CPU against saved checkpoints. AP1-P4 continued on the GPU. The probes and their outputs are separate from its experiment folder and the canonical package.

## Where the two domains agree

Both worlds can reconstruct the persistent scene yet miss a small change that follows from the condition. Craftax provides the cleaner control. On an exact mining branch the older HUD-Change world removed the faced coal tile almost as strongly as F4, while the digit's first DO-minus-NOOP response fell from 0.985 to 0.237 of the true step. That gap appeared before adding the spatial record. The small visible successor can therefore fail when the action is already being decoded and the map edit succeeds. Pac-Man has the corresponding problem with a heading change or a discrete scene transition.

This is a common failure class with several mechanisms. On Craftax, changing the record read can release a copy tendency for coal, and releasing it completely produces many false NOOP changes. P1.5 also times some non-action clocks well. Its on-schedule energy change is 0.995 on due histories and 0.000 on delayed ones, and the direct record path carries that distinction. In Pac-Man the READY distinction comes mainly through Mamba, and game-over disappears primarily from the generated percept even though the outcome head is accurate on real input. A common testing and training principle fits these results; a universal record gate or action-gain multiplier has direct counterexamples.

[Craftax exact interventions](../20261119_increment_localization/RESULTS.md) · [P1.5 clocks and wake-ups](../20261116_p15/RESULTS.md) · [Pac-Man transitions](../20261206_pacman_failure_localization/RESULTS.md).

## What paper-form CAER changes in Craftax

The existing native continuation judge reports coal 1→2 from 9.1% to 22.1%, first iron from 36.5% to 56.3%, stone 2→3 from 54.4% to 37.0%, and false stone changes from 5.2% to 13.3%. Its stone 2→3 first estimate nevertheless moves 0.333→0.525 of the true digit step. A stronger first response and a faithful final state are different measurements.

The new exact CPU bank uses 16 verified DO/NOOP branches per cohort and four common-noise draws, with truth in each model's own latent space. It is separate from the above native digit-reader bank. For coal 1→2, the final action contrast goes from 0.086 to 0.223 of the true digit step, while the NOOP branch remains close to its real endpoint. For stone 2→3, the CAER first contrast rises from 0.275 to 0.402, yet the last contrast falls from 0.371 to 0.317. The generated DO branch itself falls from 0.409 to 0.350 at the last call. The earlier geometric gain therefore does not survive the sampler on this paired bank. The raised false change rate on broader stone holds also matters, although the small same-history bank does not reproduce worse NOOP errors in every cohort.

[Completed native controls](../20261206_steering_culprit/run/craftax_compare_p15_control_vs_p15_caer_paper.json) · [New exact-pair measurements](run/craftax_pairs_summary.json).

On 12 stone 2→3 histories from that bank, the CAER-minus-control action-gap gain is +0.166 [+0.107,+0.228] at the first call and −0.094 [−0.142,−0.050] at the final call. The paper CAER world goes from a gap of 0.420 to 0.322 during its native sample. When its later calls are given the corresponding true future mixed with the same original noise, its final gap reaches 0.925. The oracle contains the answer and so is a diagnostic ceiling. At half signal on these oracle paths, the CAER gap is still lower than the control's by 0.267 [0.220,0.310]. The reversal has two separate observations behind it. The late conditional predictor is already weaker on matched teacher-noised states, and its trajectory from pure noise loses still more of the early gain. Coal retains its initial improvement. There is no blanket conclusion that later calls erase CAER's gains.

On 16 held due/delayed pairs per Craftax clock, both branches use the same NOOP. The CAER continuation's energy contrast is 0.975 at the first call and 1.006 at the last. The control gives 0.392 and 0.809. The final difference is +0.197 [+0.015,+0.392] in units of a true digit step. Hunger is already strong at 0.927, moving to 0.942. No delayed branch crosses the midpoint on these draws. These are latents projected on the true future step, with one common-noise draw per pair. The energy result shows that an action-reweighted objective can indirectly improve a timed, same-action forecast. It does not identify which updated parameter route produced the gain.

[Native and teacher-noised calls](run/sampler_trace_summary.json) · [Paired stage intervals](run/sampler_interactions.json) · [Due/delayed control](run/craftax_clocks_summary.json).

## Action sensitivity and timing sensitivity

With a given half-noised Pac-Man target, the action-null CAER-style effect puts 6.8% of its mass on the true turn/straight affected tokens, compared with 45.0% when the actual alternate command is used. Those tokens occupy about 2.6% of the frame. This corroborates the wider earlier turn test. Removing a key is a different perturbation from the actual alternative command. A high-magnitude response is evidence of sensitivity, so it can spread weight outside the true causal footprint.

The timing pairs use two factual contexts with the same directly applied action. On the 13 READY pairs, the first denoising estimate moves 0.182 of the true change under the later history. On 16 terminal pairs it moves only 0.035. When the same half-noised later observation is visible to both branches, the paired-history contrast projects almost zero along the actual READY change. This probe shows how a teacher that only looks at intermediate noise and action ablation can emphasize a different signal than the model needs at the uncommitted first forecast. It is not a simulation of CAER fine-tuning on these pairs.

[Pac-Man action and history maps](run/pacman_effects.json) · [CAER method](https://arxiv.org/html/2608.30897v1#S2.SS2).

## Bounded objective check

Cross-fit only the existing output matrix on frozen first-call features, holding out whole episodes. Pair-difference supervision is added to the ordinary per-branch squared error. The unweighted paired refit reduces effect error compared with the uniform refit for Craftax coal 1→2 (0.589 to 0.534), stone 2→3 (0.425 to 0.351), and Pac-Man READY (0.794 to 0.742). Quiet-region error stays about the same in those two Craftax cohorts and rises from 0.028 to 0.031 for READY. On the Pac-Man turn cohort the paired refit does not recover the original pair-assignment score. Weighting by the true changed latent yields larger gains in the mining cohorts but also raises quiet-region error, and is worse on the turn cohort. These are small, frozen-head readouts, with no learned intermediate-state or native rollout result from the refit. A simple weighting recipe is not ready to promote.

[First-call output-matrix screen](run/head_screen.json).

The last-call screen evaluates all heads on the original native solver features. On stone 2→3, training the paired refit on native features raises held-out pair assignment from 0.604 to 0.667; fitting on teacher-noised features leaves it at 0.604. Quiet error is 0.123 natively, 0.119 after the teacher-noised paired refit, and 0.101 after the native paired refit. The native paired refit also increases stone 1→2 effect error from 0.165 to 0.246 despite the same endpoint assignment rate in that cohort. Coal assignment stays unchanged. This makes the sampling distribution an actionable condition for a pilot, with real trade-offs still present. The test uses a fixed trajectory and never feeds refitted output back into the sampler.

[Native versus teacher-noised final-call screen](run/late_head_screen.json).

The final-call screen tests the paper-CAER Craftax checkpoint on native final-call features, with the refit trained on either native or teacher-noised features from other episodes. On stone 2→3, native pair assignment is 0.604. Teacher-noised refits remain at 0.604; native uniform and native paired refits reach 0.646 and 0.667. Quiet-region error falls from 0.123 to 0.101 with the native paired refit. This is a small indication that training inputs matter. The same refit leaves coal pair assignment unchanged and increases the already-good stone 1→2 effect error from 0.165 to 0.246. The frozen feature tests do not justify promoting the refit or the objective on their own.

[Final-call output-matrix screen](run/late_head_screen.json).

## A separate shared cause for late entity loss

Craftax's S2 route experiment attributed +0.433 of the +0.46 step-16 teacher improvement in mobs per frame to the direct denoiser record read. We repeated the route isolation on Pac-Man v2, with 12 held play starts, 16 generated frames, and the same commands and noise. Every tested branch generates a bit-identical first frame. Give a real-frame record only to the denoiser while the temporal cache, belief inputs, rewards and prior generated percepts stay on the ordinary sampled path. The last eight frames' named-ghost miss rate goes from 21.5% to 5.6%, compared with 5.3% with full factual feedback. The episode-paired reduction is −15.7 percentage points [−24.9,−7.0]. Giving the real record only to the belief remains at 21.2%. Giving real observations only to the attention cache gives 23.3%.

This is causal evidence for a shared *feedback* failure through the denoiser's record. It says why correcting the history path can help after the first generated frame. The first-frame ghost misses still occur with a factual record. A real-record oracle is stronger than the current AP1-P4 corruption treatment; the latter should be judged on its own rollout results.

[Craftax S2 route diagnosis](../20261119_s2/RESULTS.md) · [Pac-Man route intervention](run/ghost_routes.json).

## What would establish a canonical fix

Keep the ordinary per-branch prediction loss, and test an auxiliary loss that matches the signed difference of two predicted successors to the signed difference of the two observed successors. Use the verified action forks and matched due/delayed histories, with real quiet controls. The ordinary per-branch predictions anchor the absolute state. The paired term measures the effect of changing a condition. This is a training-only objective using the existing model outputs and the training data. No direction or actor-specific loss mask is necessary to define it.

Test it on shared-noise first calls and on the model's own partially denoised states. A true future with fresh noise exposes some of the answer at later calls. The stone reversal shows why a first-call improvement is an insufficient acceptance gate. Hold the record contract fixed during this comparison, and compare with the plain continuation and CAER at matched compute. Count correct DO and true hold, on-time transitions and nearby quiet frames, and late entity persistence as separate decision guards. Require the gain to survive the native sampler. This is the next qualified hypothesis, not a demonstrated full-model repair.

Use state-write corruption as its own experiment for rollout feedback. The cross-domain record interventions support that target. They do not select 1/16 as the right dose and cannot fix a transition that already fails with fully factual history. AP1-P4's corpus and record changes travel together, so its measured one-step and self-fed deltas will guide which intervention is worth separating afterward.

WorldSync supplies a precedent for exact pair effect supervision, with additional grounding and coverage changes. OPIE shows why training only on teacher-noised states or increasing action gain is insufficient in its models, and motivates the native solver-state arm here. Neither paper establishes the adaptation for Saccade. The early and late local head screens give concrete positive and negative controls for the proposed test.

[WorldSync intervention-effect supervision](https://arxiv.org/html/2608.24885v2#S3.SS4.SSS3) · [OPIE and consequence identity](https://arxiv.org/html/2611.39268v1).
