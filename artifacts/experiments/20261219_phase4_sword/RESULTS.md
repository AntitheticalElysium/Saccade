# What to keep for AP1

[Predeclared questions](PLAN.md) · [Locked settings](LOCK.md) · [Review of Claude's proposed run](REVIEW.md) · [Methods, code and reproduction](METHODS.md)

**Recommendation.** Decline the seven-hour pair as proposed. Keep AP1 intact. With the replacement memory, test coarse-only delivery first. The direct query remains unresolved, and the delayed credit rule and Sword pilot both failed their primary criteria. [Routing](#which-system-needs-the-routing-change) · [Rollouts](#sword)

## Can we trust the conclusion about the eye?

**Keep the eye's existing use of shared state. Leave a direct encounter query open as an architectural possibility.** AP1 has a [learned scene query](../../../saccade/gaze_rollout.py#L12) that pools 49 current candidate representations. Its prior includes Mamba and its visual pass has access to the spatial record. The additional query in the [previous trial](../20261219_phase4/query.py) addresses an archive of completed earlier experiences. It was an experimental extension. No direct archive query was removed from canonical AP1.

[Kragel et al.](https://pubmed.ncbi.nlm.nih.gov/32167468/) observed memory-guided exploration before fixation and signals associated with encoding afterwards. This motivates influence in both directions. It does not tell us whether gaze requires an independent key into a particular artificial memory. Keeping the extra read out of the current recipe is an empirical choice. In the [previous 49-choice study](../20261219_phase4/RESULTS.md), the added reader failed to beat a separately trained integrated head. A denial effect by itself was misleading. Replacing the read with a constant validation response often worked as well. That study was limited to the first 256 steps, frozen features and immediate predictive credit.

### Positive control for access

Here I used the identical extra query and actual earlier tapes, but deliberately made a new diagnostic target where the location being asked about is **in the stored payload**. Train the existing window scores to indicate which side was inspected either 6 or 37 steps earlier. Omit center-column answers. In a second fit supply just the relevant entry, holding the training problem, optimizer and split constant. This tests recall capacity. It is not a proposed objective.

| Required look | Access | Seed 9123 | Seed 9124 | Seed 9125 |
|---|---|---:|---:|---:|
| 6 steps back | Search 32 | 67.0% | 99.8% | 66.6% |
| 6 steps back | Supplied | 99.7% | 99.9% | 67.1% |
| 37 steps back | Search 32 | 56.7% | 57.8% | 56.0% |
| 37 steps back | Supplied | 99.9% | 99.9% | 99.9% |

Balanced accuracy on 3,137 and 3,308 eligible DEV decisions. For the 37-step task, disabling the learned query gave 56.7%, 57.5%, 56.3%. Sending a different earlier encounter to the supplied-entry fits reduced them to 56.2%, 56.7% and 56.3%. Current observations and habits already predict part of the answer. Only one free-search fit clearly used the archive, at age six. The older event is decodable under supervision, but the current way of learning access is unreliable. This does not isolate the cause between optimization, prior over age, projection and query design. It **weakens** an argument that the agent has no need for direct access. [Search](capacity.json) · [Supplied](supplied.json) · [Task](capability.py)

### Does delayed benefit transfer?

Train a pre-look preference on the earlier 183 return pairs only. Freeze it before scoring any new-world choices. Collect 115,200 actions in 96 more persistent worlds and test 845 source/target pairs, with twelve interventions and two coupled draws at each. All 504 map digests, including prior studies, were distinct.

| New evaluation | Mean reduction in error | Paired interval |
|---|---:|---:|
| Published versus disjoint sharp, whole frame 9–128 steps later | +.0000104 | [−.0000501, +.0001088] |
| Published versus disjoint sharp, 183 returning cells | +.0005071 | [−.0000545, +.0020408] |
| Ranker versus published, same 183 cells | +.0000084 | [−.0000050, +.0000242] |
| Ranker versus coin, same 183 cells | +.0002620 | [−.0000146, +.0008014] |
| Forced prior hit versus miss, same 183 cells | +.0011073 | [+.0000682, +.0031082] |
| Forced prior hit versus miss, 95 previously changed cells | +.0059391 | [+.0013977, +.0119713] |

Intervals resample whole worlds. The new ranker comparison uses 95%, the previous paired tests retain 97.5%. The ranker switched the choice on 39.3% of returns. Its earlier advantage over a coin did not resolve on the new sample. It saw just two alternatives. This is a benefit-prediction diagnostic, not an all-window eye or a new world fine-tune. [Ranker](ranker.npz) · [Independent scores](ranking.json) · [All intervention estimates](delayed.json) · [Paired rows](paired.npz)

**Where the opportunity lies.** Targeting the correct location cut ordinary return error by 6.81% on average, driven by a minority. With both earlier crops blurred the absolute gain was still .001106. Sharp over blurred at the exact same target location gave .000011 [−.000028, +.000050]. On the changed subset the sharp detail itself contributed .002916 [+.000132, +.006767]. These subsets overlap and require hindsight. The forced look also harmed conditional fine prediction on ordinary returns by .02093 nats per channel [−.03042, −.01304]. A generic delayed bonus based on coarse error would reward an extra spatial representation, with no guarantee the finer sensory measurement was useful. The delayed test fails. Keep the 50/50 visual and outcome teacher.

## Which system needs the routing change?

Keep the sharp observation, the place write and the eye intact. Switch only the injection of the read's per-cell residual into positions 81–89 of the denoiser at each layer. With that route disabled the fine tokens still attend to the physical representation. The current frame's physical tokens do not attend to that frame's fine tokens. Later frames can read earlier fine tokens. Disabling only the final frame's injection preserved the physical outputs exactly. Disabling it throughout the prefix changed physical outputs, as Claude predicted.

The [matched crossover](match.json) uses AP1's own pre-look priors, denoiser and the same actual eye tape on the first 32 observations of each of 96 previously unseen worlds. Drop the first eight predictions from scoring. Compare flow components of G1 using identical latent corruptions and the same masked-prefix layout. Percentages below are errors relative to each interface with direct injection, with 95% paired world intervals. Lower is better.

| Disable direct injection throughout | Coarse error | Fine error |
|---|---:|---:|
| Native AP1 four-bank memory | +0.318% [+.256, +.389] | +0.010% [−.657, +.506] |
| Phase 3 spatial reader | −0.531% [−.680, −.395] | **−30.73% [−36.01, −25.99]** |

Compared with **native AP1 intact**, the Phase 3 reader with the old connection increased fine error 32.56%, despite reducing coarse error 7.57%. With the direct copy disabled the Phase 3 combination reduced coarse error by **8.06%** [5.64, 10.66] and fine error by **8.18%** [5.24, 11.38]. This is the useful comparison for deciding which experimental interface deserves a trial. It is a matched frozen comparison on early observations. The two memories have different evidence, poses, weights and writing procedures. It does not prove the underlying advantage comes from any specific one of those differences. Repeating with different physical prefix padding changed the Phase 3 fine result by 0.05 percentage points.

Other checks point the same way.

- On the [other 384 DEV games](real_history.json), switching native AP1 increased periphery error by .067% [.037, .099] and fine error by .427% [−.104, .927]. On the [longer independent set](stress.json) of 96 additional games, at frames 32–127, native fine error rose 1.89% [1.40, 2.49]. This argues against a universal removal.
- With the **trained Phase 3 belief**, the active Phase 3 reader and full temporal field, the [late probes](routing.json) found fine error reductions of 9.45% [7.15, 12.31] on ordinary frames, 8.34% [5.93, 11.51] on returns, 9.26% [6.61, 12.13] on changed returns. These are predictions of a crop given a mostly observed coarse scene. The paired physical changes were small and favorable. Absolute amounts are not comparable with the all-noise-level opening test.
- The [earlier full sampling test](../20261219_phase4/RESULTS.md) measured a smaller effect when the scene itself had to be generated. No new end-to-end Phase 3 training or alternative trained connection has been evaluated here.

**Verdict.** This is an interface problem for a swapped reader. Keep the native connection with the old banks. Start the next adaptive Phase 3 test by letting memory influence fine prediction through the physical tokens. A claim that the direct path is intrinsically harmful, or that no learned projection could improve on this, would go beyond the evidence.

## Sword

**Failed the rollout criterion.** The pilot trained two AP1 continuations for 256 updates each. Same checkpoint and optimizer, 65,536 real frame positions each. One extra student lane replays either original observations or the current model's detached reconstructions, gradually moving from one to four preceding frames. Both train only on recorded labels. The 2,014 real replay targets, movement, look tape and streams matched. There were 5,794 replaced history observations and 1,567 targets immediately following a replacement block. [Training checks](training.json) · [Sword log](sword.json) · [Control log](real.json)

**Cost.** The extra conditioning and training pass averaged .137 s within .593 s per update on the four-stream pilot, about +30% relative to the remaining work. The matched real replay took .586 s total. Both peaked at 1.74 GiB or less in the training allocation. These are warm measurements excluding four updates. The test measures an online short-lived cache, not a persistent corpus-wide cache or the cost of a full AP1 run.

### Real histories

The reconstruction arm reduced flow G1 on its own reconstructed contexts by 4.51% [.63, 8.50] vs control. That comparison allows each model to make different source errors. On [common fixed reconstructions](stress.json) from the unmodified AP1 in 96 other long games, it gained 2.85% [.21, 5.64] across probe times and 1.25% [−1.85, 4.39] at later probes. It was still 3.26% worse than original AP1 overall on those fixed errors.

On clean first-32 histories in the 384 primary games, the cache arm was 1.01% better than control [−.19, 2.21] but **9.39% worse than original AP1** [8.38, 10.46]. The matched control was also worse than AP1. The apparent aggregate gain over control conceals +3.98% [2.06, 5.84] on fine error and −1.77% [−3.15, −.40] on periphery. In the longer games, at frames 32–127, clean G1 was +11.12% for Sword and +8.81% for control against AP1. Restoring just AP1's original belief or just its place module left +10.85% or +11.08% respectively. This localizes the drift away from an isolated problem in either module. A two-arm comparison cannot identify the separate effects of smaller batches, the extra replay loss, learning rate and continuing on a short sample. There was no plain continuation without the extra pass.

### Self-fed generation

[All metrics](dreams.json) · [Horizon comparisons](growth.json) · [Panels](panel.json) · [Raw AP1](roll_start.npz) · [Raw matched control](roll_real.npz) · [Raw cache arm](roll_sword.npz)

Two independent draws per starting state. Lower trajectory energy is better. The 256-game panel uses random commands independent of the observed future. No filtering on survival. Evolve belief, record, poses, gaze, attention and place writes using the model's own outcomes and samples after 32 real observations.

| Horizon | AP1 | Control | Cache | Cache minus control, 95% interval |
|---|---:|---:|---:|---:|
| 1 | .04082 | .04177 | .04424 | +.00248 [+.00015, +.00503] |
| 4 | .05948 | .06056 | .06490 | +.00434 [+.00039, +.00961] |
| 8 | .08082 | .07759 | .07938 | +.00179 [−.00509, +.00817] |
| 15 | .09704 | .10584 | .10603 | +.00020 [−.00664, +.00663] |
| 32 | .13883 | .15165 | .15365 | +.00200 [−.00833, +.01224] |

The cache arm at 32 was 10.68% worse than the start (+.01482 [+.00439, +.02751]), 1.32% worse than control, unresolved. The difference in deterioration between step 1 and 32 was −.00048 [−.01155, +.01042]. There is no evidence the cache slowed compounding. Movement divergence was 18.0%, 19.3%, 20.3% for AP1, control and cache. Terminal rates were 12.3%, 11.1%, 11.3%, versus 15.6% real. Return scores were .1664, .1680, .1695. The cache-control return gap was unresolved.

In the 128 lower-noise policy games, the 32-step energy was .18448, .21075, .20599 respectively. Cache versus control −.00476 [−.02397, +.01384] is unresolved. Return score helped there (−.1266 [−.2406, −.0203] against control), but did not separate from original AP1. These tapes can encode information about the actual future and the endpoint is secondary.

### Creature loss

On the random panel the same frozen reader detected 1.90 creatures or projectiles per live frame on real observations, 1.50 on the starting model, 1.40 on the control and 1.32 on the cache arm. On the subset of observations where **all** branches were alive, the cache arm showed .089 fewer than control [.058, .121]. Even restricting to paired histories with movement agreeing with the game up to that step gave .087 fewer [.059, .117]. The clearest differences were cows and arrows. The cache arm also produced fewer trajectories with negative reward by 2.34 percentage points [.20, 4.49] versus control. These are secondary diagnostics, not simultaneous confidence claims across every metric.

On held-out observations of the original world, the reader saw 1.778 creatures/projectiles in real tokens versus 1.726 in the estimated writes, .052 fewer [.031, .075]. At zero and 1/8 signal the difference was .116 and .120. At 7/8 it was .008. The estimates are plausible sources of impoverished context. This test measures a fixed probe on real and model-produced tokens. It cannot prove that all lost detections were actual absences, or that this mechanism explains all training drift. [Counts](creatures.json) · [Source outputs](source.npz)

**Decision.** Do not put this version of the cache into AP1. Lower reconstruction loss and robust free generation are different objectives. If revisited, first stabilize the real-history control. Compare sampled, internally consistent short branches with observed distributional outcomes and retest rare-event retention. No benefit of a general Sword implementation or a different post-training strategy is ruled out by this bounded pilot.
