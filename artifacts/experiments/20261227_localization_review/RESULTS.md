# Can Saccade learn where it is from what it predicts?

27 December 2026 · [Full account of AP1, AW1, motor, eye and optimization](DAY.md) · [Review of Claude's AP1.6, including GPU checks](AP16.md) · [Reproduction](HOW.md)

![Prior, observation and correction with the direction and frequency tests](localization.png)

**Keep the design principle. Change how the correction learns.** I would give Mamba a chance to revise a running estimate every step, and keep writing encounters under the best estimate available at the time. I would freeze the world for a first test, allow the agent to leave a good estimate alone, and compare possible movements using later observations. I would hold off on the proposed random displacement of an entire stretch as the main way of teaching it.

There are two separate decisions. [AP1.6](../20261227_ap16_mazes/PLAN.md) is an exact-position, exact-depth maze world that can later teach this skill. It passed the bounded implementation checks. It contains no spatial correction head. The following are actual measurements on the earlier shared maze pilot and diagnostic readers. They do not establish that three-round Mamba has learned to localize. No full training was started in this review.

## 1. What the user is proposing

The important variable is the agent's estimate of where it is now, relative to its own history. Choose an arbitrary origin. Advance the estimate using sensed movement and turn. Ask the world for the next view from that prior, then observe the real view. Use the shared store to produce correspondences and Mamba's current state to interpret them. A geometrically coherent fit to a set of corresponding surfaces gives a proposal about the camera. It takes multiple surfaces to constrain one pose. This is a reasonable place for geometry to do the arithmetic. The brain and learned system decide when an observation is trustworthy.

What needs learning is whether the apparent conflict came from motion error, ambiguity, a changed object, a poor old observation, a faulty match, or an uninformative new view. The agent should be able to keep an earlier possibility alive while looking for evidence that separates it from another. No special queue of hypotheses or rule giving priority to an old visit is required to **test** that ability. A point estimate and two uncertainty scalars alone could never describe two separated places. The proposed belief must carry this extra information and be shown to use it. A visible map reconstructed by an outside reader would be weaker evidence.

Yes, I would keep the two existing fields. The **place field** carries relative camera position, orientation, filing-time uncertainty and enough camera-relative information to project surfaces later. Keep the sensed step and the raw depth evidence distinguishable from the estimate. The **belief field** carries the learned context, including possible explanations, disputed landmarks and anything map-like that develops. The full recurrent state can retain more than the exposed vector. This would be a learned localizer in the agent’s own frame. Without an outside anchor it cannot identify a unique Earth coordinate, or even an absolute north. A rigid change of world axes leaves all local observations consistent.

The practical design decision is to make the spatial question available continuously, without requiring a deliberate action. On every observation Mamba may accept, combine or decline evidence. Active inspection is a separate choice. Later, when the agent is uncertain which of two corridors it is in, intent can tell the eye what the alternatives predict differently. The present experiments establish neither that behavior nor a need for a fourth independent memory consumer.

The [proposed order](../../../saccade/design/PLACE.md) is good. A pose estimated using image t cannot be used to claim that image t was correctly predicted. Its first honest prediction test is t+1. Once t has arrived, it is fair to compare explanations of t for inference. That comparison must be kept separate from the original scored forecast. The preceding visual window retains its local relative geometry. A correction to the global frame should not make the last few views jump relative to one another. In an imagined rollout, generated motion can advance the estimate. Generated pixels cannot independently confirm it.

## 2. The lesson exists, but the proposed direction fails its first check

[Protocol](MEASURES.md) · [Exact computation](stretch.py) · [All directions](directions.json) · [Sampling checks](checks.json)

I used the shared maze pilot's fourth checkpoint, as in the previous loss study. I took three complete 64-step sequences on each of 24 other DEV mazes, starting at steps 256, 512 and 768. Each maze contributed one 25 cm, one 50 cm and one 1 m shift in a random direction. The harder condition added 5°, 10° and 20° respectively around the beginning of that sequence. I moved the older filed points and their cameras together relative to the current block and its eight prefix frames. I held the percepts, belief, previously written values and sampled noise fixed, and rescored the actual ramped G1 flow loss on all sensory groups. No shortcut bootstrap term, pose labels for learning, or optimization of the world.

First I asked whether a known correction helps. The true alignment beat the displaced one on **72/72** translations. Moving halfway there helped on **71/72**. With heading error those became 71 and 62. This confirms much of the original observation about image quality.

Then I hid the right direction. Per sequence I used sixteen independent sign vectors, measuring one-sided differences from the displaced baseline. The primary radius was 10 cm on each planar coordinate and 2° when heading was included. With shared noise the repeated corners have identical losses, so they need computing only once. I declared 20° per metre for angular comparison. This fixes how much a wrong heading counts for this stress test.

| Asked for a direction within 45° of the right one | 25 cm | 50 cm | 1 m | Overall, 95% interval by maze |
|---|---:|---:|---:|---:|
| Position only | 22/24 | 20/24 | 11/24 | 53/72, 73.6% [62.5, 83.3] |
| Position and heading | 12/24 | 11/24 | 5/24 | 28/72, 38.9% [27.8, 51.4] |

The [proposed 80% mark](../../../saccade/design/PLACE.md#6-how-we-will-know) is missed on the point estimate even with known heading. Its interval includes the mark. Joint recovery misses by a wide margin. Changing the radius to 5 or 20 cm gave 70.8% or 79.2% for position. Balancing all signs gave 75.0% and 45.8% in two and three dimensions. Averaging the success rates of 10,000 fresh sets of sixteen signs using the same loss surfaces gave 74.8% and 43.3%. A single random direction gave 47.2% and 25.2%. These are measurements on this particular teacher. Repeat the directional check against the actual AP1.6 before relying on any estimate of its learnability.

**Why it matters.** Sixteen lanes with sixteen different walks do not give sixteen directional measurements of one walk. Sharing weights can still train a statistical estimator over many walks. But shifting every time step identically measures only sensitivity to a rigid offset. For two equal and opposite 40 cm errors, the derivative of mean squared error under a common translation is exactly zero, although both positions need to move. Uncertainty and time-varying slip also need a way to affect the measurement independently. The original method of [Spall](https://www.jhuapl.edu/spsa/pdf-spsa/spall_tac92.pdf) is a stochastic optimization method with an expectation over perturbations. The two-evaluation result does not guarantee a useful direction in a particular discontinuous lookup.

## 3. What can emerge from image loss alone?

I separated three requirements. Can the image predict which plausible corrections will help? Can a reader know that at decision time? Would perfect optimization of the image score amount to finding the right place?

### Is there something worth choosing?

I used another 24 mazes. From the current image only, existing appearance codes and depth, the previous diagnostic produced a near and a wide rigid fit to samples of prior surfaces older than 64 steps. The third choice was to leave the estimate alone. There was no simulator-derived choice. For this first **retrospective** check I used future frames 1–31 to choose and 32–63 to judge. Mean later picture loss fell by 17.9% [8.4, 28.2] on shifts and 27.0% [15.9, 38.6] on shifts with turns. Yet on position alone, mean later path error was 0.585 m against 0.583 m. On only 23/72 and 17/72 sequences respectively did either proposal actually get inside 25 cm **and** 5°. This sets an important ceiling on a perfect selector of these two offers. The separate lost-view check went from 30.7% to 29.3% after removing future normalization. These results agree that a single observation often lacks a good solution. [Offers](choices.json) · [Path errors and ceilings](checks.json) · [Lost-view measurement](lost.json)

### Can the decision be made now?

I fit a seven-input linear reader to predict the reduction in future picture loss. It reads the current match evidence, fit residual, overlap, visual agreement and correction size. **No true position, target movement or reward goes into the fit.** An initial cross-fit on pairs of the 24 mazes found improvement with a turn and poorer accuracy for pure shifts. I then fit on those 24 mazes and evaluated on the other 24 used in the direction study. The fits are disjoint from their evaluation mazes. This is exploratory reuse of DEV, not a new locked benchmark. [Cross-fit](immediate.json) · [Protocol](COMPONENTS.md) · [Whole and split fits](components.json)

Each condition uses the same 72 starts. The mean below is physical distance error on the **later 32 steps** after one initial adjustment and correct relative motion from then on. A camera with a slightly wrong heading can miss by metres after driving. A zero cost at the cue is no guarantee of staying on track.

| Imposed error | Keep the prior | Rank complete fits | Separate shift and turn choices | Complete fits and current mismatch |
|---|---:|---:|---:|---:|
| None | 0.000 m | 0.380 m | 1.041 m | 0.106 m |
| Shift | 0.583 | 0.636 | 1.054 | 0.706 |
| Turn | 1.912 | 1.221 | 1.409 | 1.263 |
| Both | 2.085 | 1.540 | 1.678 | 1.493 |
| Three drift conditions | 1.527 | 1.132 | 1.381 | 1.154 |

On drift the coherent fit saved 0.394 m [0.258, 0.539] and reduced later G1 from 0.01823 to 0.01374. Taking the narrow answer every time reached 1.329 m. Combining separately selected components lost 0.248 m [0.123, 0.379] relative to the coherent fit. Most benefit came from heading. At the instant of adjustment the mean shift error across drift cases barely moved, 0.389 to 0.388 m, while heading error went from 7.78° to 5.82°. The separate fit does not settle whether an anisotropic estimate of uncertainty would help. It tests composing parts selected independently.

**Can surprise help the agent stay put?** I added one input to the same reader. How poorly did the unchanged prior explain the image we have just seen? The precise number was log G1 on the observed image with fixed corruption. Corrected alternatives' scores and future errors were unavailable as inputs. On clean sequences it stayed put on 40/72 instead of 18/72. The ensuing error fell by 0.274 m [0.081, 0.578]. Still, 0.106 m [0.055, 0.169] of unnecessary movement remains. On drift the change versus the earlier reader was unresolved, including the worsening on shifts alone versus keeping the prior. Exchanging this extra number between mazes within the same perturbation type and size yielded almost the same pooled error, 0.896 vs 0.892 m. It may convey general severity rather than where this particular camera is. There is no direct result here about calibration of a recurrent posterior. Computing G1 at the cue in use could itself cost an extra pass. [Information controls](prior.json)

### What if we could compare the alternatives perfectly?

With no new model calls, I ranked the three possible transforms using just the cue, then four observed frames, then 32. Future assessment always used frames 32–63. These are diagnostics of verification **after** the relevant observations arrive. They require evaluating the same sequence under alternative alignments. No such ability is in the running agent. The last two rows deliberately use the answers to show limits. [Protocol](VERIFY.md) · [Results](verify.json)

| Selection evidence | Later position error with drift | Later position error when already correct | Later G1 with drift |
|---|---:|---:|---:|
| Keep prior | 1.527 m | 0 | .01823 |
| Cue image only | 1.170 | .352 | .01348 |
| First four observed images | 1.075 | .008 | .01325 |
| First 32 observed images | 1.258 | .001 | .01219 |
| Perfect foresight of the scored image loss | 1.607 | .006 | .01029 |
| Perfect foresight of the scored trajectory error | .846 | 0 | .01203 |

The four-image decision saved 0.452 m [0.277, 0.621] on drift, with a remaining 0.008 m [0.002, 0.015] cost on clean starts. On shifts alone it still gave 0.640 m. These points motivate the ability to defer a large correction until another view corroborates it. **They do not choose a fixed four-frame clock.**

The last two rows reveal a specific weakness. Even selecting the best image score on the very frames graded, the selected trajectory was more than 25 cm worse than the best available trajectory in 42/216 drift cases. In 31/216 cases over 14 mazes it was over 25 cm worse than staying. Median path error improved from 1.00 to 0.51 m. Very bad tails reversed that mean comparison, whose interval overlaps zero. Dropping the worst maze changes the mean from 1.607 vs 1.527 to 1.345 vs 1.498. Keep the tails in the result.

**One example worth inspecting.** In maze index 61 at step 768 with both errors present, the selected transform left a 101.9° heading error and took the later path from 6.31 to 21.96 m error. G1 improved from .02415 to .00217. Only 47% of later cells received any candidates from the displaced older history, compared with 74% for staying and 99% for exact geometry. With no older evidence at all the loss was .00183. Correct alignment gave .00142. Neither good solution was among the three options. Across those 31 mistakes, older coverage fell in 28 and removing old memory scored better than the chosen correction in 30. These counts measure projections, not used attention. The result is consistent with avoiding a wrong memory sometimes being easier than locating the right one. It does not identify the internal cause of every mistake. [Tails and reprojected geometry](tails.json) · [Projection code](tails.py)

**Design consequence.** Let the model express “this recollection is not helping” separately from “I should move my estimated camera.” The former can happen without the latter. Preserve the original frozen forecast and a no-old-evidence reference for evaluation. The model should earn confidence from predicting later independent views, not simply making historical evidence harder to retrieve.

## 4. Ask every step? Yes, if asking and moving are distinct decisions

[Earlier test](../20261227_spatial_belief/RESULTS.md) · [Matched frequency test](schedule.py) · [All walks](frequency.json)

The original frequency comparison changed two things. The every-step and every-eighth schedules used judges trained for different scales of motion error. The original code also normalized appearance using the entire held-out walk. Holding a prefix fixed while replacing its suffix changed earlier appearance codes. I froze statistics on the four fitting mazes, kept Claude's trained diagnostic weights intact, fixed each opportunity's sample by maze and time, and crossed both judges with both schedules on 20 evaluation walks. Each one writes subsequent history using its own estimate. They start with a known pose. The judges received true injected errors in their original training. This experiment isolates frequency. It does not demonstrate how Mamba will learn.

The quantity is the share of old surface samples lying within 25 cm of where they are now expected, averaged by maze. A higher number is better.

| Scale emphasized in fitting the judge | Every eighth | Every step | Difference, paired by maze | Mean trajectory error, eighth → every |
|---|---:|---:|---:|---:|
| 0.1 m | 19.25% | 34.31% | +15.07 points [9.64, 20.42] | .97 → .88 m |
| 0.4 m | 19.30% | 13.89% | −5.41 [−8.73, −1.97] | 1.16 → 3.91 m |

Without consultation it was 6.67%, at 1.69 m mean trajectory error. Exact geometry reached 96.29% alignment. The smaller judge improves local agreement much more clearly than absolute trajectory accuracy. The latter difference between frequencies was −0.095 m [−0.358, +0.141]. The larger judge drifts badly when trusted every step. The suffix leak is real but changes the first judge's score by only 0.35 points in the matched replay, unresolved.

**What qualified as old?** A surface with a matching voxel more than 64 steps ago can also have been visible recently. On a stricter subset with no intervening sighting of that 25 cm voxel, only 29,136 of 73,471 samples qualified. The two changes there are still +14.76 and −4.94 points. A voxel test is only a proxy for matching actual visible surfaces. The [frozen evaluation](../20261223_maze_judge/RESULTS.md) should retain its separate visibility computation.

There is a second distinction about time. The proposed 64-step block boundary can let a request at the first step see a memory just one step old. Restricting access to a previous block gave 32.12%, versus 34.31% for a minimum age of 65, unresolved. A block boundary is a scheduling decision. It cannot guarantee an independent landmark.

## 5. How to make the proposed computation causal

There is a subtle problem with adding up corrections computed along one stale path. Suppose a camera is stationary, its initial error is +1 m, and on every step a valid observation removes 10% of the remaining error. After 64 steps the correct error is 0.9 to the power 64, or 0.00118 m. Predicting all 64 residuals against the initial path and prefix-summing them gives −5.4 m. Repeating such whole-path estimates twice more gives +14.76 and −26.904 m. Three rounds alone do not fix this. This is a counterexample to one implementation of the prose. It is not a measured failure of the staged AP1.6 code, which does not update a spatial estimate. [Executable check](checks.py)

For fixed proposals and trust within one round there is an exact fast route in a local linear chart. If a proposal is an **absolute** estimate z, with gain g and sensed displacement u, use

```text
prior[t] = posterior[t-1] + u[t]
posterior[t] = (1-g[t]) * prior[t] + g[t] * z[t]
             = A[t] * posterior[t-1] + B[t]
compose((A2,B2),(A1,B1)) = (A2*A1, A2*B1+B2)
```

The parallel prefix agreed with the serial result within 7×10⁻¹⁶ in the example. This proof applies to affine scalar or fixed linear updates. Heading wrap, body-frame rotation, evidence reassociation, uncertainty propagation and state-dependent trust complicate the full operation. Start with a literal step reference on a short sequence. Check current, later and previous beliefs, positions, writes, loss and derivatives against any parallel version. Re-evaluate matches in subsequent rounds, using the **same incoming prior** for the same observation. Do not turn three computational rounds into three measurements that each shrink uncertainty.

The explicit stay weight must really mean stay. In the current sketch an unconstrained own correction can move the pose even with 100% stay. An optional correction for a learned motion bias is sensible. Make its effect individually measurable. For an ambiguous corridor compare fits which explain distinct places coherently. A coordinate average can place the camera inside a wall. Retain the possibility of delaying commitment.

## 6. How much is biologically or computationally grounded?

The strongest support is for integrating self-motion and using cues to correct the integration. In rodents, grid error depended on distance and time since a boundary, and boundary encounters produced direction-dependent corrections. Sustained disagreement with visual landmarks can change how subsequent motion is integrated. These suggest testing short-lived pose correction separately from a persistent change in movement calibration. They do not require a perfect absolute compass. [Hardcastle et al.](https://pubmed.ncbi.nlm.nih.gov/25892299/) · [Jayakumar et al.](https://pubmed.ncbi.nlm.nih.gov/30742074/)

There is direct evidence for rapid acquisition within one exploration. In a novel environment the ensemble code in rats improved rapidly. In an unrewarded new environment in mice, some fields appeared on the first visit, while many developed more gradually. That supports letting the location estimate update during ordinary perception. It does not demonstrate an automatic conscious question, a fully metric 3D map on the first traversal or a fixed number of internal states. [Wilson and McNaughton](https://pubmed.ncbi.nlm.nih.gov/8351520/) · [Mouse CA1 recordings during free exploration](https://pubmed.ncbi.nlm.nih.gov/35054826/)

Hippocampal ensembles can alternate between maps after a cue conflict. Recalled information can also contribute to a later request. These findings motivate separate tests for maintaining alternatives and for following up a retrieval. They do not specify the number of hypotheses, mandate a dedicated recurrent network, or make a second use of the same episode independent evidence. [Jezek et al.](https://pubmed.ncbi.nlm.nih.gov/21964339/) · [Koster et al.](https://pubmed.ncbi.nlm.nih.gov/30236285/)

One particularly close computational precedent is the landmark inference in appendix D of GTM-SM. It combines an action-based expectation with places retrieved through appearance. DVBF-LM explores jointly inferring pose and map from sensor histories with an explicit latent map. Learned correspondences followed by a weighted geometric fit also have precedent in registration. They motivate a division of work between learned judgment and geometry rather than supplying a ready-made result for Saccade. [GTM-SM](https://arxiv.org/pdf/1804.09401) · [DVBF-LM](https://arxiv.org/pdf/1805.07206) · [Choy et al.](https://openaccess.thecvf.com/content_CVPR_2020/papers/Choy_Deep_Global_Registration_CVPR_2020_paper.pdf)

Can a map or multiple beliefs emerge within one lifetime? There are positive demonstrations in recurrent navigators, but the training signal and the test matter. Kanitscheider and Fiete addressed noisy navigation with a trained recurrent filter. Wijmans and colleagues found task-dependent information in the state of navigation agents. Gregor and colleagues found that future prediction beyond the next frame mattered for learning a consistent map in their setting. One cannot infer from those findings that our single-step loss or plentiful external memory will induce the same representations. [Kanitscheider and Fiete](https://arxiv.org/abs/1609.09059) · [Wijmans et al.](https://arxiv.org/abs/2301.13261) · [Gregor et al.](https://proceedings.neurips.cc/paper_files/paper/2019/file/2c048d74b3410237704eb7f93a10c9d7-Paper.pdf)

## 7. What I would actually build, in order

1. **Keep the exact-geometry world as a reference and teacher.** From a known anchor, advance a relative camera estimate with sensed odometry. Withhold the global simulator frame everywhere in the eventual drift tests, including memory addresses, any position rotations, motion inputs and historic coordinates. Test invariance to translating and rotating the entire hidden simulator frame. The noisy odometry and camera-relative measured depth are legitimate inputs. Perfect metric depth remains a declared sensor assumption.
2. **Let the same Mamba do the judging first.** Preserve correspondences and fit quality for each candidate. Give it the option of making no geometric update and separately rejecting a view for prediction. Retain beliefs and filing-time uncertainty alongside the views. A second network only earns its place if good evidence and a working teacher fail through this consumer. Replacing the consumer because a common perturbation gives insufficient direction would change the wrong part.
3. **Use subsequent predictions to teach the choice.** Occasionally compare the unchanged continuation to one feasible alternative over several later observations, matching commands, noise and all prior evidence. Estimate the relative benefit of a coherent correction. Do not count cheap improvements from silently disabling memory as an established success. The pairwise signal can train the existing weights without labels of pose or extra semantic tasks. A local differentiable geometric residual within the candidates is a possible complement. Give separate credit to distinct correction times. No result here proves convergence of a learned recurrent version.
4. **Measure uncertainty as a prediction.** By stated uncertainty, plot subsequent distance, heading and frequency of large errors, with risk versus fraction of corrections accepted. Compare repeated identical evidence to a newly viewed independent landmark, look-alike corridors to disambiguating views, no landmark to misleading evidence, and a true jump to an object that moved. Test recovery and confidence after cues disappear. A scalar that monotonically increases on a walk is insufficient. Evaluate clean motion, translation alone, heading alone and both, including sustained slip, without retuning on those panels.
5. **Leave the original observations intact.** Claude's idealized poor-odometry maze simulation had a usable memory in reach 82% of the time with current-only correction versus 86% with refitting. But when using the newest there the corresponding numbers were only about 44% and 57%. This is a warning about stale addresses even with simulated recognitions. It does not settle whether a graph is needed. If ghosts persist after the reader learns, compare a reversible *read-time* transform for a coherent visit against full refitting. Preserve what was actually sensed. [Original simulation](../20261227_spatial_belief/RESULTS.md)
6. **Make the two levels of memory distinguishable.** After a long walk, deny further external reads, hold the current window and commands fixed, and probe both the emitted belief and the recurrent state for remote walls and alternative routes. Add a behavior test after a disambiguating view. The earlier linear reader explained about 4% of 128-step displacement variance, compared with 3% from recent motion alone. That is little readable evidence in this output and leaves nonlinear or unexpressed information open. [Original probe](../20261227_spatial_belief/where.txt)
7. **Keep the rover question open.** Teach a reliable observation model first and introduce plausible drift while it can still learn to use memory. Preserve some clean examples. Test biased wheels, changes of traction, orientation drift and missing depth separately. Gravity constrains tilt. It does not give global yaw. A successful flat-maze experiment still leaves 3D rotation, terrain, visibility and sensor timing to test.

I would authorize a bounded localization study only after the exact-position model holds up, with these failure modes in the test from the beginning. For a practical decision today, the [AP1.6 handoff](AP16.md) describes what passed on the staged package and what needs an explicit budget decision.
