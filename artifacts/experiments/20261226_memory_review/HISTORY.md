# How the question changed, experiment by experiment

Private review for the user and Claude. Review base 150bf1fa on craftax-clean-baseline. I followed the 21 commits through b3ca8635, the sleep follow-up at 2765f879, the teacher correction at db393d7d, the results at 791f0c4f, the split search at 9555a2e7 and the final report at cac6f02b. The older [design](../../../saccade/design/AGENT.md#L403) and the newer [agreement](../../../saccade/design/EYE_AND_MEMORY.md#one-way-of-asking-agreed-25-december-the-user) refer to different stages of adoption.

A common read rule, one learned projection shared by several consumers, a shared store, and a recalled answer which can itself become a complete new query are four separable claims. The studies below answer them to different degrees.

## 1. The teacher and counterfactual requests · 06f4f424

[Teacher](../20261224_maze_teacher/teacher.py#L108) · [Aim check](../20261224_maze_teacher/aim.txt) · [Raw census](maze_rows.json)

* A separate controller for each possible target shares the sensed layout and object notices. It starts afresh on exploration at each decision. This removes its private destination from the teacher's state. The same frame has three or six possible immediate commands, resolving a genuine ambiguity of recorded walks. The controller still has privileged object detections, locations after notice, and surface identifiers.
* Recounting the files gives 14,688,000 possible labels over all labelled splits. Of these 12,960,000 belong to the training split, with 12,958,116 valid labels. They come from 2,880,000 training transitions in 2,880 mazes. A goal label is not a new experience, and the pilot draws one goal for the moment. It does not receive every possible instruction at once.
* The small aim test was 24 large mazes for 1,000 steps. Keeping a destination averaged 14.875, choosing again 14.583. It checks how well each planner travels. Agreement on a particular state is a separate question. On the pilot judge's search steps the two teachers often disagree. That difference matters again in step 11.
* The census defines hidden as fewer than 25 pixels. Among all 8.64M large-maze TRAIN labels, 5,952,737 valid targets were noticed previously and below that threshold. Requiring no visible pixels leaves 5,796,745. Neither count measures how many require long recall.

## 2. Mamba state carry · b18143be

[Kernel call and carry](../../../saccade/model.py#L183) · [Original independent check](../20261223_feedback_review/patch_check.json)

The phase value computed in higher precision stays unchanged, while its derivative now comes from the fused kernel's returned state inside the same loss. Training still detaches at update boundaries. This repairs a specific credit path in split calls. It gives no new retrieval target or additional information at inference. I checked the source change. The earlier 102 GPU tests are Claude's report. This review deliberately ran no GPU tests.

## 3. Small free questions · 31f4ef4e

[Plan and two amendments](../20261225_free_questions/PLAN.md) · [Network](../20261225_free_questions/motor.py) · [Saved predictions independently paired](early.json)

**The first failed comparison was informative.** On the original requests, the recorded player's motion gave away the target. A present-only classifier looked good and a remembered one tended to copy the same route after a cue change. The question about a new goal became meaningful after redrawing it. This is closely related to the imitation problem in which conditioning on history improves offline likelihood yet reduces return. [Wen et al., 2020](https://arxiv.org/pdf/2010.14876)

**The second failure was about the initial representation.** Mixing the look, pose and time before comparing them gave the requested object 0.66% of attention at initialization, against 0.57% uniformly. A direct comparison of the visual channels gave 3.52–75.35%, depending on sharpness. This study changed parameterization and initial signal together. The planned isolated arbitrary-name arm was dropped. It does not prove that a name could never learn to cue an object.

I matched the first nine columns of the saved decisions across all five tested alternatives, covering 20,026 valid choices on 120 large mazes. Frozen world codes, one seed, next-command supervision. Training sampled 5,120 patches. The “all” reading uses all patches from a four-step stride, including current evidence.

| Motor | Needs the object, 4,889 | Alternate cue, 2,371 | Needs the layout, 973 |
|---|---:|---:|---:|
| Present only | 38.6% | 39.1% | 41.5% |
| Free, mixed features | 49.0% | 43.2% | 51.3% |
| Explicit image and map | 67.5% | 67.9% | 47.0% |
| Free with matched appearance | 71.3% | 73.8% | 49.1% |
| Matched appearance, place and age | 71.0% | 73.2% | 50.4% |

The matched-appearance motor gets the original *and* alternate command right at 48.5% [46.0, 51.0] of these 2,371 switches. It emits the same command for both in 30.7%. “Goes there” in the source table is agreement on one command. The 85% within one metre for the best read uses a question selected on other mazes and a supplied visual template. The ranking problem I worried about in the previous review was solvable with compatible codes. This is strong design evidence.

**One result hidden by averaging.** Of the 973 layout cases, 486 also needed an old target. In those, retaining the older evidence helped the matched-appearance motor by 10.5 points. In the other 487 it hurt by 11.3 points. The two effects cancel. This is an exploratory split on a very small trained motor, but it shows why “uses old walls” cannot be inferred from the pooled number.

The small controllers tested live earned between 0 and 0.8 in the first 1,000 steps. The tests establish selective addressing and imitation. They do not establish navigation.

## 4. First full maze motor · 218d8867, 1435f863, e85fcfc5, 55acb0d6, dcd4391e

[Design](../20261224_maze_motor/DESIGN.md) · [Plan and timing](../20261224_maze_motor/PLAN.md) · [Results](../20261224_maze_motor/RESULTS.md) · [Interventions](../20261224_maze_motor/rounds.py)

Eight tokens use separate motor weights beside the frozen eight-layer world. The motor forms a provisional choice, attends to the world, asks for older information four times, and adds a post-look correction. The goal begins as a pictured colour in the same perception code as stored patches. The agent also labels games it actually played using a teacher. This is a different distribution from the latest, recorded-only pilot. The revised training system staggers streams and limits reuse of early games. The reported speedup was 4.3 to 1.6 seconds per update. I inspected the old and revised designs and timing claims, and did not time them on the occupied GPU.

**Play, 3,000 updates.** I recomputed the scores and quartiles from the episode logs. The 24 small games averaged 15.21. On 24 large games the mean was 15.46 [8.08, 24.08], median 6, with 11 at five or below and 13 without reward in the last two quarters. Against the scripted 64-step player, the paired advantage was 0.96 [−7.33, 10.08]. Its teacher scored 73.42. The exact pose and depth, demonstrations and privileged teacher differ from the published competition protocol. [Memory Maze](https://arxiv.org/pdf/2210.13383)

**Queries.** At the final monitor it matched 70.2% of teacher commands, including 72.2% when the object was needed. A separate eight-game diagnostic found a 36.3-point cost to another maze's past there. Blocking sequential use of earlier answers cost just 1.7 points. The intervention replaced a round’s answer by a mean. Earlier questions had more influence. The diagnostic used different games, inputs, teacher variants and read budget from the new pilot. I found the report. The full per-choice archive for that intervention was unavailable. The planned 64-step live ablation was dropped.

**The inference I would soften.** In seven of the eight small games that stopped scoring, the teacher could have located the target. The notice flag is ground truth about the previous images. It cannot certify that the stalled motor retrieved a correct location or route on those decisions. The motor stopping after contradictory turns is consistent with weak persistence, weak place recall, an unusable answer or poor recovery. The average attention diagnostic uses another panel.

**Token collapse and its control.** Claude found tiny differences among the eight tokens. The second motor gave them separate projections, with measured differences around 14%. The logs at 800 updates give 63.15% versus 62.65% on all choices and 66.1% versus 66.0% on the object subset. That run was deliberately stopped. It rules out a large immediate rescue. It leaves full training and actual play with those tokens open.

## 5. A general program for asking · 182e99e0, 6b8fd5ce, 3b2fb053, 27b0c4fd

[Seven-phase program](../20261225_way_of_asking/PLAN.md) · [Life census](../20261225_way_of_asking/lives.py) · [Maze demand](../20261225_way_of_asking/mazes.txt) · [Ambiguity](../20261225_way_of_asking/twins.txt) · [Binding](../20261225_way_of_asking/average.py) · [Route test](../20261225_way_of_asking/way.py)

The change of emphasis is important. A mechanism is justified by what a general agent must do. Environments reveal whether it works. That is a better test of the original Saccade thesis than tuning an explicit goal locator on this maze.

* **Lifetime opportunities.** The Craftax census counts repeated gains using inventory increases, body changes and a change in sleep state. Its 332,569 examples more than 64 steps after the first such event in a life provide opportunities. They are not 332,569 clean trials where an episodic answer was indispensable. A clock, recurrent state, or a count that resets per life can answer some of them. The analytical archive has no secret state available to the actor. The evaluator can use simulator bits to check the label.
* **Maze needs.** Among previously noticed but currently small/hidden targets, the teacher changes its mind in about 36% of cases when deprived of old object observations, versus 6.9% for walls. The exact target colours are distinct. The two-target variants in twins.py are a test construction. The recordings do not themselves require choosing between visually identical instances.
* **Binding.** In a constructed pair task with the first motor's representations, the reader of separate memories located a named member within 2 m on 86% of cases against 9% for the pooled representation. Equal averaging of sums of independently encoded appearance and position discards which went with which. There is also a normalization and a finite readout. This does not show that nonlinear binding or several learned mixtures cannot preserve identity.
* **Depth and breadth.** I recomputed 3,375 of 47,847 decisions depending on remembered walls. Given correct geometry and target, old walls within three squares of the body fixed 12.0% of these commands. Walls within three of the line to the goal fixed 87.8%, and four iterative route corrections 80.5%. The line query already knows a goal location, usually covers a much larger area, and has access to a programmed graph search. This is evidence that relevance can depend on a preceding answer. There is no equal-compute trained-agent comparison of those schedules here.
* **Still open.** Rival episodes, reliability of a decision to abstain, answering again, communication to other consumers and learning across extended lives are distinct questions. Only parts of this program were exercised in the next two panels.

## 6. The recall panel · 026a6ac0 and a1098b99

[Panel protocol](../20261225_recall_panel/PLAN.md) · [Findings](../20261225_recall_panel/RESULTS.md) · [My raw reanalysis](frozen.json)

The agent was already trained. The tester collected its percepts, internal states and poses, built auxiliary projections and readouts on monitor worlds, then tested what a supplied cue could recover from older moments. The training code did not acquire a new behavior in this study. Looking up an event required leaving its vicinity and at least 64 steps of separation. A hit in the main comparison means at least half the present view was covered by the candidate. It is a spatial definition of an event. The denominator is conditional on there being a matching event.

I re-read both trained feature archives and both random-initialization controls. Of 21,508 sampled Craftax questions, 12,104 had a qualifying return. In mazes it was 21,276 of 26,152. Reading the saved scores gives the following approximate rates.

| Cue | Craftax | Maze |
|---|---:|---:|
| Belief, trained | 11.7% | 20.5% |
| Sight, trained | 46.8% | 42.3% |
| Sight, two random initializations | 46.6%, 43.3% | 42.3%, 42.3% |
| Learned comparison of sights | 65.3% | 44.7% |
| Learned sight comparison plus rough place | 77.0% | 48.0% |
| Last combination with untrained backbones | 68.7%, 68.6% | 48.2%, 47.8% |

The random backbones still get spatial calibration, monitor-fitted comparisons and the original fixation tape. The camera result largely reflects repeatable observations and geometry. The Craftax change in brightness makes comparison itself more important. The learned comparison is derived from pairs at the same measured place. It is distinct from the learned projections in the new integrated pilot. Both conclusions survive these distinctions.

The test of what happens next is a ranking over pairs of moments within a world. Direct readout of the belief beats a lookup similar to it. For “good in eight steps”, current belief, single similar observation, similar observation from another world, and a blend give about 0.81, 0.62, 0.60 and 0.69 on Craftax. Maze scores are about 0.99, 0.90, 0.88 and 0.95. The old belief already used memory. “No memory” here means no further lookup by this probe. It is not a comparison with a memoryless agent. The worlds use different event semantics. A 0.99 ranking on the camera task is also a warning about the demonstrator heading for its instruction.

The controls on age, cue size, random looks, different weights per task, view overlap, novelty, what follows, and agreement of cues make a good *availability* study. Some use true labels, some use geometrical pairing, and some only use the original representations. The claim about world-specific visual recall is strongest in the mazes. A diagnostic about what used to be in view gives vision an advantage. A finding that a belief returns **similar circumstances** elsewhere does not imply it cannot address a particular event under other demands.

## 7. One operation, six diagnostic questions · d9d228a1 and 7f1fbc36

[Protocol](../20261225_one_recall/PLAN.md) · [Program](../20261225_one_recall/askers.py) · [Results](../20261225_one_recall/RESULTS.md)

Here the crucial intervention was your reversal of the proposed “outside asks, inside answers” restriction. A remembered location can cue food. Hunger can cue a location. A picture and a goal together can resolve otherwise ambiguous places. The same evidence can support all three. A shared rule with different field weights is an economical way to express these demands.

The claims concern a grid search on fixed experience, much of it deliberately generous to the hypothesis, with weights chosen on separate monitor worlds. I re-aggregated the saved per-world sums and counts, including both single-direction restrictions. The following are the distinctions I would keep from the eight criteria.

1. **Expressivity.** The weighted operation matched or exceeded the specific hand-built comparators on the chosen measures. It did not compete against every specialized learned design or prove that a single trained key suffices.
2. **Cue direction.** On the 31,011 maze object questions, external cues found 76.36%, internal 72.51%, both 84.46%. Small mazes reached 96.34% with both, large ones 77.89%. The context-only arm uses whether an instruction was met. Of 22,437 queries with such a precedent, it succeeded almost 100% of the time. On the remaining 8,574 it reached about 0.58%, versus 44.75% external and 45.37% combined. A useful result about binding success to a place, with an unusually effective success marker. The older table had supplied visual templates and simulator-derived fields. The trained pilot does not begin with these.
3. **Several comparisons of one observation.** Normalizing away illumination can improve finding a location across day and night and hurt finding an object by an imagined daytime appearance. Two projections are defensible capacity. No law says that each sensor needs exactly two.
4. **Recency.** The 98.76% revised-cell result used the optimal weights on an explicit location, with terrain identity available for scoring, on a set where the newest unobscured sighting was correct by selection. It makes a sharp age preference plausible. Brightness, obstruction, hidden changes and an inferred location are harder. The 98.76% must not be compared to the pilot's pixel error as a loss in accuracy.
5. **How trustworthy is the answer?** Spread and strength rank which cells have poor reconstructions. The prediction error belongs to the diagnostic retrieval itself. It does not measure which actual eye movement would pay.
6. **Asking again.** Craftax rose from 70.35% to 84.81%. The code first ranks up to 4,000 matching entries, deduplicates rounded locations, then rechecks up to 32 places in recent light. These are *separate candidates* until the final decision. The same scores with an arbitrary weighted mean fed back through the motor were never demonstrated. Maze performance was protected by the option of a zero second weight.
7. **Current belief.** A small incremental ranking difference on top of an existing belief is compatible with useful retrieval during formation of that belief. An eight-step event indicator or waiting-time ranking is also different from forecast log loss.
8. **Reading someone else's result.** A diagnostic distance-to-goal can improve a ranking of how soon a target will pay. This is a particularly useful direction for AL1. The gain came from a tester computing the distance and combining the signals. No trained value module is attached yet. I also found held-world normalization in two calculations, documented in [the normalization check](VALUE.md).

Two subtleties affect interpretation. In [the reverse maze test](../20261225_one_recall/askers.py#L366), only successful moments are queried. By definition the credited identity there is the current requested identity. The internal-cue variant is allowed that same need. Copying the request itself gives 100% on the offered rows. The reported roughly 68% is a ceiling for retrieving a corresponding earlier success. It is not an unconstrained ceiling for knowing what that place offers. The external-only lookup remains informative. In the primary forward probe, the code returns the observer's location on a context-only match and the patch's location on a visual match. Both are useful, though the compared fields and returned coordinates change together.

## 8. Preflight on fields, eye, recency and cost · 1e1e786c

[Fields](../20261225_grown_together/fields.py) · [Eye](../20261225_grown_together/eye_need.py) · [Timing and older checkpoints](../20261225_grown_together/measured.txt)

* Replacing hand-chosen comparisons by the actual delivered fields cost almost nothing on the Craftax monitor folds. On mazes, the supplied target question fell from about 88% to 83%, recovering to about 86% with two projections. The folds reverse roles. I re-aggregated the stored results. They used a suitable target picture and geometry-based pairs while learning the comparisons, so this is a ceiling test for the joint experiment.
* The eye test scored all 49 areas at 576 selected moments in 72 Craftax monitor worlds and 480 in 48 maze monitor worlds. Around half were selected near reward. This tests **incremental immediate predictive value**. Recomputing with the predictor scale estimated inside each fitting fold left the Craftax outcome difference for adding the memory features at −0.0053 [−0.0156, 0.0048] nats, and the maze difference at +0.0014 [−0.0019, 0.0050]. Keeping the eye out of the new query mechanism is reasonable. Delayed benefits, motor relevance and future learning remain open.
* The old reader's soft heads had relatively weak median age slopes. Its newest-first heads apply recency structurally, so score slopes alone understate the old reader's preference. The pilot begins with a range of age scales. The assignment of the scales is learned only after that initial bias.
* The old speed projection counted the motor's isolated cost and missed its extra pass through the world. Timings from the actual run supersede that estimate. The prior evidence that memory already matters after two checkpoints justifies a pilot. It cannot establish an asymptotic ranking.

## 9. The joint pilot · a947e947 and 8a624b0e

[Plan](../20261225_grown_together/PLAN.md) · [Night order](../20261225_grown_together/night.sh) · [Comparison protocol](PLAN.md)

Each environment trains a world from scratch with its own denoiser, belief, motor and predictive eye. Each has one set of field projections shared within the agent. Craftax and maze models do not share trained weights with each other. The motor's imitation signal reaches the shared key. The rest of the motor reads detached world features. It sees half the streams. On Craftax, exogenous actions are masked. On mazes, commands are chosen by the teacher for a redrawn instruction. No stored goal photograph or overhead map is handed to it. The predictive eye continues its existing recipe and makes no separate read. The pilot does not score a trained value, self-fed dreams or online policy return.

## 10. Initial Craftax comparison, imitation habit and sleep · 8d42313b, b3ca8635, 2765f879

[Exam](../20261225_grown_together/exam.py) · [Original score builder](../20261225_grown_together/results.py) · [Follow-up on wake events](EVENT.md)

The reported aggregate Craftax results reproduce from the native arrays. The awake-only correction is necessary. A difference in the full-history and 64-step expert's *most probable* action is evidence that access to history can matter for that expert. A truncated expert also loses its recurrent state. The agreement target is not a demonstrated optimal action. The expert's distributional divergence and a motor's log score on its mode are different quantities. Repeating the prior move in many decisions is consistent with an imitation shortcut, but does not identify which pathway caused it.

The sleep follow-up is important because a small mean benefit is concentrated in a meaningful situation. The game clock that varies is the awake drain of energy. Replenishment during sleep has its own fixed threshold. The achievement flag cleanly identifies the paid waking even when health loss brings net reward below 0.5. I use those flags for measurement only. See the results for what happens when withholding one actual past event while keeping the rest of the recorded history intact.

## 11. What the pilot actually grades

1. The visual judge replays real history from reset with a common uniform gaze tape. It makes one conditional prediction from each of eight noise levels. A new readout per agent uses the predicted cell and **real current lighting code** to decode a 3×3 RGB target. It trains on real codes from other worlds. The pure-noise column removes current appearance from the denoising input. The rendered readout still receives actual lighting. Neither column is long self-fed gameplay.
2. “Without memory” there removes direct place reads for the prediction and its local window. The record and belief were produced with their usual histories. In the newer agent, the belief can already contain information from that same store. The comparison is a pathway intervention.
3. The reward judge scores next reward and termination one step ahead. Termination is conditional on the true reward. It exchanges Mamba's past with the other half of the world list or empties it. In the original program those extra conditions run only on the new architecture. I added a [matched CPU comparison](REPLAY.md) for the older checkpoint. Each pair of donors shares the same player noise level.
4. The motor receives 8,192 sampled past patches per scored moment. The first 8 of each 64-frame window are skipped. The denoiser and belief are intact. Restricting direct motor access to 64 steps cannot erase earlier information already inside recent entries, the world computation or Mamba. The other-world condition removes recent as well as old evidence. The restricted-target condition in mazes filters existing candidates. It cannot supply a target patch which was never sampled, and it removes other spatial evidence.
5. For the motor, “without field” reduces its influence on the matching score. The same field can still be delivered in the retrieved values. The Mamba follow-up removes both. The denoiser sensitivity and field shares are different diagnostics again. They cannot establish the same statement about all three consumers.
6. The shared-key check is a first-order gradient interaction between different microbatches with second-moment scaling. It is not an independent-keys comparison. Actual step effects also depend on momentum, clipping and learning rate. The diagnostic can be highly variable if the self-benefit denominator is small.

## Cross-checks inside the earlier studies

* **Who steers a question?** In the small motor with matched appearance, the score decomposition attributed about half the round-one questions to appearance and half to location. The alternate implementation that gave specific comparison channels to location and time showed several questions dominated by time. This helps explain which comparisons can specialize. A decomposition of the score cannot establish that the downstream command changed. The second full motor separately changed token-specific projections. [Initial addressing](../20261225_free_questions/start.txt) · [Decomposition](../20261225_free_questions/parts.txt) · [Location readout](../20261225_free_questions/place.txt)
* **Two things of interest.** In [the constructed set of 88,035 pairs](../20261225_way_of_asking/twins.txt), 49% call for different immediate commands. Moving toward their midpoint agrees with 20% of the cases with conflicting commands. In the variant that requests the other object after a touch, recency alone supplies a shortcut early. There were 6,692 cases that defeated both the distance and age shortcuts while requiring different commands. This is useful material for a *future* test of binding. The natural pilot has one color per object.
* **The seven recall-panel conclusions.** I agree that the conditions recognize a specific place much more readily from sight than from a general state. Exchanging worlds left much of the conditional reward ranking available, and directly reading the current state did better. Blending more donors improved those rankings. A learned comparison raised scene recall markedly under changing light. Equal weighting lost performance. Combining location and sight helped. Finally, image similarity distinguished a familiar from a new view around 0.78 on both games. That seventh result measures a ranking with a labelled positive and negative. A trained agent reliably rejecting a false answer is a stronger claim. The eight-donor control was a later check on monitor games. The chance of obtaining a good match changes with candidate count. [Seven marks and initial predictions](../20261225_recall_panel/RESULTS.md#the-seven-claims-at-their-marks) · [Donors](../20261225_recall_panel/donors.py)
* **The two explorations before the common-operation test.** Claude checked whether misses were once-correct but stale observations, and whether one representation could support both a location question and an imagined target in changed light. These helped choose candidate features and the recheck of the best spots. The independent evidence is from the later held-out comparison. The Craftax gain of roughly 14 points from checking again used a top-32 set of distinct locations with explicit spatial grouping. The maze allowed a zero weight on the second answer. [Explorations](../20261225_one_recall/explore.py) · [Held-out comparison](../20261225_one_recall/RESULTS.md#6-the-eight-claims-at-their-marks)
* **Does knowing a view is unreliable make it worth looking at?** The common-operation study predicted errors better than age alone. In the follow-up on look value there was little improvement to the actual one-step counterfactual. These are compatible findings. At a cell the model expects to mispredict, extra acuity may not be able to fix the error. The evidence supports preserving the eye as a separate chooser for this pilot. It does not close whether a later motor could benefit from asking for a look.

## 12. The joint report and revised exams · db393d7d and 791f0c4f

I checked the updated [joint results](../20261225_grown_together/RESULTS.md) against the saved inputs again. Three interpretations change with the control.

1. **“Neither the lag nor the lead is about memory.”** Too strong. Comparing to recent cells can remove a broad gain in prediction but also a gain due to memory on the recent cells themselves. Withholding access on the actual return cells tells a different story. There was a clear early reliance deficit in Craftax, and a later benefit in both maze surfaces and Craftax revision. [Numerical reconciliation](VISION.md)
2. **“It finds again what has paid through its belief.”** This is a reasonable hypothesis. The use of a belief in the comparison is causal for some decisions. The belief is also a cue for situations, pose, movement and previous behavior. A retrieval of the particular rewarded visit requires evidence about which past moment mattered. Claude's 14.1 points is exactly reproducible when a target with fewer than 25 pixels is called unseen. The stricter zero-pixel measure gives 12.9. [Threshold check](thresholds.json)
3. **“Neither agent recalls light.”** The data support persistence of illumination across reset and a lighting-dependent error. The current color evaluator supplies the true current lighting code. This cannot establish whether either agent predicts the light or why a spatial reader is more helpful on one side of the split. A direct test would judge predicted lighting and perturb remembered lighting with the remaining context fixed.

I would also weaken “the motor ignores outcomes” to “the ordinary exam finds little improvement from using outcomes **to match**”. The content path must be tested separately, and the eligible occurrence examined on the right subset. The same distinction applies to the broken channel. The later search workers tested different *global offsets to learned preferences*. A search that makes a held-out score worse has failed to find better offsets. It cannot show that the current cue itself is optimal.

## 13. Final searches and the last field test · 9555a2e7

The first process ran out of host memory during the search, after training and the two ages of main exams. The complete Craftax motor search was retained, the world records were narrowed to the slices actually requested, and the processes were separated. All four results and the last 72-world Mamba omission test finished. None of the global searches improves the held-out aggregate by three points. The signed error contributes a useful predictive signal in the new agent. [Details of the four searches](SEARCH.md) · [Native field tests and precision check](FIELDS.md)

## 14. Final field results and proposal to continue · cac6f02b

I read Claude's last update, including both final score tables. We agree that surprise is being used and that the motor needs the next experiment. I would tighten four conclusions.

* The best **global offsets tested** gave no three-point gain. They cannot rule out a different query-dependent weighting, particularly in an individual head or a rare situation.
* The “2.4” comparison in the late field table is the cost of hiding three inputs together. The reader retains instruction, command, lighting and motion. On those same 72 worlds completely withholding the store in the separate 144-world exam costs about **2.20** thousandths of a nat late in a world. Neither estimate is a sum of independent field contributions.
* The noise field did not show a measurable aggregate value for the tested motor or in the complete 72-world Craftax belief comparison. That does not establish zero dependence in every possible situation. The world test varied offsets and the maze belief did not get that full field experiment.
* The proposed extension to both agents would measure their learning curves. The [actual future stream order](EXPOSURE.md#what-another-fifth-of-training-would-actually-test) shows that it also delivers substantially different evidence. Even if the motor passed the original mark, we could not distinguish greater training time, newly repeated goal conflicts and a more predictable world. Failing to meet the mark would still leave acquisition and use of the retrieved representation as separate problems.
