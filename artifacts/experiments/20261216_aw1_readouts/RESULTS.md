# AW1 readouts on frozen AP1 world 1

**The most useful question for memory is where an action could take the body.** A learned predictor can read the existing place stores at a hypothetical future pose, before acting. An ordinary next-action imitator made very little use of a read at the current pose. This experiment separates access to the observation, giving it a purpose, and actually choosing a good action.

[Plan and amendments](PLAN.md) · [Research basis](SOURCES.md) · [Reproduction](REPRODUCE.md) · [Paired data](paired.npz) · [Audit](verified.json)

![Four controlled readout comparisons](readouts.png)

## Design boundary

```text
Real observation and previous action
          │
          ├── percept, glimpse and spatial record ──► corrected Mamba state
          │                                                  │
          └── AP1's current 7/8 context pass ◄── place read   │
                             │                               │
                             ├─────────► motor query ◄────────┘
                             │               │
                             │          proposed action
                             │               │
                             └──────► motion query
                                             │
                         probability of sensed displacement
                              │                       │
                     compare with odometry       dream sample
                                               ↙             ↘
                                       spatial RoPE       place read
```

The motor alternatives share the actual look, observed history and prior actions. A motor prediction uses the corrected state before feeding the command to Mamba. Only the forward predictor takes the proposed command. Its world representation is the **last real or generated observation's** already-computed context at 7/8 signal. No extra denoising pass, oracle next position or feedback from a prospective motor token into the current world. Real odometry remains authoritative. The prediction, when sampled in dreams, drives the next memory address and temporal spatial rotation. That does not constrain the image the denoiser draws.

All learning in this folder takes place in separate readouts. World 1, the deployed v3521 eye and the place writers stay frozen. We used CPU only and no FINAL data. The experiments share the existing 256 full-history DEV simulator roots and the earlier 192-game distributional panel. The new offscreen engine panel excludes the 256 roots. Results concern one world. Paired intervals resample games 2,000 times after averaging scores over optimizer seeds. They do not estimate uncertainty across world fits. No multiplicity correction. The motor and motion selectors see calibration games from TRAIN. The follow-ups are exploratory.

## 1. Body motion is easy to read until experience changes

The initial screen used 30,720 TRAIN transitions in 240 games, a disjoint 48 TRAIN games for calibration, and 12,288 DEV transitions in 96 other games. Every episode begins at reset. This choice gave each representation the same history, and also created the most consequential limitation of the screen. **None of those first 128 actions was in the dark.** A separate test replays every direction at 256 complete-history states, including 113 at light below 0.5, 69 of those at or below 0.2.

| Input to the predictor | Modal accuracy on 4,642 early DEV movement commands | Sampled correctness there | Modal accuracy on 1,024 simulator forks |
|---|---:|---:|---:|
| Command alone | 79.0% | 67.3% | 79.7% |
| Corrected belief plus command | 88.8% | 81.9% | 75.0% |
| Post-command belief | 89.3% | 84.0% | 66.8% |
| Post-command belief plus command | 90.4% | 83.1% | 78.9% |
| Coarse sensory vector and lighting, flat MLP | 98.3% | 97.9% | 74.9% |
| Coarse tokens and lighting, spatial query | 100% | >99.99% | 67.2% |
| World tokens and command | 100% | >99.99% | 74.8% |
| World plus corrected belief | 100% | >99.99% | 74.9% |
| Earlier adapted prior, different exposure | 99.4% | 98.9% | 96.7% |

Sampled correctness is mean probability assigned to the realized displacement. The query result on coarse tokens controls for a large part of the apparent advantage of the world representation. Plain flattening had obscured how easy the task was in daylight. The unmodified world query won TRAIN calibration by log loss over two fits. It was 99.9% accurate on bright engine forks and 22.6% in the darkest bin. It learned to predict a block in circumstances missing from training. The availability of genuine later light levels also changes the mix of game events. The next test controls exposure count and game identity.

### Matched additional experience

All heads received 3,072 more distinct observations, four passes each at 0.0003, from the same 24 additional TRAIN games. Early uses steps 0–127, later uses 128–255, mixed uses every second transition across both intervals. Supervision is the body's measured displacement on the original play, including failed commands. No block, occupancy or sleep labels. No hand masking of which movement can result from which action.

| World query | Bright, 572 commands | Dim, 452 | Both | Mean probability correct | All four directions right together |
|---|---:|---:|---:|---:|---:|
| Original | 99.9% | 43.0% | 74.8% | 75.0% | 63.5% |
| Early only | 99.9% | 41.8% | 74.3% | 74.3% | 61.7% |
| Later only | 99.2% | 99.8% | 99.5% | 99.1% | 97.9% |
| Mixed | 99.8% | 99.9% | **99.85%** | **99.54%** | **99.4%** |
| Sensory query, mixed | 98.6% | 91.6% | 95.5% | 93.9% | 86.7% |
| Earlier prior | 98.3% | 94.7% | 96.7% | 95.3% | 87.5% |

With the mixed exposure, the world query got 1,023 and 1,022 of 1,024 right. The sampled gain over the matched early exposure was 25.2 points [21.0, 29.9]. Against the historical prior it was 4.2 [3.2, 5.2] and 8.6 [5.5, 11.9] on the 208 blocks. On the 896 unchosen directions it assigned 99.5% probability to the actual outcome. Log loss improved from 0.1022 to 0.0090 nats versus the historical prior. All 146 roots with both a legal and blocked direction had an open direction ranked first by the mixed world head in both fits. That last test measures feasibility. The agent’s preference remains an open question.

### Why the early result was credible and insufficient

Changing the current action label, all later actions, frames and positions left current motor inputs unchanged. A matched batch calculation reproduced streaming context with RMS error 0.000027. Replaying each of 17 commands through the same-shaped Mamba calculation held all earlier states bit-identical and reproduced the factual command state exactly. The audit reconstructed candidate movement from the pre-action game state for grading only, checked it on 4,642 recorded movements and 1,024 actual simulator alternatives, and then graded all 49,152 early directions. Neither fitted query missed one. Giving it another game's world tokens cut accuracy to 61.8%.

The effect was localized. Where opposite moves differed in feasibility, exchanging their two representation tokens changed the answer in all 12,390 directions in both fits. Exchanging parallel neighbouring tokens changed none. Swapping when opposite moves agreed changed none. One attention head in the first fit addressed all four destinations. Attention was distributed differently in the second fit. Finite replacements on TRAIN found the same four influential slots in both fits. These are relative indices in this camera, discovered from experience. Only the evaluator knows their geometric meaning.

[Initial screen](natural_motion.json) · [Engine forks](branch_motion.json) · [First audit](audit_world_16201.json) · [Second audit](audit_world_16202.json) · [First intervention](localization_16201.json) · [Second intervention](localization_16202.json) · [Matched exposure](exposure.json) · [Paired transfer](transfer.json)

## 2. The current place read has little effect on expert imitation

Three independent fits predict all eight action labels from the single corrected pre-command state. All targets carry their own expert mask. Padded targets contribute zero. There are 5,747 valid next actions in 61 of the 96 DEV opening sequences. A total of 44,735 labels across the eight positions contribute to the multi-step score. The sensory row attends twice to the clean percept/record embedding. The two world rows replace the second stream with the actual context features with or without the current memory read. All three have 864,960 parameters. Earlier context stays identical during current-read interventions.

| Motor inputs | Next action log loss | Top choice right | All eight log loss | Log loss on 956 returns after >8 frames |
|---|---:|---:|---:|---:|
| Corrected belief alone | 1.6191 | 40.5% | 1.9165 | 1.6780 |
| Add senses and record | **1.4294** | 50.7% | **1.8503** | **1.3427** |
| Plus context trained with empty current read | 1.4248 | 51.0% | 1.8840 | 1.3643 |
| Plus intact world context | 1.4394 | 50.5% | 1.8839 | 1.3740 |
| Same intact head, withdraw current read | 1.4389 | 50.5% | 1.8838 | 1.3734 |
| Same intact head, supported reads from another game | 1.4394 | 50.5% | 1.8839 | 1.3746 |
| Direct access to store residuals instead of context | 1.5181 | 47.0% | 1.8945 | 1.4688 |

The world row minus senses was +0.0100 nats [−0.0036, +0.0236], and changed sign across fits. The two methods' next-action losses by fit were 1.360, 1.534, 1.424 and 1.448, 1.428, 1.413. Differences among fits often exceed the effect in question. The cleaner withdrawal, within the same head, moved total variation just 0.0031 and improved mean log loss by 0.00052. Direct access did create dependence. Emptying direct access raised loss by 0.0307 and foreign memory by 0.0157, yet the full direct arm performed worse than the sensory control. It also has fewer parameters. Dependence alone is not a benefit.

The full-history, mixed-exposure follow-up used 2,531 expert first targets across the same 3,072 additional examples. On the 178 held-out expert fork commands the sensory actor went from 1.7586 to 1.6241 and the world actor from 1.8097 to 1.6841. Removing current retrieval from the latter cost +0.00087 [−0.00239, +0.00373]. On 138 roots whose actions differed in immediate engine payoff, expected reward under the action probabilities was 0.0789 for sensory and 0.0628 for world, difference +0.0161 [+0.0030, +0.0311]. Emptying the same world head changed that reward by +0.00053. The cross-arm difference cannot be attributed to current place retrieval. The comparison measures a single action at selected states. Full policy returns remain untested.

[Action results](natural_motor.json) · [Engine evaluation](branch_motor.json) · [Later exposure](later_motor.json)

**Selective intervention.** Deleting only current supported memory entries at the four possible neighbouring destinations moved the action distribution about twice as much as deleting the same number of other supported cells (TV 0.00112 versus 0.00051 across 3,500 eligible choices). Next-action log loss changed by −0.000008 [−0.00018, +0.00016]. Deleting only supported cells on returns after more than eight frames changed log loss by −0.00014 [−0.00026, −0.00002] on 920 choices, a tiny improvement. The intact calculation and action logits matched the original exactly on the repeated computation. This is evidence of sensitivity with essentially no demonstrated behavioral advantage. The history and percept still contain other information about the location. [Selective intervention](specific.json)

## 3. Asking about a candidate route

### Separate availability from immediate preference

On the 5,747 ordinary expert decisions the first ring outside the screen contained at least one clear observation older than eight steps 72.8% of the time. Of the 36 ring sites, an average of 7.84 were previously seen that long ago. The four straight-ahead rays included at least two such sites for 25.1% of decisions. Recent and previously seen slots are evaluator categories only.

A stricter census over the whole demonstration data asked for exactly two clear corridors ending in previously observed places offscreen, one historically passable, one obstructed. Both sites had been out of view more than eight steps. This yielded 27,756 TRAIN and 3,542 DEV decisions, 2.0% and 2.1% of awake expert decisions. The demonstrator took one of the two immediate steps on 14,124 and 1,893 occasions respectively. It chose the formerly open route just 48.5% and 48.1% of those times.

Continuation explains the ambiguity. On the 1,009 DEV occasions where the demonstrator took one of those steps and retained control until the edge, it held the direction to the approach in 30.1% of open cases and 29.0% of blocked cases. It held the final step straight ahead in 92/482 open cases and 0/527 blocked cases. Following the same approach with an interaction on the last command occurred in 0.6% and 19.5% respectively. These observations describe actions. We cannot tell whether the demonstrator remembered the endpoint or saw it after the first step.

This motivated two separate evaluations. They reuse the same observations with the last clear sighting supplied explicitly to establish an upper comparison. The decision network sees the same current evidence, two offered commands, past eight actions and observation ages and locations in both conditions. Only the supplied historical visual content changes.

- Among 1,194 early DEV decisions across 484 games, the expert took one of the two proposed commands 742 times. The content raised binary choice accuracy by 0.9 percentage points [−1.2, +3.0]. Log loss went from 0.6455 to 0.6586. On unrestricted 17-way imitation it went from 1.4374 to 1.4508. The 3-seed averages provide no evidence of a general next-action benefit.
- On AW1's eight-action task the loss across 7,266 valid labels went from 1.7797 to 1.7781, a change of −0.0015 [−0.0057, +0.0026]. Swapping the two histories was measurably worse than supplying them correctly. Over all expert choices of an offered direction, the loss at the final offered step changed by −0.0077 [−0.017, +0.001].
- On the **retrospective** slice where the expert kept going until the approach, the final predicted command improved by −0.0352 nats [−0.0559, −0.0156] on 100 sequences in 84 games, with the same sign in all three fits. This slice depends on what happened later. It motivates a prospective test and cannot serve as a release gate.

### Can AP1's own place memory answer the question?

Yes, under these conditions. On a separately sampled subset of 256 DEV games we offered both candidate actions to the true simulator, each held for five steps on 16 paired independent tapes. The endpoint was the first offscreen position, four steps vertically or five horizontally. All first moves succeeded. The previously open side succeeded through the endpoint 95.6% of the time versus 0.56% on the blocked side. The terminal reward is included, with no reward on subsequent steps. The two rewards here are over five steps across all directions.

For the supplied-evidence upper comparison, training to **identify historical passability** from evaluator labels improved actual arrival from 65.8% with the two locations and no remembered content to 95.6% with the historical observation. This deliberately supervised diagnostic is distinct from the next experiment.

**The operational readout used only ordinary AP1 actions and odometry for learning.** It received neither terrain labels nor the outcome of any fork. For each offered sequence it integrated the modal measured TRAIN displacement per command, conditional on making progress up to the final attempt. It queried the four existing AP1 stores at that pose **before** the final movement. The read used the same learned location codes and ordinary aligned donor search. No denoising pass, past-state correction, new observation, future write or learning on a branch. The state and timestamp remained fixed throughout. In this small study each forecast saw the store values and their deviation from the empty prior.

We tried three ways to read them. One learned a command query over all 81 recalled positions directly. Another reused a spatial attention pattern from the world movement predictor, choosing the most command-selective head on TRAIN. A third identified the most influential slot by replacing every slot in turn with data from another TRAIN game. All learned progress from single real movements. The third is a mechanistic check against overinterpreting attention weights. No directional index or reachability rule was handed to the learner.

| Readout and test | Selected the historically open route | Arrived in the real game |
|---|---:|---:|
| Transferred attention at current pose | 47.9% | 45.7% |
| Same readout queried ahead | **99.2%** | **95.0%** |
| Ahead, another game's read | 43.9% | 41.9% |
| Ahead, exchange the two influential slots | 2.7% | 2.9% |
| Whole-store query learned directly, current pose | 50.0% | 48.3% |
| Same independent query, prospective | 97.7% | 93.5% |
| Finite replacement address, prospective | 98.8% | 94.8% |
| Same finite address, exchange only its two slots | 1.2% | 1.3% |
| Supplied old visual token, ordinary motion supervision | 100% | 95.6% |

The transferred-attention arrival gain versus its own current-pose control was +49.3 points [44.1, 54.5]. Five-step reward changed by +0.0056 [0.0011, 0.0098] in this narrow task. The two attention fits chose the open side 254 times each out of 256. They used different heads and different distributions of attention. The finite test isolated the same influential slot per command in both. The independent whole-store query is the cleaner candidate for wider testing because it avoids selecting an attention head or fixing the locus in transfer.

The evaluator supplied two plans, selected a contrast that demanded remote recall, and guaranteed an unobstructed approach in the visible terrain. The 95% result is **conditional on that setup**. It is neither ordinary travel success nor proof that a policy can propose sensible plans, exploit rewards, or remember unknown terrain.

[Experience census](intent.json) · [Supplied observation](remote.json) · [Action suffix](suffix.json) · [AP1 queries](prospective.json) · [Finite interventions](prospective_effect.json)

### Harder test without choosing the routes for the learner

We then used **all** 192 dream origins, including unknown terrain, with 16 fresh engine tapes per origin. Each of the four locomotor commands was repeated five times. No directional sequence was preferred by the sampling procedure. All options use the mixed world head for the initial movement. Reuse of that initial movement probability alone is a weak reference. The prospective readout instead updates the requested pose conditional on having moved successfully so far. The product of the five movement probabilities scores the probability of reaching the endpoint. Two explicitly diagnostic controls share immediate visual evidence about the whole visible part of each route. For these controls the agent's learned location codes identify which old visual tokens are still on screen. Only the part beyond current sensory support uses the comparison memory. Future frames and candidate payoffs are never supplied.

| Scorer | Five successes | Mean moves | Mean discounted reward | Mean squared probability error |
|---|---:|---:|---:|---:|
| Uniform average over actions | 28.3% | 2.31 | −0.0135 | — |
| Repeat the first movement forecast | 34.3% | 2.88 | −0.0134 | 0.344 |
| Learned whole-store query, use empty prior | 35.7% | 2.91 | −0.0172 | 0.151 |
| Same query, actual stores | 49.2% | 3.36 | −0.0214 | 0.111 |
| Same query, other games | 33.8% | 2.80 | −0.0101 | 0.217 |
| Visible evidence plus empty prior | 52.4% | 3.41 | −0.0171 | 0.121 |
| Visible evidence plus learned query | 53.2% | 3.40 | −0.0195 | 0.112 |
| Visible evidence plus finite-effect address | 54.0% | 3.42 | −0.0141 | 0.109 |
| Choose the best empirical success frequency after seeing the tapes | 64.6% | — | — | — |

The directly learned prospective query adds +13.4 points of arrival [8.4, 18.6] against its own prior, +15.9 [9.7, 22.4] on 133 games disjoint from the selected route study. The main benefit could come from recovering information already visible on screen. With that evidence shared, the paired arrival gain falls to +0.85 [−1.64, +3.45]. With the alternative finite-effect address it is +2.05 [−0.11, +4.62]. Both improve the probability estimates over all offered directions. The directly learned query improves squared error by 0.0087 [0.0023, 0.0158] with shared vision. The score here uses empirical tape frequencies, so the absolute error includes Monte Carlo noise. Picking a direction converts a better probability estimate to a better decision only on some trials.

**No positive task-return result.** In the shared-vision comparison the whole-store query actually lowered mean reward by 0.0024 [−0.0051, −0.0001] in this exploratory test. Transit and purposeful interaction are different objectives. This is why a gain on selected forks, or even a gain in passability for unselected starts, should not authorize a change to the acting policy.

[Unfiltered stress test](broad.json) · [Held-key simulator](pairs_engine.py) · [Frozen-query implementation](broad.py)

## 4. Does the new motion head improve actual dreams?

**Yes for locomotion. The return estimate remains unresolved.** The validation-selected opening-only head was bad in dreams. It finished at the recorded position in 43.8% of the 192 initial runs, versus 60.9% for the older prior. After the additional balanced real experience a second paired evaluation changed that conclusion. The same older control was replayed from the same full-life state and produced identical displacements, death flags, rewards, return predictions, camera decisions and ground scores. We repeated the mixed-exposure comparison with the second set of fitted weights and fresh post-cut random draws. Both draws used the same 192 origins.

| Exact position at 15 | Historical prior | Sensory attention, mixed | World query, mixed | World minus historical, paired 95% |
|---|---:|---:|---:|---:|
| First draw | 60.9% | 55.7% | 70.3% | +9.4 points [5.7, 13.5] |
| Second fit and draw | 59.4% | 49.5% | 66.7% | +7.3 points [2.6, 12.0] |
| Both, clustered by game | 60.2% | 52.6% | **68.5%** | **+8.3 points [4.9, 12.0]** |

These are autonomous percept, eye, recurrent state, reward and location rollouts under the recorded motor commands, with one sampled displacement for place reads and spatial rotation. No position or next observation from the game is supplied to a sampled move. The prompts were replayed from reset for 96 to 2,318 real observations. No corrective alignment on a generated frame. Each control is internally paired. Different history lengths, random draws and discounting make absolute scores from other studies inappropriate baselines.

| Over both draws | Historical prior | Mixed world readout | Paired change |
|---|---:|---:|---:|
| No departure before simulated death or step 15 | 58.3% | 68.0% | +9.6 points [6.0, 13.5] |
| At least one live departure from a fresh simulator continuation, averaged over 64 continuations | 41.6% | 32.3% | −9.3 points [−12.6, −6.4] |
| First departure with no support on any still-matching live simulator tape | 72/384 | 44/384 | −7.3 points [−10.7, −3.9] |
| Both inferred camera shifts match the sampled displacement | 98.25% | 98.21% | −0.04 points [−0.16, +0.09] |
| Screen terrain matches recorded future | 86.3% | 88.1% | +1.8 points [1.1, 2.7] |
| Absolute error of discounted expected reward sum versus 64-tape mean | 0.1923 | 0.1881 | −0.0042 [−0.0142, +0.0051] |
| At least one dreamed death | 3.1% | 3.1% | 0.0 points [−1.0, +1.0] |

Two qualifications matter. First, the game itself diverges from its recorded displacement path on 22.7% of fresh tapes. A recorded mismatch is not necessarily an error. Conversely, absence from 64 simulated alternatives cannot establish impossibility. Second, on 121 of 123 remaining first live departures both camera estimators agreed with the chosen displacement. One uses peripheral latents and the other the terrain reader. Both derive from the same generated output. Agreement measures internal consistency, not factual correctness or a guarantee that the image obeys the sample.

**Confidence caveat.** On the same earlier-prior dream observations, hold the command and history constant up to the first departure. Restrict to 2,157 directional queries across both draws with at least 32 still-matching live simulator tapes. Compare probabilities to the empirical conditional displacement frequency. The multiclass squared probability error improved from 0.0814 to 0.0675 [change −0.0242, −0.0044]. Clipped log loss (floor −28 on log probability) moved from 0.510 to 0.585 [change −0.004, +0.150]. Log loss penalizes assigning very little mass to alternatives. On the 202 first steps, where history was real, mean modal confidence was 99.85% and the engine agreed 100%. On later steps mean confidence was 99.83% versus 94.07% mean empirical agreement, only 86.37% where the simulator continuations themselves disagreed. A specific imagined scene conditions on more than the simulator frequency panel, which also averages over other possible scenes. Confidence in what can happen *within* this scene therefore cannot be used as confidence that this scene will occur. Do not use this score to weight policy advantages without a separate test.

[Initial draw](dreams.json) · [Mixed first fit](mixed_dreams.json) · [Second fit](rep_dreams.json) · [Pooled result](replication.json) · [Shared histories](trajectory_pairs.json)

## 5. Recommendation for the next build

1. **World learning.** Train a command-conditioned, spatial readout of the completed context representation on measured body motion, including blocked attempts. Start it in AW1 now. In the next from-scratch AP1 keep it learning throughout real experience, including nonexpert commands and night. This is an ownership and data recommendation. The gradient into the shared backbone was stopped in these tests, so there is no evidence here for changing the world representation with its loss. Keep that distinction explicit. Replace the empirical Classic support with a distribution over the actual sensor's motion representation when required.
2. **Awake imitation.** Keep the corrected belief, current sensory tokens including the glimpse, and record accessible to the motor query. Run its eight-way forecast at the actual decision boundary. Ordinary imitation supplies a baseline. There is no measured need for a mandatory direct current-store input. If exposing the already computed world tokens, preserve the sensory route and judge the addition against it on real returns. No action-conditioning feedback from the predictor into the world before the command is chosen.
3. **Prospective access.** Test a learned query of the existing stores for a proposed movement sequence as an optional source of consequence predictions. Keep the spatial read separate from the preference for moving, collecting, staying, interacting or retreating. The next discriminating experiment is a matched actor with and without that access and blinded wrong-memory controls on states it visits, judged by actual return and retained skills. Include a baseline that sees the whole visible route. No handcrafted coverage score or privileged planner belongs in the policy. The externally supplied two-plan study is a mechanistic test only.
4. **AL1.** Use the learned movement distribution to sample imagined motion. Retain matched real starts, fresh simulator outcomes and a real-replay control at the same compute budget. Measure hazards and return on-policy. The improvement in place trajectories cannot qualify dreaming for policy improvement on its own.

### Cost

The motion query has 421,697 parameters and uses an existing world pass. With 16 examples and one CPU thread on the Ryzen 5 5600H, median CPU times were 2.18 ms for the whole world-query batch, 0.78 ms for sensory attention and 0.61 ms for the earlier prior. The matched sensory and world motor heads each took about 3.89 ms per batch. These are isolated readout costs with inputs already present, 35 timed blocks of eight after warmup. [Timings and ranges](benchmark.json) include wall time under shared load. This does not measure the GPU training increment or the cost of future bank queries at deployment. No GPU time, canonical change, live agent training or queued follow-on experiment is required to inspect the results.
