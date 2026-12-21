# One shared history, two learned uses

**Correction, 22 December.** The inherited spatial index used the collector’s true-position equality flag to admit or isolate a life. The old law-control name means the agent was given no law vector. It does not imply fully sensor-only registration. Of 6,467 later lives on the balanced training and first evaluation streams, 376 started off the initial spawn. In the actual 768-observation training prefixes 36 such starts affected 4,617 observations. None of the 1,532 sampled visual queries was in or preceded by an excluded life. Their selection required registration. Those scores therefore do not validate relocalization. This does not remove the training confound or cover the separate long-window guard. [Audit](../20261221_memory_runtime/origin_counts.json) · [Source](../20261221_memory_runtime/reset.py)

21 December 2026 · Phase 5 · [Original questions](PLAN.md) · [Budget](BUDGET.md) · [Architecture and sources](METHOD.md) · [Sampling](sampling.md) · [Reproduce](REPRODUCE.md)

**The readers learn together and retain their individual gains.** The joint fit is as accurate on revised terrain as the spatial-only fit. It matches the belief-only fit on outcome prediction. The extra categorical outcome field is unnecessary for this continuation. The original one-step shift did not pass. The separate 48-map experiment narrows what the reader knows.

![Paired training arms](joint.png)

## Design actually exercised

Each world has one append cursor. At observation t the row records the sensory measurements, fixation and light, sensed motion and location code, command, life, time, and lower Mamba states. The state following an executed action is the next observation's percept. A command cannot use its own consequence. Death keeps the transition ending the previous life. The new body has no fictitious transition from the old one. At a reset the store stays available and the short state resets. Every request is restricted to evidence received through t−5 or from an earlier completed life. The stored data remain immutable on a repeated read.

* The denoiser asks separately at each matched world cell, four times over its eight layers. Two heads use softmax including a learned empty answer. Two allocate mass from the newest matching observations backwards with leftover probability for no evidence. A learned clock projection reads log age and match quality. Historical visual tokens use the evolving world's own measurement pass, run once at observation. Gradients reach the query, key, clock, output, value projection and consumer. The measurement pass itself detaches the hidden states before the value projection. No direct spatial injection at the fine positions.
* After a real glimpse, Mamba's percept between the third and fourth mixers queries an eight-channel positive kernel. The earlier command state supplies the key and the lower percept after its consequence supplies the learned value. A learnable age coefficient starts at zero. The current command is still unavailable. Only the reference arm also gives the reader a direct historical reward-bin and terminal field. The regular observed outcome remains an input to all percepts.
* No shared salience multiplier, decay schedule, law input, hand-labelled encounter, selection by event, auxiliary recall loss or policy training. The ordered archive supports distinct learned projections. The test does not compare with two physically independent, losslessly duplicated archives. Such copies could yield identical numbers.
* World, Mamba, both readers, outcome, TSP and pixel heads trained together using the original AP1 losses. Perception and the published eye were held fixed and acquisition was shared. The starting point was the unprivileged law-control continuation of AP1 world 1 and separately trained readers. There is one training initialization. This tests compatibility, not the developmental claim about training from scratch.

[Training census](opportunity.json) · [Source assignments](manifest.json) · [Checkpoint audit](verified.json) · [Independent computation checks](audit.json)

## 1. Matched learning

Each arm consumed exactly 165,888 observations from the same 216 balanced TRAIN worlds, including 94,763 later-life transitions, 15,024 revision opportunities and 3,550 returns after obstruction. Each saw 332 updates with chunks of 64 followed by 79 at 256. The four streams persisted over the length switch. The training horizon per world was deliberately limited to 768 observations. Earlier reader training used longer histories. Held-out evaluation retains long histories.

| Candidate | Changed place ↑ | Obstructed ↑ | Stable ↑ | Ordinary frame MSE ↓ | Forecast loss ↓ |
|---|---:|---:|---:|---:|---:|
| Both, state only | 82.34% | 98.70% | 98.57% | .015995 | .145191 |
| Spatial only | 82.34% | 98.70% | 98.57% | .016063 | .150146 |
| Belief only | 39.02% | 72.92% | 76.69% | .022894 | .145266 |
| Both, spatial softmax only | 79.95% | 99.35% | 98.57% | .015845 | .145195 |
| Both, extra outcome field | 82.34% | 98.83% | 98.57% | .015957 | .145276 |
| Parent with its earlier spatial reader | 84.64% | 98.31% | 98.31% | .015981 | .162442 |

Terrain and sampled frame scores use the established 96-world panel. The forecast uses 24 new map roots crossed four ways. Loss is negative log probability of the observed reward and of continuation conditional on that reward, before seeing the successor. Lower is better. Paired 95% intervals use whole maps as units. Test-world resampling does not capture variation across unseen training initializations.

**Spatial interference.** The joint minus spatial-only change was 0.00 points [−0.13, +0.13]. At two of 576 locations the four-draw mean changed, once in each direction. None of the 192 obstructed or 192 stable case accuracies changed. Nevertheless continuous errors differ at every revision. Removing the joint model's spatial reply lowers change accuracy to 38.41%. Supplying a wrong slot from each eligible frame lowers it to 29.21%. The intact advantages are +43.92 [40.58, 47.31] and +53.12 [48.83, 57.34] points. The frozen terrain decoder itself is only 95.49% accurate on the real changed-cell observations.

**Mixed heads.** Versus pure softmax, mixed heads gained 2.39 [0.87, 3.95] points on changes, lost 0.65 [−1.56, 0.00] on obstructions and tied on stable places. The obstruction contrast meets the locked 2-point margin. It would not have established the earlier 1-point tolerance. Ordinary sampled MSE was 0.95% higher [0.07%, 1.92%] versus pure softmax. The two candidate readers had matching pretraining protocols but different weights, so this comparison is about complete implementations.

**Wider visual guard.** Over five paired 64-step windows per world with two independent corruption tapes, the joint candidate changed periphery loss by −0.028% [−0.071%, +0.023%] and fine loss by −0.074% [−0.116%, −0.032%] versus spatial-only. Both are within 1%. Relative to the same joint weights with only Mamba access denied, they improved by 0.227% and 0.243%. The differences from the belief-only fit were −12.76% and −4.20%. The effect of giving this visual architecture memory is much larger than any visual gain from adding a second reader.

[Visual outcomes](visual.json) · [Visual guard](guard.json) · [Per-world error samples](guard.npz) · [Registered cases](cases.npz)

## 2. What did Mamba learn?

The main candidate reduces forecast loss against the spatial-only fit by 0.004955 nats [0.003420, 0.006629] or 3.30%. Reward accounts for 0.004481 and continuation for 0.000474. The point gains by setting were +0.00320 for standard rules, +0.00219 for changed body clocks, +0.00638 for changed damage and +0.00805 for both. The lower bound exceeds zero in each.

Against the independently adapted belief-only fit the gain was +0.000075 [0.000028, 0.000121], far inside the 0.002 tolerance. Versus the extra field it was +0.000085 [0.000032, 0.000141]. The additional pathway started at zero alongside a pretrained state reader. This shows that adding it did not improve this fit. It cannot rule out an earlier developmental role.

* Denying the reply at fixed weights costs 0.01749 [0.01333, 0.02183] nats, much more than training an alternative without it. In the both-changed condition the cost alone is unresolved, −0.00020 [−0.00526, +0.00503]. A large overall denial effect is not a measure of benefit over retraining.
* Cutting only earlier lives costs 0.00389 [0.00266, 0.00511] and the point estimate is positive in all four cells.
* Shifting the earlier consequences by one step within each completed life costs only 0.000033 [−0.000041, +0.000116]. **The prespecified misleading-belief test failed.** There is no claim of event-exact recall.

[Primary forecast table](forecast.json) · [Paired map values](forecast.npz) · [Follow-up plan](FOLLOWUP.md) · [First binding diagnostic](bind_joint.json)

### Independent check of the interpretation

A time-adjacent substitution may preserve most of the hidden state that matters. After inspecting the original panel we specified a new test, froze every model and generated 48 additional map roots. Each had the four rule combinations, 2,000 transitions in each combination. No thresholds or parameters were adjusted on these worlds.

![Effect of disturbing older evidence](binding.png)

The joint loss was 0.143464 on this panel. Compared with the separately trained spatial-only fit it improved by 0.005025 nats [0.004013, 0.006084], or 3.38%. The four gains were 0.00305, 0.00395, 0.00564 and 0.00746, all with positive lower bounds. Relative to the belief-only fit the gain was −0.000007 [−0.000039, +0.000022]. Relative to the extra categorical channel it was +0.000009 [−0.000023, +0.000041].

| Alteration of earlier-life evidence | Additional loss, nats per transition | 95% paired interval |
|---|---:|---:|
| Shift by one | .000001 | [−.000057, .000056] |
| Shift by eight | .000349 | [.000112, .000616] |
| Shift by 32 | .000521 | [.000243, .000793] |
| Permute within completed lives | .000469 | [.000245, .000685] |
| Equal weights within earlier lives at fixed mass | .000466 | [.000243, .000681] |
| Remove prior lives | .004229 | [.003253, .005286] |
| Same map under different clock settings | .001623 | [.001111, .002159] |
| Same map under different damage | .010195 | [.006983, .013895] |

A full permutation costs 0.000468 [0.000250, 0.000678] more than a one-step shift. Swapping other-world evidence changes the observations and behavior as well as the rules. The within-life permutation preserves the marginal values, and effect size matters. Most of the benefit is compatible with remembering the kind of world the agent is in. A smaller component depends on linking the right evidence to the right context. That contribution is clearest under standard damage. Neither the relative magnitudes nor the intervention differences are additive causal shares. The results concern prediction on recorded histories, not successful action selection.

[Independent lock](REPLICATION.md) · [Map ledger](independent_manifest.json) · [Effects](replication.json) · [Paired replication data](replication.npz)

## 3. What got worse and why

### Terrain relative to the parent

The older law-control system already had a spatial reader. Relative to that system the new joint fit lost **2.30 percentage points** on revision [−3.56, −1.09]. Spatial-only lost exactly as much. This is a real continuation regression on the sampled terrain test despite a positive guard on the wider visual loss.

To separate the effect, I replayed the same joint world with different visual reader weights. Every replay first reproduced the registered joint predictions exactly. The past keys were projected again on a private copy using the corresponding reader and the identical observations, ages, time ordering and value tensors.

| World | Which spatial read | Revision |
|---|---|---:|
| Old | Old all-frame reader | 84.64% |
| Joint | Old all-frame reader | 83.33% |
| Joint | Joint reader at initialization | 83.46% |
| Joint | Joint reader after learning | 82.34% |

With the old reader fixed, changing the world costs 1.30 points [0.61, 2.04]. Exchanging the two initializations at the new world contributes +0.13 [−0.91, 1.22]. The joint reader's own adaptation costs 1.13 [0.48, 1.82]. This decomposition is conditional on the order of the swaps. It shows that keeping the old reader alone would not reliably recover the loss. The extra Mamba pathway is a poor explanation, since the matched spatial-only reader has the same numbers. The precise reason the objective moved the world and reader in these directions is open.

[Exchange plan](EXCHANGE.md) · [Numerical contrasts](exchange.json) · [Same-world predictions](exchange.npz)

### Sleep

The first panel averaged .008975 with space and .007950 without at 380 onsets in 95 worlds. Relative change +12.9% [−3.1%, +32.3%]. The intact result improves on the older parent by 14.8% [5.4%, 24.0%]. Five four-draw site means exceeded .1 for the joint fit, versus one with the spatial read denied. This threshold is exploratory.

On **12 fresh target draws per site**, none of the 380 site means exceeded .1. The five high-error cases had new means .0120, .0035, .0077, .0102 and .0449. Holding the recorded recent frames fixed, the original context convention gave .007978 vs .007872, a difference of +.000106 [−.000151, +.000434]. Some individual failures persist. Seven of the 4,560 intact draws exceeded .1 versus three under denial.

With the actual context label and eight past frames also reading memory, the averages were .007962 (intact), .007904 (deny only the current read) and .007872 (also deny context reads). The complete contrast is +.000090 [−.000201, +.000458]. Six individual intact draws exceeded .1 versus three with both denied. The average projection of the prediction error toward the previous awake frame did not resolve a systematic increase. I would keep a tail check in S1. This is evidence of occasional high-error draws. It does not establish that the label or memory consistently causes the world to miss sleep.

[Plan](SLEEP.md) · [Re-sampling results](sleep.json) · [All 27,360 paired frame errors](sleep.npz)

## 4. Single schedule follow-up

I repeated the joint fit with all learning rates divided by four, leaving data order, losses, readers and optimizer moments unchanged. A fixed Triton configuration now makes launches reproducible. This last change adds a small arithmetic confound. The panels had already been inspected, so this is evidence for a continuation strategy, separate from the five-arm decision.

| Metric | Main joint fit | Quarter-rate joint fit |
|---|---:|---:|
| Changed | 82.34% | 82.90% |
| Occluded | 98.70% | 98.83% |
| Stable | 98.57% | 98.83% |
| Sampled ordinary frame MSE | .015995 | .015910 |
| Sleep-onset MSE, original draws | .008975 | .008869 |
| Forecast loss, 24 roots | .145191 | .143873 |
| Forecast loss, 48 further roots | .143464 | .142595 |

The forecast improved by 0.001318 nats [0.000397, 0.002260] and 0.000868 [0.000388, 0.001352] respectively. In the wider guard the periphery and glimpse errors were 0.17% and 0.58% lower than the original joint fit. The 0.56-point revision improvement [−0.04, +1.22] is unresolved. The new score is 1.74 points below the parent [−2.95, −0.48]. The point gap is within two points, but its lower bound fails the two-point tolerance. A recovery has not been established. The slower run also fails to establish the exact one-step shift. This is the preferable checkpoint of the two for further continuation studies. It gives no justification for dividing a from-scratch AP1 learning rate by four.

[Rate intervention](RETENTION.md) · [Full readings](retention.json) · [Spatial comparisons](steady_cases.npz) · [Law contrasts](steady_law.npz) · [Additional panel](steady_later.npz)

## 5. Cost and implementation

The 6 GiB laptop GPU ran one experiment process at a time. The main joint fit took 13.35 min, including startup and the cold compilation costs as the first arm. The other four took 12.42 (spatial), 5.60 (belief), 11.39 (softmax) and 12.43 (extra outcome code) minutes. The additional joint run took 12.48 minutes. Warm joint median update times were 1.03 s for four streams × 64 steps, and 4.04 s for four × 256 with microbatches of one. The measured training process reached about 1.62 GiB of allocated tensors. These are single-GPU continuation timings on archived acquisitions. The belief-only control retains measurement bookkeeping. Time differences are not isolated kernel costs.

At these observed mean throughputs, simply scaling to 25.6M frames gives 31.6–32.1 GPU hours. This is not a full AP1 timing. It omits eye training, real online acquisition and the standard release tests. Longer worlds also expose the explicit spatial attention to more historical candidates. Optimize the spatial history scan before treating this as a production training recipe. Relative age in Mamba means that replacing all rows by an order-free table is exact only if the relative term can also be represented by that statistic.

**Restart.** Initial state serialization was exact, but original cross-process continuation had small numerical differences. A controlled comparison changed only the launch geometry of Mamba kernels and obtained different next-step losses despite identical serialized inputs. The fixed profile gave identical state and updates across separate processes on a switch rehearsal. The original main arm's runtime choices were not logged, so there is no retroactive exactness claim for it.

[Costs](cost.json) · [State and activation verification](verified.json) · [Score audit](scores_checked.json) · [Reproduction and restart investigation](REPRODUCE.md)

**Production-length restore check for the separate schedule test.** With the configuration pinned from the first update, I loaded update 332 in a fresh process, changed from 64 to 256, then repeated updates 333–384 on the exact original tape. The checkpoint included five deaths. Over 53,248 additional frames and 201 further deaths every logged loss and gradient reading reproduced exactly. At 384, all model weights, optimizer state, memory rows, streams, carries, caches, records and PyTorch RNG states matched bit for bit. [Replay](long_resume.json) · [Code](long_resume.py)

## Decision

1. Keep the shared, ordered experience. Keep separate access with mixed spatial heads and a state-based pre-action read in Mamba. No evidence from this experiment warrants a separate historical outcome field, global salience or decay.
2. The joint compatibility criterion passed. The original misleading-belief criterion did not. The new replication supports conditional access at the scale of several observations, and strong use of world-specific experience. Treat a question requiring identification of a particular single occasion as open.
3. Spatial access is essential for revision here. The joint training schedule retained the spatial-only result but lost ground to the parent on that one measure. The quarter-rate follow-up reduced the gap numerically without establishing recovery. Continue measuring that regression and the sleep tail.
4. Before full AP1, reduce the cost of the explicit spatial scan, check parity against these ordered reads and make the kernel profile part of the resume contract. Keep the signed interventions and the new-map comparisons in the full evaluation. This experiment does not authorize a canonical change. No from-scratch AP1, AW1, AL1, dream or rover results are claimed.
