# One shared history, two learned uses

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
