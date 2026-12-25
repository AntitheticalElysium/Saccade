# The look token and a two-way gaze–motor experiment

20 December 2026 · [Design for review](DESIGN.md) · [Methods and reproducibility](METHODS.md) · [Initial comparison](LOCK.md) · [Motor experiment](MOTOR.md)

**Decision.** Retain AP1's existing attention readout at the physical boundary. The layerwise look token used all eight blocks, but neither version cleared the predictive gates. The provisional motor distribution contained information and could influence gaze. Its correct identity did not reliably improve the subsequent decision. The post-look motor update in this prototype also made decisions worse overall. Keep these as separate findings. Do not commit a body command from this prototype or make action imitation a permanent eye target.

```text
                      pre-look world → 8 sets of K and V
                          │                       │
                    provisional motor             │
                          │                       │
                   π over 17 possibilities ─→ look token
                   41.35% imitation               │
                                              one crop
                                                  │
                         corrected belief + 9 fine tokens at each layer
                                                  │
                                         motor refinement
                                         39.37% imitation
```

The two percentages are the most likely action's accuracy on 549 nonrandom ordinary demonstrations, averaged over three fits and integrated over the selected crop distribution. The downwards comparison includes multiple changes besides acuity. Below we separate those. Archive actions are externally supplied. These are decisions at common histories, not realized long-run returns.

## 1. Does reading every layer help the eye?

The control is the existing learned query over the final physical features. New state at each depth uses the block's actual rotated keys and values. No injection from a policy token goes back into the world. Direct integration adds the resulting vector to the standard pooled scene. A second version uses it only to steer which of the 49 window features get pooled. A matched eight-step reader repeatedly receives only the final layer. The same initialization, noise, samples, sparse comparisons and current predictive teacher are used within each comparison.

| Difference from matched endpoint | Direct layerwise answer | Layerwise pooling query |
|---|---:|---:|
| Visual log score | −0.000010 [−0.000126, +0.000099] | +0.000014 [−0.000105, +0.000118] |
| Joint outcome log score | −0.000368 [−0.002690, +0.001469] | −0.000704 [−0.002064, +0.000422] |
| Changed reward log score | **−0.02120** [−0.02663, −0.01608] | **−0.01206** [−0.01634, −0.00791] |
| Death log score | **−0.03569** [−0.04562, −0.02743] | **−0.02354** [−0.02988, −0.01755] |
| Zombie coverage on eligible moments | −15.09 pp | −7.77 pp |

The first two rows are the prespecified eye outcomes with 97.5% paired intervals. Others are descriptive 95% paired readings. The pooling version was a follow-up. All six comparisons across three seeds and two interfaces reduced both changed reward and death scores. The signed effects concern log likelihood, not changes in death rate. Both versions still beat uniform on the enriched events. The endpoint itself beat uniform by +0.09958 nats on changed rewards and +0.26669 on death. The older published eye has a different training history.

The direct token changes gaze substantially. Replacing its answer with a different game's answer worsens death prediction by 0.07044 nats [0.05638, 0.08576]. Replacing it by a mean answer worsens it by 0.06602. Yet the direct design trails a separately trained endpoint. The last-only capacity control also trails the endpoint by 0.03148 on death. Direct versus last-only gives −0.00421 [−0.00961, +0.00147]. Scrambling the first seven layers of the direct reader while preserving the last one did not expose a hidden gain. The extra processing and receiving interface matter. This does not show that every intermediate feature is bad or that a different task should use only the final block.

[Main paired scores](gaze.json) · [Where the response came from](source_layer.json) · [Pooling variant](pool_scores.json) · [Pooling interventions](source_pool.json)

## 2. Do intentions inform the eye?

A 317,656-parameter motor model per fit projects four 64-channel attention queries from its own 48-wide state. Only its masked imitation losses shape it. Before a crop it can discriminate some likely actions. On the ordinary demonstration subset its most likely next action was correct 41.35% of the time versus 23.68% for the masked TRAIN transition frequency given the previous action. The difference is +17.67 points [14.15, 21.31]. Its log-likelihood advantage was +0.3865 [0.3163, 0.4579]. This does not establish an external goal representation. [Proposal diagnostic](proposal.json)

For each scene the eye receives a detached distribution from a motor fit that never trained on that game. Its teacher remains equally weighted visual and outcome prediction. The real versus wrong comparison holds all parameters fixed. The real versus constant comparison retrains an equally sized network with only a mean message. DEV uses paired histories and shares the same physical evidence. Measured change in gaze distribution is total variation.

| Substitution for the real message | Mean gaze change | Visual gain from correct | Joint outcome gain from correct |
|---|---:|---:|---:|
| Different game, same layer eye | 5.98% | +0.000001 | −0.000387 |
| Mean message, same layer eye | 5.49% | +0.000004 | −0.000675 |
| Retrained constant control | 20.42% | +0.000014 | −0.001296 |
| Different game, same endpoint eye | 0.39% | −0.000002 | +0.000007 |

The intervals on all these primary scores include zero. A proxy motor judge slightly favored the integrated proposal versus the independently fitted control (+0.00111 nats). The same fitted eye against a wrong message got only +0.00029 [−0.00024, +0.00088]. The decision model trained here also fails to distinguish them. Where the eye sees only a shared history, the provisional motor distribution is another learned summary of that history. Goal relevance is not separately manipulated.

[Integrated message](feedback.json) · [Message perturbations](feedback_shifts.json) · [Endpoint message](forward.json) · [Endpoint perturbations](end_shift.json)

## 3. Does the acquired observation improve the body's decisions?

These results use the **new** provisional and post-crop motor policies. For 4,579 held-out moments, each of 49 real crops had its own corrected Mamba belief and sharp evidence at each layer. On average, different crops could change the top action on 61.9% of ordinary states. Two uniform crops gave different top actions 22.4% of the time. A single chosen crop plus the post update changed the pre-look top action 26.0% of the time. These are sensitivity measures.

| Intervention | Δ demonstration log likelihood | Δ expected immediate reward |
|---|---:|---:|
| Post-look versus provisional under the motor-informed eye | **−0.03276** [−0.05831, −0.00712] | **−0.004874** [−0.006749, −0.003113] |
| Same refinement at the recorded location versus provisional | −0.02603 [−0.05555, +0.00323] | −0.004953 [−0.007221, −0.002778] |
| Correct versus wrong motor proposal at the eye | +0.000199 [−0.001111, +0.001570] | +0.000031 [−0.000036, +0.000097] |
| Correct versus retrained constant proposal | +0.000550 [−0.003319, +0.004386] | +0.000122 [−0.000042, +0.000301] |
| Motor-informed versus uniform gaze, same post controller | +0.001305 [−0.005113, +0.008266] | −0.000083 [−0.000319, +0.000149] |
| Endpoint message versus matched constant endpoint | +0.000079 [−0.000106, +0.000267] | −0.000003 [−0.000018, +0.000012] |

Top-action accuracy fell by 1.98 points [−3.44, −0.53]. The body's expected immediate reward went from 0.06548 to 0.06060. All three fits declined on both imitation log score and one-step reward. The proposed two-pass controller is unsuitable for adoption on this evidence.

One contrast could have been misleading. The motor-informed eye beats the standard endpoint on one-step reward by 0.000582 in the new body. The layerwise eye with **no motor message** already beats that endpoint by 0.000511. Correctly pairing the message did not give a reliable improvement. There is no causal case for the added link.

### Acuity, computation and calibration

* On all 1,009 ordinary moments, restoring sharp detail at the **same** location changed the top action on 10.89% of draws, mean action TV 5.22%. The sharp branch under the motor-informed eye improved expected immediate reward versus the blurred branch by +0.000462 [0.000131, 0.000792] but the third fit was slightly negative. On imitation it gave −0.00643 [−0.01413, +0.00224]. It is possible to react to and benefit from detail on some measures while the overall update is harmful.
* A recovery check fitted only on out-of-fold TRAIN predictions allowed the two forecasts to be rescaled and combined. The post forecast received nonzero weight in all three models. Combining log scores helped imitation by +0.00381 [−0.00463, +0.01222] over a calibrated provisional forecast and still lost 0.000713 [−0.001352, −0.000127] reward. A convex probability mixture was inconclusive for imitation and worse than the original proposal for expected reward. Calibration alone did not fix the comparison.
* This cannot distinguish a suboptimal refinement parameterization, limited motor data, frozen-world features and the limited extra information of current acuity. There was no independently trained full AW1 post-only control. The strongest comparison for intention is the same fitted policy given different proposals. The strongest comparison for detail is the same location degraded in both pathways.

[Body contrasts](body.json) · [Influence](motor_influence.json) · [Acuity](detail.json) · [Calibration](calibration.json)

## Scope and reliability

The experiment used CPU only. There are 27 fitted eye heads in nine three-seed groups, and six provisional/refining motor models in three complementary pairs. This is an actual interleaved attention architecture on a frozen world, followed by paired counterfactual replay. The new models do not control their next incoming observation. The study uses the existing Classic archive, a local current-frame physical window, small side streams and an added pre-crop imitation loss. It does not test world fine-tuning, a 256-wide temporal AW1 action expert or an autonomous agent. Stronger claims require those comparisons.

The layer-interleaved implementation and replayed attention agreed to within 1e−6 on the tested trained logits. The first real crop check caught reversed final shift and scale in the local reference and was corrected before motor training. Live sample, cached and replayed checks are in [parity](parity.json), [integration](integration.json), [posterior](posterior.json), [decision replay](replayed.json) and [head and pair verification](verified.json). Numerical comparison to the historical GPU trajectory is approximate. Trained heads and local scores stay under the ignored run directory. Aggregated and paired evidence is committed alongside the code. No edits to the canonical recipe.

For the decision and the rationale for keeping the two messages in causal order see [DESIGN.md](DESIGN.md).
