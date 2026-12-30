# What Saccade learned about space

**Memory Maze · 30 December 2026 · Paused for discussion**

**We measured how well a system can use supplied geometric evidence. We have not established whether spatial understanding emerges from Saccade's native percepts, movement and memories under the right objectives.** The two systems that grew from scratch also received that extra evidence. The native-input learning question remains open.

[Input audit and source path](NATIVE.md) · [Measurements on the finished AP1.6](STATE.md) · [Matched training from scratch](FROM_SCRATCH.md) · [Last four-way comparison](BRIDGE.md) · [Research](READING.md) · [Reproduction](REPRODUCE.md)

## The distinction that matters

An older image can be useful in three ways. It can help tell where I am now. It can help place a previous observation of an object relative to me. It can change how far apart I believe **two other places** were, even after both disappear. Turning or translating my entire estimate can solve some of the first two questions while keeping every pairwise distance fixed. The last test deliberately removes that ambiguity.

| Question | What the evidence supports |
|---|---|
| What does the finished AP1.6 already contain? | A usable trace of recent movement in its internal matrices. No reliable demonstration of the correct binding of particular old objects to places in the tested neural readouts. |
| Can six ordinary Mamba mixers integrate spatial evidence over time? | Yes, in a controlled setting where they receive geometric comparisons and concentrate on displacement. The live history matters. |
| Did that emerge through the direct readout in the shared world? | No useful correction in the main shared runs, including early training from scratch. They learned the level of sensor impairment much more readily than the direction of an individual error. |
| Does the small update do something useful beyond initialization? | Yes. Updating the discrepancy relative to the current estimate did more than simply summing reports, even after retraining from identical weights. It supplies a way of associating an error with the dates it concerns. |
| Has the system shown reliable improvement in the distance between two already hidden places? | No. The active estimate is consistently better than the original records, but most of the gain is present by disappearance. Neither independent set established the additional improvement required by the decision rule. |
| Did the network learn to discover geometric correspondences? | This experiment did not ask it to. Candidate selection, coordinate transforms and signed surface comparisons were provided. No native-only learner was trained here. |

## Where we departed from the proposed architecture

The code takes measured steps and the RGB and range history, chooses up to two earlier cameras from a locally integrated trajectory, transforms their points, and constructs directional agreement statistics. A second comparison with the immediately preceding image enters through the body stream. These calculations are available at inference. They are causal and imperfect. They solve a piece of the problem the original idea intended the agent to learn. The experiment also provides the correct relative movement as a **training** target for an artificially impaired instrument. That is a separate decision.

The spatial projection expresses planar corrections to an already integrated path with a fixed time code. Reversibility and composition of these differences at any one instant are built in. The movement, image and outcome losses do not by themselves show how the comparisons or reference frame were acquired. "Direct" below means the correction is expressed from the general belief without a separate persistent correction matrix. It does not imply native inputs. [Full before-and-after path](NATIVE.md)

## 1. What was already in AP1.6?

The unmodified, 25.6-million-frame parent is useful for this question. The added message was silent in that replay. Earlier training already used accurate camera geometry for spatial access. For the movement probes I stopped after a percept before the outgoing command and decoded 98,304 internal coefficients on the same dates as the public output. No reader trained Saccade.

- On severe motion errors, displacement 16 steps back could be decoded at 1.31 m mean error, against 3.16 m when neural history and general recall were reset. At 64 steps these numbers were 9.15 and 10.42 m. At 256 the benefit was unresolved.
- Freshly drawn mixer weights, with the trained sensory system retained, gave 1.02 and 8.24 m at the two shorter lags. Generic recurrent activity already carries useful traces. The trained state did not demonstrate a better map on this diagnostic. [Private, public, fresh and exchanged readings](STATE.md)
- In matched archived renders, two hidden objects traded colors while movement, requests and recent images stayed fixed. Across 1,381 questions in 83 probe walks, the diagnostic scored 50.1% on the private state one history at a time. Even a privileged comparison of both histories scored only 52.4% [47.1,57.5]. The fitted reader was rarely able to reverse its assignment. This is a negative result for that readout, not proof that no nonlinear code exists. [Object binding](BINDING.md)

## 2. Giving Mamba a fair chance

On the isolated displacement task the standard six mixers reduced 256-step error from 44.9 to 35.5 cm under mild drift and from 132.6 to 116.9 cm under severe drift. Resetting them on every observation cost 10.6 and 15.1 cm. Training with only 64-step credit still learned both corrections. With the shorter one-pass budget the two starts saved 13.0 and 13.8 cm under severe drift, though both missed the clean-sensor guard. This excludes a blanket claim that Mamba cannot integrate the supplied evidence. It does not establish emergence from images.

![Use of a given movement discrepancy and later retention of an old distance, geometry alone](movement-and-distance.png)

For the right-hand comparison, a positive value requires beating the estimate held from the moment both objects disappeared. Holding the axes relative to the beginning of the walk reduced deterioration. Asking for some of the same displacement labels later made a small contribution from later evidence detectable. Neither means that the state reliably revised the distance. Their conjunction improved over the comparator by 1.49 cm on severe drift, but its own change after disappearance was only +0.48 [−0.77,+1.64] cm of error saved.

[Input and training horizon](CHANNEL.md) · [One-pass check](DOSE.md) · [Reference frames](AXES.md) · [Retimed teaching](LATER.md) · [Combination](TOGETHER.md)

## 3. The actual shared world

Mean error in cm at a 256-step lag. The last column is the percentage of 9,944 earlier surface reports placed in the correct camera patch on clean movement. Every trained row uses the extra geometric comparisons. The three short restarts differ from one another at fixed exposure, optimizer and input. The two longer runs change the development of the entire world. The structured path also receives individual proposed measurements and their dates more directly.

| Training condition | Mild error ↓ | Severe error ↓ | Clean placement ↑ |
|---|---:|---:|---:|
| Unchanged sensor reports | 44.92 | 132.59 | 99.95% |
| Trained belief reopened, 1,800 updates | 48.39 | 133.46 | 69.81% |
| Fresh belief in a mature world, 1,800 | 46.40 | 133.06 | 78.26% |
| Same with twice the recurrent state, 1,800 | 47.79 | 133.60 | 66.54% |
| Entirely fresh world, direct, 1,800 | 45.21 | 132.65 | 83.23% |
| Entirely fresh world, structured, 1,800 | 32.67 | 109.48 | 97.01% |
| Entirely fresh world, direct, 7,200 | 45.53 | 132.69 | 88.46% |
| Entirely fresh world, structured, 7,200 | 30.75 | 106.29 | 98.82% |

These are **early** learning comparisons. The long pair used 960 training walks, three instruments, 2,764,800 exposures each, 10.8% of AP1.6's frame budget. All ordinary world components trained from scratch with the gaze sequence fixed. No claim about convergence, policy benefit or a replacement model follows. The two final position readouts also went into one common frozen AP1.6 visual system, with identical uncertainty. The structured corrections reduced returning-view error by 7.01% [4.84,9.23] under mild drift and 6.82% [4.65,9.07] under severe drift. The direct shifts had no resolved gain. Much of the total benefit of a changed memory read came from learning when to discount the evidence. See [the common-encoder test](FROM_SCRATCH.md#put-every-spatial-answer-into-the-same-visual-world).

**What the new shared state did learn.** On 1,152 paired comparisons in 96 walks, the internal-state reader in each new world ranked the more severely impaired instrument as less reliable every time. The public neural readings ranked it correctly 91.5% and 89.4% of the time. But within a walk at the same impairment, correlations of the decoded log error with actual log error were only 0.07 and 0.09 on severe drift. Even the longest-lived component in the direct world preserved about 86% of an arbitrary matrix perturbation over 256 observations without revealing a usable signed correction. This looks like sensitivity to a sensor regime, rather than a metric correction for an individual event. The exact rule generating that regime is artificial.

[Controlled restarts and doubling](RESTART.md) · [Agreement and scale](DIRECTION.md) · [Private controls](STATE.md) · [Two developmental ages](FROM_SCRATCH.md)

## 4. Did a later encounter change a relationship between hidden places?

**The structured model was already substantially better when both objects went out of sight.** On severe drift the final advantage over the originally filed reports averaged 10.31, 12.03 and 8.21 cm across the three sets of walks. The more demanding result was different. From the same instant of disappearance to the last reading for each pair and gap, improvements were 2.25 [0.46,4.01], 0.31 [−1.52,2.06] and 0.77 [−0.97,2.44] cm. Only the first resolved. The direct head changed those error averages by less than half a centimeter, without reliable improvement.

- **Realigning a line and changing its length differ.** Its directed error improved on two of the three panels with the explicit state. Most of the change in squared error on those two panels concerned orientation. The direct state had no convincing advantage. [Vector and length decomposition](LINE.md)
- **Recovery of the observer is easier.** Restoring accurate steps without giving a new pose improved observer-relative estimates by roughly 50–57 cm in both new worlds. The stronger claim about two old objects again failed to repeat. [Movement recovery and later cue removal](DEEPER.md) · [Original continuations](HIDDEN.md)
- **Mamba's contribution was small on the successful path.** Replacing the general neural contribution after disappearance, while preserving the same field at the fork, did little to the result. In the newly developed direct world, omitting the chosen later comparisons changed the final inferred line by about 1 mm. Some useful effects in the isolated task were larger. The broader estimates still did not show consistent improvement over holding. [Independent panels and neural forks](REPEAT.md)
- **The specific measurement can also be weak.** Even supplying the correct displacement at the selected later wall comparisons, with the same learned gain and temporal support in the earlier combined model, yielded about a centimeter over actual performance. Removing later geometric comparisons with earlier cameras that had seen a missing object did not explain the favorable initial result. [Information remaining](AVAILABLE.md) · [Reconsulting a view](REVISIT.md)

## 5. Why the 48-coefficient update differs

It has a persistent answer for the relevant pair of dates. It subtracts what that answer already predicts before incorporating a new discrepancy. Repeated evidence that agrees with it need not continue adding a correction. The update has a path to the specific relation under discussion. In contrast a general neural projection must learn what to keep, how to adjust it and how to reproduce that field at every step.

The effect survives controlling initialization. Starting with the same weights, exposure and training, the original update reached 30.8 cm on mild drift. Removing the subtraction gave 37.2 cm after retraining. Retaining only the newest adjustment gave 41.3 cm. The corresponding severe scores were 106.9, 117.1 and 126.2 cm. The difference is computational. These comparisons **do not** show that a dedicated update is required for a network which learns its own spatial evidence.

In the learned worlds a controlled discrepancy across a wall had a signed effect of 3.19% in the direct model immediately and 0.16% one step later. The structured model retained 7.64% after starting at 8.06%. Both had been given the directional comparison. This is a difference in use and persistence of that signal, not an emergence test for recognizing walls.

[Equal-initialization ablations](RULE.md) · [Pulse over time](PROPAGATION.md) · [Earlier controlled world fits](../20261229_spatial_learning/INITIAL.md)

## 6. The final matched question

The last comparison crossed the layer receiving the computed measurements with the gradients allowed to train the belief. It was motivated by two observations. First, with a fresh Mamba in a mature world, the added projection concentrated 99.2% of its centered variance in one direction. In the full new direct world this fell to 66.6%. Second, with the short fresh Mamba, the median magnitude of the separate movement gradient was 93% of the ordinary world gradient at the position output but about 0.1% at the sixth mixer. Repeated combined derivatives retained a directed component of this small signal. It did not simply round away. The four-way check tests the effect of changing the learning conditions. Neither of these measurements alone proves a cause.

[Sensor input](INPUT.md) · [Gradient attribution](TEACHING.md) · [Matched comparison](BRIDGE.md)

The last fit received the comparison at mixer one, and **only the relative movement loss** trained its fresh Mamba and spatial interface. All other inputs and training examples remained present. It reached 120.77 cm error under severe drift versus 132.85 cm with the same early input and the ordinary losses included. Restricting the gradients made early input more helpful, but this was expensive in other abilities. Severe-condition reward forecast loss rose from 0.00973 to 4.56577 nats. Ordinary visual error rose from 0.01176 to 0.04905. After both objects disappeared, mean separation error **grew by 2.45 [0.75,4.12] cm**. This is a demonstration of a training trade-off. It is not a deployable recovery of the intended behavior. [All four conditions](last_comparison.json) · [Exposure and prediction checks](audit_bridge.json)

## 7. Where to stop

The last arm finished all 1,800 updates, all 288 walk-and-instrument readings and the matched four-way grading. No further training, experiment or evaluation is queued. Nothing in the canonical Saccade implementation was changed. The [integrated coordinate comparison](INTEGRATION.md), [sensor reliability transfer](TRUST.md), [input initialization and loss weighting](WEIGHT.md), and [alternative ordering of the sensory inputs](PHASES.md) are paused. Their proposals or preflights do not count as trained results.

**My recommendation for the discussion is to keep the goal of one spatial belief and set the evidence boundary before deciding its implementation.** An agent may learn which memories matter, what observations correspond and how strongly a later experience should change its belief. A measurement we can compute during training need not become another input at inference. If the intended claim is about emergence, a helper that supplies signed correspondences belongs in a diagnostic reference. The same discipline applies to explicit path integration and projection at retrieval. We should decide which are allowed for the consumer and which are meant to be learned by the estimator. The strongest surviving evaluation is a question about the same hidden pair before and after a new observation. No new head, particular recurrence or loss recipe is adopted here.

This distinction is consistent with [the literature on relational memory and navigation](READING.md). It does not follow from that literature that a particular single hidden vector, a three-dimensional map or a particular hand-written rule is necessary. The role assigned to the components and the information they can use remain separate design decisions.
