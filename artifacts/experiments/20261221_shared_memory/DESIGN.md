# One history and several learned questions

Recommendation for review, 21 December. Applies to the [revised design through 50c2e014](../../../saccade/design/EYE_AND_MEMORY.md). No canonical edits. [Results](RESULTS.md) · [Why this matches the evidence from neuroscience](BIOLOGY.md)

**Unify what happened, when it became knowable, and which world it belongs to. Let consumers learn their own representations of relevance.** One physical sample is not necessarily a meaningful event. One experienced event can simultaneously alter recognition of a place, expectations about an action and the value of a route.

## The step

```text
previous observation and action ───────────┐
new observation, motion and outcome ───────┴─ complete the earlier association
                     │
               physical features ◄─────────── eligible place evidence
                     │
           learned eye selects a crop
                     │
     Mamba percept through mixers 1–3 ──────► learned query
                     │                          │
                     │                     eligible earlier associations
                     │                          │
                     └───────── add a learned response
                                    │
                           Mamba mixers 4–6
                                    │
                             corrected state
                                    │
                         log or choose a command
                                    │
                    process the action, record its key
                                    │
                        wait for the consequence
```

The diagram shows the logical order. A factual transition link can be completed only once its last field arrives. In the tested implementation the value for action i is the actual lower percept state at i+1. It includes sensory evidence and outcome inputs. The next action cannot be part of that value. At request t, the usual cutoff is observed evidence through t−5. All pending outcomes of a terminated life become available after the signalled reset. The latter is a choice in the existing causal contract. Do not count the reset as movement.

## Preserve these distinctions

| Preserve | Reason | A consumer can derive |
|---|---|---|
| Latent sensory measurements actually obtained, lighting, fixation, sensor identity and acquisition time | A later view can show something the old crop never covered | Place correspondence, occlusion, view-dependent appearance |
| Executed command, timing and sensed response | The same intention can produce different motion | Conditional movement, trajectories, motor habits |
| Context before a response and the learned state that followed it | A future request must distinguish what was expected from what happened | A likelihood, a discrepancy or an association |
| Time order, continuity, coordinate frame and provenance | The same physical address can change or be relocalized | A current estimate, past estimates, links across time |
| Link to subsequent evidence, preserving termination separately | A terminal transition is real and ends that body's returns | Immediate outcome, longer-horizon consequences and later credit |

These need not be duplicate tensors. With a regular clock, a pointer to the next actual observation can stand for a stored successor. At a terminal transition preserve the endpoint explicitly. The incoming reward remains the agent's real input and training target. The proposed reader omits the *extra* historical reward-bin field and learns a value from the successor representation. Keep a separate categorical version as an evaluation reference. Raw data and simulator labels stay outside the agent.

Do not store a mandatory event type, hand-picked salience, a reward-based retention rule, a guessed cause, an anonymous average as the only record, or the current action before it exists. A historical learned state may serve as one address. A recalled or imagined state never becomes an independent observation. Store encoder provenance so that later replay or a body change can be audited.

## Where I agree with the revised design

* One world history. Mamba and the denoiser work with the same observations. A sensor sample is recorded once. Each consumer can have a separate query, key and value projection.
* Use the agent's own codes. The activation immediately after a measured consequence is a viable value. Keeping explicit reward bins as a diagnostic exposes a real performance trade-off.
* Use ordinary world losses. Pre-command delivery immediately before mixer four is a viable candidate. Repeated availability matters. The old hard closure is avoidable.
* Keep the learned spatial code and RoPE. Use factual resets, private dream overlays and separate real versus imagined origins. No separate eye search at present.

## What I would amend

1. **Allow different kernels underneath one access interface.** Exact row attention with a positive kernel and its fast-weight implementation are equal. Softmax of a general dot product is a different kernel. Its score can be written as log kernel affinity plus optional log strength and accumulated retention. The row histories are the reference for arbitrary queries. Compact the accesses that admit an exact sufficient statistic.
2. **Leave global priority optional.** Equal initial write strengths are the right neutral test. A scalar trained by one consumer may be the wrong priority for another. Even with per-reader forgetting, one shared weight must earn its place against the identical two-consumer version without it. Keep information available independently of initial write strength. Train gates only through the actual consumers.
3. **Keep order explicit.** With a single global retention scalar f(u) per consumer, let C(t) be the sum of log f up to t. For a fixed query the normalized logits use log s(i) − C(i) plus a term common to all rows. The common C(t) cancels. A new forget event discounts all earlier rows relative to new ones. It cannot selectively demote just one stale location relative to another equally old one. A learned key or local update could still discriminate them. Never equate fading influence with evidence that deleting an entry is safe.
4. **Do not promote the original law mixture.** Cross the environmental factors independently within player groups. Preserve standard conditions, genuine discontinuities and independent maps. Evaluate default damage with nonstandard clocks explicitly. This is a data-design decision and a diagnostic, never an input or a routing rule.

## What deserves to enter each stage

**AP1 candidate.** Pre-command percept query before Mamba mixer four. Key from the old hidden state after the actual command. Learned value of the next observed lower percept. Independent consumer projections. The outcome forecasts are trained by the existing losses, jointly with the remaining world terms in a full integration trial. Use an unrestricted learned response initialized at zero. Use the normalized positive kernel as the first belief reader. With learned write strength and retention it gave the largest benefit among state-only readers. Keep a no-history calibration, pooled reader, explicit outcome scaffold and forecast-side adapter as references. Start with all entries available under the causal mask. Test the optional gate pair separately. For spatial use, preserve the ordered reader until a replacement matches it under real revision, obstruction, sleep and ordinary visual tests.

**AW1.** Allow the provisional action to be refined after the crop. The corrected belief can already convey retrieval to this decision. Keep the executed command available as a historical field. A motor-specific request should survive a test against the same controller receiving the same history through its ordinary inputs. Do not evaluate this with a synthetic memory quiz or claim a motor benefit from a change in the preferred command alone.

**AL1.** Distinguish observed rewards from future returns. Links allow value targets to be computed retrospectively, truncated at the body's death. A decision at t cannot query future return labels. Keep real observations, speculative successors and actual intervention outcomes separate. Compare decisions and return under intact and withheld access on the states the agent visits.

**Rover.** Use asynchronous measurements with their acquisition and arrival timestamps and explicit sensor/body calibration. Preserve relative motion, pose estimates and uncertainty separately from the observations supporting them. Permit several measurements to follow a single command or an interrupted command to precede delayed feedback. Use fast associations for repeated responses such as traction, and retain identifiable evidence for revisiting and revising a particular location. Actual retention limits, 3D pose uncertainty and changing hardware remain open. No rover data were tested.

## What remains before integration

The current comparison does not train both consumers jointly from the same live writer. Phase 5 should test the two consumers separately and together on the same balanced streams, holding exposure and optimization fixed. Compare the joint arm with equal writes, then add learned strength and forgetting one at a time. Require both readers to beat their own denied and misleading-evidence controls where relevant, and retain the individual gains on simultaneous held-out outcomes and visual revision. Predeclare a practical noninferiority tolerance for both and a hard guard for the four environment combinations. Check the timeline, the two recipient gradients into a common writer, reset, state version, cost and exact resume. A deployable recipe requires those checks and fresh joint training.
