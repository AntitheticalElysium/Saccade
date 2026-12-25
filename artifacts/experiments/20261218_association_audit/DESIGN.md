# Proposed associative access to a shared history

For discussion, 18 December 2026. [Prior proposal](../20261218_shared_store_review/DISCUSSION.md) · [Agreed design](../../../saccade/design/EYE_AND_MEMORY.md#9-decisions-converged-17-december-the-user-codex-and-claude) · [Research](RESEARCH.md) · [Single-write causal test](RESULTS.md).

**Keep individual evidence separately addressable. Let its associations evolve, initially through the way Saccade queries, encodes and later reuses it.** Require any dedicated persistent relational state to demonstrate a benefit beyond those mechanisms. No implementation or change to the canonical recipe is implied.

## Four things that can evolve

1. **Retrieval within one computation.** Evidence changes the requesting state. That state issues a better query. This can link episodes even if the record remains immutable. A second access through a later existing layer is enough to test the principle. An extra full denoising pass is unnecessary for this reference.
2. **Within-world organization at encounter time.** When something earlier comes to mind, a new event can acquire a contextual address that helps the agent find it later. The new record can be reachable through an earlier event even with learned weights frozen. A new association can therefore arise without rewriting the old observation or explicitly assigning an edge.
3. **Retrospective organization.** Even with fixed sensory evidence and model weights, replay could modify an index or its relationships. It might make a frequently useful inference faster. This is additional state with additional ways to be wrong. I would defer building it pending an actual retrieval bottleneck. If added, its dependencies and source must be auditable.
4. **Slower learning.** Real experience and its replay shape the shared encoder, addressing functions and generative and predictive weights across worlds. A changed representation of every tree is different from quickly learning that the particular tree near a particular pond has disappeared. Hold slow weights fixed in the within-world test. Re-evaluate access with the original episode withdrawn for any claim about consolidation.

## Minimal functional contract

The acquired observation, measured motion, actual fixation, recorded action and observed consequence survive as linked evidence with known availability. A compact sensor source is sufficient to re-encode the existing eye's inputs. Allow a learned representation of sensory content and place to suggest related experiences. Keep a distinguishable derived contextual description associated with an event if the test justifies it.

A conceptual version of the computation, using only legitimately available evidence:

```text
q₀        = request from current world features or prior belief
r₀        = attend(q₀, eligible encounters, null)
state₁    = existing consumer computation with r₀
r₁        = attend(query from state₁, eligible encounters, null)
eₜ        = actual acquired evidence with observed transition fields
base key  = representation of eₜ, estimated pose, time and local context
extra key = optional projection of the state that interpreted eₜ with recall
value     = recoverable evidence linked to eₜ
```

The second read and extra key are **separate hypotheses**. One can be tested without the other. Both can use the same shared machinery. The derived key can tell a later request which episode to examine. The value still tells the agent what was seen. A query can also ask for the old context as a separate, identified inference. If all keys are silently regenerated from a new encoder, a historical belief is no longer guaranteed to be the one held at the time. Preserve version and dependency information in the reference.

Avoid a universal ranking, hardwired object links, a top-k novelty quota, hand-assigned head functions, or permanent edges created merely by attention. A frequent background object can connect many unrelated encounters. Evidence of a shared feature does not imply that their consequences transfer. Different routes can reactivate the same source. Test confidence when the same evidence is returned twice, particularly after history has influenced the encoding of a related event. Even an immutable history is vulnerable to self-confirmation through biased access.

## Reciprocal, causal interaction

| Channel | First direction | Return direction and boundary |
|---|---|---|
| World ↔ memory | Current physical computation uses compatible observations. | World features can contextualize future retrieval. Keep historical predictions apart from delivered inputs. A current answer cannot be used to generate itself. |
| Belief ↔ memory | The prior Mamba state expresses what matters in context. | The retrieved evidence may be refined after one sharp crop and included in one corrected belief update. No overwriting the present state with an old state. |
| Eye ↔ memory | Recall can bias which ambiguity to inspect. | Only the actual fixation supplies new sharp evidence. Teacher alternatives are forked. A candidate crop cannot decide its own acquisition. |
| Motor ↔ memory | Need and contemplated actions can change what is useful to recall. | The eventual executed action and outcome complete the transition. The answer to an imitation target is unavailable before choosing. AW1 gradient rules still apply. |
| Replay ↔ learned representations | Experience teaches which distinctions transfer. | Changed encoders allow reinterpretation of old evidence. Dream branches are private, and imagined outcomes never become factual training examples. |

A shared request followed by different uses of its evidence is a valid baseline. Give a separate direct request to a consumer when denial and restoration show information missing through the shared route. Feedback in the forward computation is different from reciprocal optimization gradients.

## A falsifiable comparison before adding persistent links

Use histories where A co-occurs with B and later B with C. A and C must not appear together. Include a matched alternative with B connected to D, plus equally familiar but irrelevant cues. At the test, A is present and B and the outcome absent. Remove the short-context shortcut by matching recent observations, action and reward history, location, light and body state, with a life boundary where legitimate. Check separately that the learner can recover each directly observed relation. Do not expose identifiers, route menus or the hidden relationship in the learning target. If natural histories lack conditions that require such inference, describe the gap before offering any evaluation-only fixture.

With slow weights fixed at evaluation, separate two interventions under comparable training budgets:

| Access to A–B during B–C encoding | Access at test | What a success could show |
|---|---|---|
| Blocked | Single retrieval | Baseline. Audit latent summaries, obvious common features and memorization. |
| Blocked | Repeated, query-refining retrieval | The agent can assemble the relationship when asked. Deny the bridge cue on the second retrieval and test whether the gain vanishes. |
| Available to the new index | Single retrieval | Evidence for a relationship established earlier. Exchange only the derived key while keeping raw evidence and the decision state fixed. |
| Available | Repeated retrieval | Complementarity, substitution or interference. |

A single attention operation can see many rows. It may already solve the association. The number of reads alone cannot identify a mechanism. Use path-specific interventions, avoid acausal writing through subsequent observations, compare equal-sized local-context controls and test a shuffled, irrelevant link. Require direct A–B and B–C memory to survive disruption of the inferred relationship. For replay, hold encoding and retrieval fixed, compare real interleaved replay with matched exposure, and vary whether slow weights or only the derived index may change.

**Decisive test.** Change B–C to B–D without revisiting A. Ask what follows from A. The agent should revise the answer where applicable and still remember what it experienced before. Ask about a second context where C remains right. A shortcut that preserves the old answer indiscriminately or changes unrelated contexts fails. A generic change to the answer after any new observation is insufficient.

Judge consequences via Saccade's actual predictions, information acquisition and later decisions. A fitted analyst able to read an embedding is secondary evidence. If retrieval alone works and the extra key adds no material benefit, keep the simpler version. Prefer the additional persistent association only if it improves novel links, preserves event identity, handles reversals and meets the eventual cost budget. Phase 2 tests evidence and access. Phase 3 tests what survives in belief. Phase 4 tests whether access changes what the eye samples and what that acquisition makes possible. AW1 and AL1 are needed to demonstrate task-directed action and return.
