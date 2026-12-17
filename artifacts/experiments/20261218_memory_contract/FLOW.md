# Saccade memory, one step at a time

18 December 2026 · Discussion draft for the next AP1. [The agreed functional design](../../../saccade/design/EYE_AND_MEMORY.md#9-decisions-converged-17-december-the-user-codex-and-claude) stays authoritative. [Checks, limitations and reproduction](EVIDENCE.md) · [previous research](../20261217_revision_design/RESEARCH.md).

![One encounter, two ways to remember it](flow.png)

## The central choice

**Preserve the evidence once. At a later query, reconstruct a current estimate from the relevant observations, or recall an individual encounter.** These are different computations over the same evidence. This is the reference I would build first. My previous draft proposed creating permanent spatial representatives during writing. Deferring that choice avoids inventing thresholds for when to split, merge or move them. The cost and the risk of a long sequence remain real.

The distinction matters even with a perfect location code. Suppose Saccade sees a tree, cuts it down, sees grass, then sees a creature cross the same patch. Later it returns from the other side.

| Query | Desired use of memory |
|---|---|
| What should I expect here now? | The later grass should outweigh the older tree. A creature briefly occupying this location need not displace the grass estimate. |
| Was there a tree here? | Recover the earlier observation even if the current grass estimate is very confident. |
| What happened when I acted? | Recover the linked observation, executed command and subsequent evidence. A single observed sequence does not prove the action caused everything seen afterwards. |
| Is there still a creature here? | The sighting is evidence at a particular time. Movement and its uncertainty are a forecast for the world. |
| Did I see it clearly? | Recover the lighting, where the agent actually looked and the corresponding sharp evidence, if any. A sharp view of something else cannot answer this. |

These are examples of what a learned system should accomplish. The agent gets no named terrain, object classes, manipulation flag, goal exemplar or hand-written instruction to recall a tree.

## What changes from AP1 world 1?

| Function | Existing system | Proposed reference |
|---|---|---|
| Evidence | The place writer projects denoiser hidden states after attention in zero-based blocks 0, 2, 4 and 6. It adds glimpse features at their cells. | Keep the sensory inputs available before recurrent or place feedback. Derive local descriptors from those inputs when needed. |
| Spatial retention | Four pose-keyed weighted ridge regressions. One strength per frame per store. Multiple visits to a pose are consolidated. | One ordered record per acquisition with links across steps. Each observed part is independently addressable. Keep even a weak sighting. |
| Spatial access | World 1 chose a single matching viewpoint. Our stronger reference uses the fitted match and log-age blend over eligible viewpoints. | Reuse the learned geometric matching and expand the selected viewpoints into their **individual eligible observations**. Infer a local estimate from those observations in chronological order. |
| World input | Four stores deliver projected features to four pairs of denoiser blocks through learned, gated injections. | Retain those four interfaces and pairings. Adapt the new evidence to those interfaces under the world's prediction loss. |
| Associative access | No general query of individual encounters in canonical AP1. | A learned request conditioned on available evidence competes over identifiable encounters and a null. Preserve candidate identity before any summary. |
| Eye and belief | The current look pass uses the current frame through eight blocks, with prior belief and record, without the full temporal cache or spatial memory read. Mamba has no direct place retrieval input. | For Phase 2 hold factual looks fixed. Phase 3 tests a learned retrieval summary into Mamba. The integrated eye reads the permitted world computation, and Phase 4 measures and trains its delayed consequences. |
| Dreaming | Imagined histories belong to a private branch. | Preserve that boundary. Dream observations and derived interpretations retain source and cannot become new factual evidence. |

The learned blend is a separate experiment, not part of the original checkpoint. The currently implemented [writer](../../../saccade/model.py#L862), [chunk hook](../../../saccade/model.py#L1086), [stream hook](../../../saccade/model.py#L1211), [trained blend's routing](../20261217_learned_place_read/readscore.py#L66), [look computation](../../../saccade/gaze_rollout.py#L52) and [Mamba inputs](../../../saccade/model.py#L358) are the relevant boundaries.

## Exactly what survives

### 1. Acquired evidence

For the finite-history reference keep a recoverable record of the information available to the actual AP1 observer. A concrete Classic representation is shown below. The principle generalizes to other sensors. The shapes are specific to this camera.

| Field | Classic representation | Meaning |
|---|---|---|
| Peripheral samples | 81 × 3 × 3 × 3 bytes | Exactly the rounded reduced-acuity RGB inputs of the peripheral encoder. |
| Selected crop | 21 × 21 × 3 bytes | The one sharp crop delivered at the actual fixation. |
| Lighting measurements | Six FP32 statistics | The pooled RGB means and standard deviations AP1 already receives. |
| Acquisition metadata | Fixation, relative time, source, sensor and body motion with confidence when available | Gives meaning to the readings. Keep timestamps in the world and within a life distinct. |
| Transition | Link to preceding observation, issued command, sensed displacement, observed reward, termination and actual next observation | Complete this only as fields become available. A missing command is distinct from a failed command. |
| Provenance | Internal event identity, world separation, continuity breaks, factual or private branch | Used for masks, links and deduplication. No map seed, simulator terrain labels, exact world ID or future event IDs as learned inputs. |

The first three items are 3,534 bytes per observation. This is enough for exact sensory replay at the current acuity in the CPU check. A store of pointers to the corresponding delivered inputs is also acceptable if access is restricted to what was observed. Full sharp frames and the eye teacher's counterfactual crops must be unavailable to the agent. If training keeps the original images on disk, old observations are re-encoded **at the recorded fixation**.

This is the lossless information reference against which a future compressed memory must earn its quality. It makes no claim that people keep every retinal sample. In dreams the world produces latent samples. Preserve the actual generated latents and provenance on that branch. Never manufacture a real observation packet from them.

### 2. Interpretation, indexing and contextual evidence

Use the current perception model to obtain coarse features p, selected fine features g, and a lighting code v from the acquired evidence. A shared observation encoder can produce local identity, content and quality features. For each local sighting let the learned value mappings retain the four levels the world can use. The fine input has a mask and location. Do not let an unobserved patch masquerade as a zero-valued sharp observation. The fused local measurement can see the co-observed scene, acquired crop, viewing geometry and available immediate transition information. It does not require another full denoising pass. The crop and periphery are one acquisition.

Keep the **interpretive context** distinguishable from that measurement. An inferred pose, a denoiser feature, a prior belief, or a remembered association can give context for a query. They must not silently replace sensory evidence. For the reference, contextual descriptors can be rebuilt from the factual prefix or cached with their parameter version. If retained, store their link to the evidence and time, label them as derived, and never restore a previous Mamba vector as present belief. At minimum, an event's context includes the preceding evidence, action sequence, motion, body observations and their ordering. The final hidden state from a later consequence is unavailable before that consequence.

Changing a learned encoder or pose estimate can change how an old observation is interpreted. Retain measured relative motion and frame links separately from the current pose estimate. Recompute indices or invalidate them when the transform or encoder changes. A real historical action, fixation, reward and observation remain fixed. A query, a failed query and a reconstructed estimate create zero additional observations.

## One causal cycle

Use t for the observation after action a[t−1]. AP1 has a training teacher, an awake observer and a sampler. They have different information at the current instant. They must implement the same dependencies.

1. **Before the observation.** The previous command has already advanced Mamba to a predictive state. S4D has the history through t−1 and temporal attention has its recent cache. The world can use the previous command, legitimate motion information and the eligible memory. The reference maintains the normal five-step separation, including recent overlap checks. Use a sensed displacement for an observed transition and a sampled one for an imagined transition. The factual pose and sensed displacement must not leak into an unobserved future.
2. **Predict the physical scene.** For each requested spatial position, form the learned spatial query from the estimated camera pose and local viewing offset. Resolve its historical evidence as below. The denoiser consumes the resulting features through its existing four pairs of injection layers. Score the actual denoising objective during training. A noisy target is legal in that objective. A clean current observation or its outcome may not become its own memory read. In a dream the physical scene is generated before the eye selects its crop. Awake the actual periphery is supplied by the sensor. There is no requirement for a second complete world sample to observe reality.
3. **Acquire one look.** The future integrated look token can read current peripheral evidence, the prior belief, record, history and eligible recall. It cannot know the yet-unseen sharp crop, today's outgoing command or a future reward. It selects one location. A real sensor or the dream's conditional glimpse sampler then supplies only that crop.
4. **Interpret and correct.** Complete the factual link from the previous command to the observed transition. Score any predicted outcomes before using their ground truth. In Phase 3 a provisional request may be refined after the crop. The pre- and post-look reads resolve into one summary. Mamba consumes the sensory embedding, current known outcome and that summary in one corrected observation update. A wrong read can be overridden or declined. A later command token advances the next prediction. S4D continues recording recent sensory history. The temporal cache commits the context frame once.
5. **Preserve the encounter.** Store the newly acquired sensory inputs independently of the read used above. Bind the outgoing command only after it is selected or supplied. Link its outcome when it arrives. The record can be pending even while the recent history uses it. A transition must pass the availability test for each field, including its consequence. The last image of a life and pending evidence are committed before clearing short-term state. Never create a fictitious action or self-motion transition to respawn.
6. **At a later return.** A spatial question and an associative question may use the same prior event for different reasons. The summary must track shared provenance. Two paths finding the same event cannot double the number of independent observations. Any repetition-induced confidence change should be evaluated against a no-new-evidence control.

## Two ways of reading

**Spatial read.** Start with the calibrated camera and location representation already used by AP1. That implementation is a useful candidate generator. It collapses revisits into unique poses, uses the most recent eligible time of each pose, and may route a better recent match to the short window. For each accepted pose, recover *all* eligible acquisition times and aligned source slots, not just the latest or the ridge result. Exclude unavailable fields and future samples. Deduplicate by original observation. If the same exposure supplies coarse and fine evidence, combine those once. Sort by observation time, independently per queried location. Include uncertain and obstructed observations. Simulator knowledge of a clear sighting is unavailable to the agent.

The simplest reference has a shared local comparison, a small support state and four learned projections for the world. Start at a learned empty prior with no evidence, so the first observation can be weak. For match i form measurement zᵢ, uncertainty cues, and immediately available contextual features from this observation and its prefix. Keep appearance, content and action cues distinguishable. Let the comparator see the current running estimate m, support h, the measurement and residual, match confidence, time gaps, acquisition conditions, motion and preceding action. Use only information legal at the current query. A reference computation is

```text
gain       = sigmoid(compare(m, h, zᵢ, zᵢ − m, cuesᵢ))
m          = m + gain × (zᵢ − m)
h          = update_support(h, zᵢ, gain, cuesᵢ)
world read = four projections of (m, h, requested viewpoint) or the empty read
```

For a first comparison use a local scalar gain per matched observation, shared parameters across places. A feature-dependent gain can compete if a location needs different estimates for several attributes. There is no supervised change bit. A latent support state earns its interpretation through tests, including one observation versus many repetitions, quality, and recovery following a real edit. It is not automatically a calibrated probability. The learned null must be able to reject matching but unusable evidence.

The four projections describe interfaces, not four new full world passes. Preserve layer-specific learned content and verify uptake with supplied evidence. The world should be able to learn a current view from another vantage while accounting for appearance. The persistent estimate need not represent all dynamics. A creature sighting can be useful via recent context and episodic recall even if its effect on stationary layout is small.

**Associative read.** Allow a learned request to compare the prior belief, current available context and relevant perceptual cues with event descriptors, including predecessor and consequence relationships. Keep the distribution over encounter identities and a no-match alternative. A value can contain the event's sensory features, temporal relation, action, consequence and uncertainty. No event IDs, reward-only keys, game-specific targets or task labels for the query. A location match alone cannot answer questions about which occasion. The diagnostic must separate an analyst recovering the old trace, the agent selecting it and the prediction improving when it can select it. An index that can be inspected does not prove that the agent knows when to ask.

If only the temporal order, lighting or the newest pose distinguishes two events, a shortcut can solve the wrong task. Match command and outcome distractors, exchange relevant or irrelevant encounter histories and include absent requests. Judge retrieval under the world's own losses where a consumer exists. A compact state spanning lives and an estimate-only model are controls. If they suffice, do not claim a benefit for encounter recall. Whether a particular past event is necessary is distinct from inferring a fixed law of this world.

## How it evolves and learns

| Timescale | What changes | What remains fixed |
|---|---|---|
| Each actual observation | A new trace is appended. A pending transition can be completed. The next eligible read now has new evidence. | What the earlier sensor delivered. |
| Each retrieval | The estimate and recalled evidence can depend on the requested location, available history and purpose. Mamba can subsequently change its belief. | The factual evidence count and past commands. |
| Localization correction | Recompute matched observations using corrected transforms. Keep uncertainty when recovery is ambiguous. | The sensor record and the measured motion. |
| Each optimizer update | Train the evidence encoder, local comparison and projections through later predictions. Invalidate derived entries from incompatible versions. | The original crop and reduced periphery. A new encoder may interpret them differently. |
| Same-world death | Flush final evidence and pending writes, clear short-term body and action state, record, temporal cache, Mamba and intention. Reacquire a coordinate anchor. | World memory and learned parameters. |
| New world | Start separate factual memory and clear short-term state. | General learned weights. |
| Imagination | An isolated branch can revise its estimate using its own generated histories. | The real history. Discarding a branch leaves it unchanged. |

**Gradient choice.** I would train the local comparison, support update, observation-value projections and spatial interfaces under the real world loss from the outset. Use the stored sensory inputs to re-encode matched observations with a fixed parameter snapshot for one optimization step. For the reference, allow the storage-side visual encoder to receive gradient via a used measurement. Keep the future target detached, keep labels and routing identities out of the learner, and compare a stopped-at-sensory-features control. This is an explicit change from the current hidden-state detach and requires monitoring visual quality and representation stability. A frozen-world compatibility test can establish the existence of a usable route. It cannot settle the final gradient choice. No extra supervision by true change, visibility or location.

Two gradient paths differ. The current loss can train the *current invocation* of the read-time estimator on old observations without carrying the graph through thousands of intervening world steps. That requires re-encoding or retaining differentiable evidence rather than treating a cached vector as the endpoint. It does not by itself teach an earlier discrete fixation, the belief that motivated it, a past write policy or a re-entering world-dependent interpretation. Check short-span parity, finite differences and actual gradient receipts. For the long histories report performance versus first-return lag, life boundary, evidence quantity, lighting and localization. Build additional end-to-end replay only after a shortfall has been separated from those explanations, or where the later eye experiment explicitly requires branching the real history.

A write-maintained cache is equivalent only with the same ordered evidence, correspondence, context, parameters and initial state. In particular the current learned matcher can give different sets of sightings for nearby queries. A changed transform or a query-conditioned gain invalidates naive reuse. The estimate obtained at read time is the proposed reference. An incremental update is a candidate optimization only if it reproduces that reference on the relevant cases.

## What is actually being decided

| Stage | Test |
|---|---|
| Phase 2 | Spatial revision on persistent real histories and retention of distinguishable encounter evidence. Fixed eye tape for controlled comparisons. Compare the learned blend, unchanged uncompressed observations, latest available observation, ordered local revision and binding controls. Check storage, access, empty reads and the world's use of the result separately. |
| Phase 3 | Recall after an internally generated request must change corrected belief usefully. Remove access after one recall, equalize subsequent inputs, intervene on competing information routes and test for spurious certainty. |
| Phase 4 | Previous memory should influence a useful fixation. An earlier fixation must alter a future prediction through its real write, subsequent read and belief. Use sharp-versus-sharp counterfactuals and causal replay. |
| Next AP1, then AW1/AL1 | Joint development in a new world model. Later imitation, decision quality and return test whether this mechanism changes behavior. |

The first proposal intentionally postpones irreversible compression, retrieval shortcuts, permanent representatives and a specialized Kalman model. It also leaves the rover's depth, pose uncertainty and relocalization open. An exact current Classic match does not make a single ray a unique 3D point. The reference is a bounded empirical test for this environment, not a lifelong storage budget.

## Why these choices

- [Nassar et al.](https://ski.clps.brown.edu/papers/NassarP3_eLife.pdf) found that the association between a feedback-related EEG response and subsequent learning depended on whether the discrepancy reflected a change or an outlier. This motivates estimating the information in the observation, rather than using a surprise threshold.
- [Molitor et al.](https://nealwmorton.com/wp-content/uploads/2021/02/2021_jneurosci1.pdf) observed neural evidence of differentiation and integration during overlapping learning. This motivates keeping the identity of an encounter and a shared estimate accessible. It says little about computational storage format.
- [Fraccaro et al.](https://proceedings.mlr.press/v80/fraccaro18a/fraccaro18a.pdf) associated latent observations and locations in a generative model. [PersistentMem](https://arxiv.org/html/2612.16990v2) retains selected independent RGB-D keyframes and aligns them for late use. We borrow the separation of source observations from reconstruction. Neither paper establishes our ordered local estimator.
- [MERLIN](https://arxiv.org/pdf/1803.10760) motivates predictive representation learning and associating an experience with a later consequence. [Lu et al.](https://hassonlab.princeton.edu/files/pubs/doc721.pdf) motivate permitting retrieval to be declined. Their results do not guarantee that an AP1 prediction loss makes a unique encounter useful.
- [Recurrent Kalman Networks](https://proceedings.mlr.press/v97/becker19a/becker19a.pdf) and [Kalman Delta Networks](https://arxiv.org/html/2609.07816v1) motivate distinguishing measurement reliability and accumulated support. Retain the learned comparison as the reference and revisit a stronger uncertainty model if measured failures demand one.
