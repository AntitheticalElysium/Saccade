# Four decisions for the next AP1

**Proposal for discussion, 17 December.** Companion to [EYE_AND_MEMORY §9](../../../saccade/design/EYE_AND_MEMORY.md#9-open-decisions-in-order-claude-17-december-for-codexs-review). [Measurements](RESULTS.md) · [Study record](PLAN.md). These are proposed commitments for the design and for tests. The canonical recipe stays unchanged.

## What must remain one system

```text
                  observed history + current periphery
                                │
           predicted belief ────┼──► learned request
                                │          │
                                ▼          ▼
                         physical world ◄──┬── shared evidence, or null
                                │          │             ▲
                         one-way look      │         what is here?
                                │          │         what happened?
                         one sharp crop    │             ▲
                                │          │             │
                                ▼          ▼             │
                         corrected belief                │
                                │                        │
                    logged or chosen action              │
                                │                        │
                     actual subsequent evidence ─────────┘
```

An encountered event can change future predictions, which evidence the eye seeks, and eventually choices. The old event must remain distinguishable from the current best estimate of the same place. Every path must work without a task-specific label. The design preserves the separation between physical prediction and attention to a current observation. During real training the controller may see only information actually available at the decision. A future teacher is free to score alternatives retrospectively.

## 1. Experience

**Adopt persistent Classic. Start with standard worlds and worlds with variable resource yields.** Keep the 21-law distribution as a separate stress population. All 21 were tried, but only three consequences were evaluated for the specific memory criterion. Include the broader population in training if a declared capability benefits or the narrower one leaves that capability unlearnable. Use [the same environmental ranges](../20261217_persistent_world_laws/ranges.py) for the three yields. Assign rules independently of procedural seed and controller, once per world, with no law index or world identifier as an agent input. Retain the behavior policies. Match the old shares of transitions within each experience condition. Hold out whole worlds, never separate lives from the same world across splits. Reserve unseen combinations as well as new map seeds.

**Avoid changing two baselines simultaneously.** For mechanism tests use the *same persistent histories* and true storage boundaries in the current and candidate systems. Keep a standard-law first-life panel for legacy AP1 comparison under its original horizon. Compare later lives only between systems exposed to equivalent worlds. A 2.56M-step budget at 5,000 per world implies only about 512 world identities, far fewer independent layouts than the earlier 8,069 training lives. Control layout diversity, memorize neither world IDs nor a finite map-to-law lookup, and retain a clean evaluation set. A fixed standard/variable training ratio is not determined by this study.

**Two different learning problems.** The first is estimating the current world's unknown parameters. A small persistent state can in principle do this, as in [VariBAD](https://www.jmlr.org/papers/v22/21-0657.html). The second is recovering a particular incident when many previous ones had the same command and reward. A high score on the first is insufficient evidence for the second.

Measure cross-life law inference on the first identifiable opportunity in a later life with a different source. In a separate evaluation ask about a location or past association temporarily absent from view. Include histories with the same law, comparable body state, same recent evidence and competing encounters. Exchanging the relevant *earlier encounter* should change the predicted consequence or next fixation appropriately. Exchange an equally old irrelevant event as a negative control. If an ordered state map or compact continuous context solves the evaluation, report that as success of the simpler explanation. No artificially assembled history, semantic identification or offered menu becomes the training data.

| Faculty | AP1 experience and teaching signal | Decisive measurement |
|---|---|---|
| Spatial revision | The same location seen from different positions before and after real edits | Future evidence after a confirmed change, with occlusion and untouched-place controls |
| Encounter binding | Similar actions with distinct visible outcomes, including ineffective attempts | Locate the relevant event when time, outcome and action alone are ambiguous |
| Belief | Reappearance of a cue or consequence after it leaves working context | One recall changes a prediction after repeated access is subsequently denied |
| Integrated eye | Alternative sharp observations of the same real scene and later factual evidence | Better allocation under self-chosen histories, and a benefit through the actual later write/read |
| Motor and task relevance | AW1 demonstrations, then AL1 real and validated imagined alternatives | Actions and realized reward on trajectories the agent itself selects |

## 2. What survives, what changes and what is kept

**Three boundaries.** Treat an interruption of the sensor stream, a replacement of the body and a replacement of the environment as different events. In Classic a respawn is a new body in the same world. There are no uninterrupted sensory inputs through the jump. Terminate the old life and store its final real observation and outcome. Do not train on a fabricated ordinary transition from the death screen to the spawn screen.

| State | Same world, new body | New independent Classic world |
|---|---|---|
| Body variables, action chain, continuation, return and imitation targets | End old targets and initialize the new body | Reset |
| Screen-relative record, recent attention, previous fixation, pending intention | Clear them at the discontinuity | Clear |
| Active Mamba and prior prediction | Start a new active state, then let it reconstruct relevant context by retrieval from world memory and observations | Reset |
| Current spatial estimates, encounter bindings and their world times | Preserve, including completed evidence about the previous death | Start isolated memory |
| Delayed writes near death | Retain as factual world events with their causal availability times | Never carry them into a different world |
| Slow weights, learned eye and general knowledge | Preserve | Preserve |

This is a **testable initial reset policy** for a monolithic recurrent state. The same learned summary pathway used during ordinary operation should let the new body recover persistent facts. A matched control carries a small, learned world-context state while clearing the sensor and body stream. It must have the same allowed evidence. If it suffices for global laws, do not present a cross-life win as proof of episodic retrieval. Future rover sleep or a power cycle may preserve the body and pose. Respect what actually changed.

**Pose contract.** At a verified original spawn, the learned coordinate system can reuse the start anchor. If the spawn is blocked, provide the physically legitimate relocalization evidence or start with an uncertain transform. Do not feed exact simulator world coordinates silently and do not reset to a known zero when displacement is unknown. Record actual offset and confidence in the evaluator. Use separate world, life and observation clocks to govern masking and retention. Keep the bookkeeping indices outside the policy inputs. Terminal markers must not act as ordinary zero-displacement examples. A reset flag does not justify an abrupt high-confidence match to a prior position.

**One observation, two responsibilities.** Preserve learned correspondence across viewpoints as the unit of revision. A new sighting updates the local estimate for the physically corresponding region. That estimate must be queryable from another viewpoint. Keep a linked encounter that can reinstate the older content and its context even after revision. Its sensory trace and provenance remain conditional on the observation actually acquired. Bind commands and observed outcomes when available. Never overwrite a previous encounter with a later inference.

For a first reference use a separately accessible latent trace or a resolvable pointer into factual replay, with learned projections for content, place and context. A timestamp can aid disambiguation. Adding time to a pose key in a finite regression does not guarantee retrievability. [Vector-HaSH](https://www.nature.com/articles/s41586-024-08392-y) motivates separating content from the address scaffold. [Howard and Kahana](https://www.sciencedirect.com/science/article/pii/S0022249601913884) motivate contextual cues that evolve with experience. Neither establishes that time concatenation will be sufficient here.

Retain the four-bank learned blend as the reference. First isolate the failure of the current estimate by editing old-only viewpoints and within-view mixtures separately. Measure what happens under true, missing and incorrect evidence. Only then choose where to apply a learned correction. A gated update of an aligned value is a candidate. [Gated DeltaNet](https://arxiv.org/pdf/2412.06464) and [directional forgetting in least squares](https://dsbaero.engin.umich.edu/wp-content/uploads/sites/441/2021/03/GoelBruceMatrixForgetting.pdf) address different update and interference questions. A better local update to one camera key cannot by itself guarantee consistent answers at other camera keys. A global time decay would also age unrelated observations.

## 3. Recalled evidence in belief

**Use one shared memory interface.** Condition an initial retrieval request on the prior belief and legal current peripheral evidence. Include temporal cues, self-motion and any already available context. The same address system can supply the physical stream, its look token and a compact learned evidence summary for Mamba. After fixation, refine the request if the crop resolves a competing interpretation. Incorporate the result once when committing corrected belief. Expose an explicit no-evidence alternative and source identity. Measure whether re-reading the same event creates spurious certainty. An old belief is evidence about that old time, never a state to restore over the present.

A summary for Mamba should be computed from retrieved evidence, mediated by the present evidence and state. This can avoid a dependency on the *current final denoiser output* in the replay path. Test that against an empty summary and an equally expressive continuous-state baseline. The learner should be able to reject a convincing but misleading recall. Force a single correct, false or irrelevant recall, deny later access, and intervene separately on belief, cache and memory. Judge how much predictive benefit persists through the belief alone.

**The five-frame rule applies to dependencies, not to the entire agent.**

- In the scoring pass, if all new memory writes become readable at least five frames after the newest hidden representation needed to produce them, the denoiser can be grouped once per five new frames. Step Mamba and its raw evidence query within the group using exactly the eligible incoming state at each frame. The most recent eligible producer for s+4 is s−1.
- A trace anchored at t that uses a learned feature from t+1 and becomes available at t+5 has only four frames of producer lag. Either count from the last actual contributing representation, or use the shorter schedule. Do not make a future consequence available early. Apply the same reasoning at resets.
- The integrated eye's own acquisition remains sequential when the next look needs the previous sharp evidence, corrected belief and temporal keys. Its later observations are unknown before those looks. A scored pass over fixed acquired data is a distinct case. Keep the readout of intermediate world layers one-way, and verify that changing the actual current crop cannot affect its own selection.
- The exact reference is a single causal step across the boundaries, including a real write, lookup and belief update. Require parity of outputs, state, gradients through intended horizons, resets and resume. Do not detach at internal artificial block boundaries. Optimize the physical training computation against this contract. The benchmark rules out assuming a cheap Python loop over tiny groups. Reusing a read from a different weight version or changing the path of gradients is an approximation to test, not a timing optimization to take for granted.

## 4. What should credit the earlier fixation?

Keep the immediate predictive objective, one actual crop and the guarded exploration schedule in the reference. For the delayed candidate use the **difference in later predictive score attributable to that earlier acquisition**. Start with two actual alternative sharp windows in the same real observation. Fork before choosing. Preserve the delivered action sequence and use common future observations, later look locations and noise. Each branch must execute its own belief correction, actual write, retrieval, and later prediction. The target on fixed real histories is the ability to predict later evidence before revealing that evidence. Score both joint reward/continuation and sensory likelihood, including the physical observation where memory affects it. The same-location blur is the distinct acuity control.

Sample one future evaluation point per delayed teaching comparison from a declared distribution with coverage of 1–4 steps, 5–8, 9–32, 33–64 and a separately budgeted longer tail. The first bins examine the paths before and around store eligibility. Require occasional cross-life measurements with correct physical resets. A delayed factual sensory prediction may span lives. Returns and motor targets for the terminated body must stop. Keep factual replays separate from dreams.

A uniform future target may rarely touch the relevant place. Use it to estimate natural benefit. Add a separate matched probe of a later sensory overlap identified by learned correspondence and odometry. Its existence can condition the teacher's measurement only. Never reveal it to the eye at acquisition, reward mere location coverage or use a simulator-generated change or threat label in the objective. Track sampling probabilities and distinguish natural weighting from deliberate event weighting. Only assign persistent production weight to a delayed term after its direction is reproducible on held-out histories and an independent target draw, and after the integrated learner shows use. Do not choose the horizon or credit weight by maximizing one diagnostic panel.

First hold subsequent looks fixed to measure the origin of the effect. Swap the recalled evidence and the Mamba state separately and together. Keep the interaction term. Then allow each candidate to select subsequent looks. This tests the whole feedback loop. Reconstruct rehearsal features and credits under a coherent version of the current world; maintain calibrated scales and the same acquisition architecture at evaluation.

## What unlocks phases 1–4?

1. **Phase 1, localization.** Can start once the separating test and its controls are agreed. Use world 1, unchanged. The revised collector is unnecessary for this first question. Localize the old evidence before selecting a replacement writer. Keep a physical-reader control on the real target.
2. **Phase 2, revision and binding.** Build the two reads over the same experience. Gate on within- and cross-view revision, preservation of the old event, and interference on unrelated places. Validate the revised collector first, with separate world and life masks, offsets and world-grouped splits.
3. **Phase 3, integration.** Build the single causal agent. Require graded selective retrieval, a measured effect of one recall through the corrected belief, pre-look causality and performance parity of the intended optimized schedule. The experimental branches are controls on that one candidate.
4. **Phase 4, learning.** Measure the delayed path before giving it weight. Require self-selected fixations, independently scored information and retained outcome competence. Measure actual end-to-end compute at both chunk lengths. Agree on quantitative margins and a new held-out split before fitting.

World 1 remains useful for controls and compatibility. A decision to make the candidate canonical requires fresh AP1 training. AW1 can later provide a motor consumer with imitation gradients confined to its own weights initially and both acuity and allocation measurements. AL1 tests independent goals and return, keeping imagined evidence separate. No extra supervised actor or game-specific rule is proposed here.
