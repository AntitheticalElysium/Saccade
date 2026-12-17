# Saccade • The eye, memory and belief from AP1 onward

**Discussion draft · 17 December 2026 · Reference checkout bb0db365.** This records the proposed design for joint review. No change to the canonical recipe, implementation or launch authorization.

*Provenance.* Drafted by Codex on 17 December from the user's two design notes (the eye; memory as evidence and associative recall) and the evidence in `artifacts/experiments/20261217_active_recollection` and `20261217_learned_place_read`. Copied here from Codex's working copy unchanged except for repository-relative links and the closing section 9 (Claude). This file is now the shared draft; settled decisions move into [AGENT.md](AGENT.md).

## 1. What we want the agent to learn

Can the agent notice something in ordinary experience, remember the circumstances, later retrieve it when a different situation makes it relevant, and use it to look or act more successfully? A single agent must ultimately perform the entire sequence. A result on an isolated link can justify building it. Only a trajectory test with an intervention on the relevant experience can establish the loop.

```text
        Real history through t−1, sensed motion, current periphery
                            │
                Predicted belief and recent context
                            │
    ┌────────────── Physical world computation ◄────┐
    │                       │                     │
    │                  Look token        Shared associative memory
    │                       │             What is here now?
    │                  One fixation       What happened before?
    │                       │                     │
    │                 Sharp evidence              │
    │                       │                     │
    └──────────► Corrected belief ◄──── recalled evidence or null
                            │                     ▲
                Motor choice in AW1/AL1 ── query if relevant
                            │
                 Actual observed consequences
                            │
               Complete the event for future use
```

The recorded command fills the action slot in AP1. The current demonstrated action is unavailable to the look or motor logits. The same world observes its own actions once a controller takes over. A dream has private copies of history, belief and memory. Generated evidence can update that branch and must never be committed to factual memory or used as a real world-training label.

## 2. Separate stage dependencies from architecture

| Capability | Earliest actual teacher | What remains for a later stage |
|---|---|---|
| Spatial correspondence, updating a place, recognizing a recurring sensory pattern | AP1 real observations, measured motion and subsequent perceptual prediction | Effects on self-directed navigation |
| Associating an encounter with what happened afterwards | AP1 observation, executed command, reward, continuation and later observations | Whether the policy asks for that encounter for a reason |
| Learn to retrieve, decline and integrate evidence into Mamba | AP1 prediction from naturally partial histories, including future outcomes | Improvements to competent control and longer-horizon adaptation |
| Memory-informed look token and delayed predictive credit | AP1 counterfactual observations of the same recorded scenes | Which uncertainty matters to the current intention and to long-run utility |
| One-way motor tokens and imitation credit | AW1 demonstrated actions and a competent motor consumer | Returns from choices the agent actually makes |
| Consequence-based gaze credit and strategic queries for possible actions | AL1 policy, value baseline, real consequences and only qualified dreams | Transfer to new bodies, longer lives and genuinely new environments |

The stage boundary is about training signals. AP1 already has the previous command and measured displacement, the real outcomes and a predicted internal state. These can support querying without an expert policy. An expert imitation target can technically be added earlier, but doing so begins watching under the project's definitions. A learned movement forecast can train on sensed motion in AP1. It is needed for prospective movement without a sensor. It is not required for the present awake spatial read.

The existing world is useful for a reference, replay accounting, initialization checks and short falsification tests. A from-scratch comparison is the standard for the new AP1 design. A successful continuation cannot establish developmental behavior, and a poor continuation can reflect an inherited workaround.

## 3. Proposed single-step contract

For transition t−1 to t, let the prior state be the state after issuing the previous action. Keep physical prediction, sensor acquisition, and retrospective teaching distinct.

1. **Predict before revealing the answer.** Predict the physical outcome from legitimate history and conditioning. The teacher may supply a noisy target under the existing denoising objective. Do not let the completed event, an outcome head's target, or a clean current crop leak into a forecast about itself. In awake observation the present periphery and current sensed displacement are available to the eye. During imagination use the generated periphery and sampled displacement. Commit the physical outcome before choosing the crop.
2. **Ask before looking.** Spatial addresses use the estimated pose and learned camera correspondence. A complementary query is computed from prior belief, current peripheral evidence, recent temporal context and any already-available task state. No supplied goal exemplar or gameplay labels. A prior intention may condition the query when one exists. Never use the action currently being predicted.
3. **Read the world once causally.** Let physical layers consume aligned state and retrieved evidence with a learned no-read alternative. A global look token reads intermediate world features with shared local scoring of the possible windows. Give it the actual earlier cache, past glimpses, spatial rotations and relevant retrievals. The physical stream cannot read the look token or current glimpse. A cached replay of precisely the same one-way operations is acceptable if numerical parity holds. Reuse physical keys and values for the glimpse where possible.
4. **See and correct.** Acquire exactly one real crop. Combine peripheral tokens, fixation, fine tokens, lighting, record and the observed outcome with a compact, learned summary of retrieved evidence. Use the summary to update the current Mamba state. Include a null contribution and enough source information to distinguish a fresh observation from a repeated recollection. The current perception can contradict the memory. A past belief is never copied wholesale into the present. Allow one post-glimpse access when the new evidence changes which episode is relevant. This can use a provisional sensory representation and the prior belief before committing one final recurrent update.
5. **Choose.** In AW1 and AL1, one-way motor tokens read the corrected belief and all permitted physical and fine representations throughout the world layers. A motor-specific query can consult the same memory if justified. Any feedback from this query to the eye is available only on a later observation. Consume the chosen or logged command after the current decision.
6. **Bind consequences.** The current observation may immediately seed a pending event. Complete the command→consequence relation only after its outcome is observed. Bind identifying context, estimated spatial pose and uncertainty, sensory content with fixation, command, observed consequence, source and time. Missing fields remain unavailable. Attach later evidence without rewriting what was actually observed. Keep a single logical event identity even when both the place representation and a retrievable episode derive from it.

Two different time scales matter. A fresh observation about a place can replace its previous estimated state. The episode in which that state was established can stay recollectable. A later query about where an interaction occurred should not silently return the current scene as if it were the original event.

## 4. Memory representation and training

**Keep a single system with two forms of access.** Preserve current spatial RoPE, the recent temporal attention, S4D, the four stores and the learned age-weighted read as the reference. For the candidate, maintain an explicitly revisable estimate of what occupies a location and a separable trace of the encounter before the estimate is merged. The trace can be a learned compact binding or a reference to recoverable sensory evidence. A pointer to an already averaged value cannot restore an overwritten event. Keep the temporal identity of repeated visits, including visits with identical command and pay.

**Start learning content access in AP1.** Different views that agree under experienced movement supply correspondences. Use these to ground a shared sensory space and train its use through future sensory and outcome prediction. Keep a content-match training loss as a separately declared aid only if the predictive objectives fail to establish the association. Repeated appearances at different places are not automatically negatives. Address identity and shared appearance need distinct evaluation. No hand-assigned object categories, spatial novelty bonuses, reward-only keys or compulsory retrieval counts.

**Give the learner both errors to make.** A retrieved memory can be missing, similar but wrong, or correct yet obsolete. Score the harm of retrieval in those cases as well as the value of correct evidence. For the first integrated candidate use one shared representation, flexible learned query projections and a null choice. Probe retention after a single read, overconfidence after repeated access to the same trace, and responsiveness to a later contradictory observation. A scalar preference for recent or rewarded encounters is inadequate evidence of this capability.

**Treat the store as a current-state estimator.** For the first writer candidate, the update should act on the content aligned to a physical location, regardless of which viewpoint supplied it. Learn how strongly the new evidence changes that estimate. A reference computation is an old estimate plus a learned fraction of the difference between observation and estimate. Preserve local address uncertainty, unrelated state and access to the older event. Read from the same logical estimate when looking from another pose. The agent must be able to remember a temporary obstruction as an event even if it should not replace the ground estimate.

This specifies a property, not a commitment to a dense global grid or permanent per-cell memory. Learned correspondence could support overlapping observations with continuous coordinates. For a rover, the sensor pose, body pose and attended direction must stay distinguishable. Depth, occlusion and observation uncertainty will need explicit treatment. A new address layout must justify its quality and cost in the whole system.

**Why a global forgetting factor is a weak first choice.** It ages evidence for untouched places. A delta update on the present pose alone can still leave older observations at other poses dominant. [Gated Delta Networks](https://arxiv.org/pdf/2412.06464) distinguish whole-state decay and key-directed correction. [Directional forgetting in recursive least squares](https://dsbaero.engin.umich.edu/wp-content/uploads/sites/441/2021/03/GoelBruceMatrixForgetting.pdf) describes a related distinction. Neither gives us the physical correspondence for free. The initial design decision concerns the unit of revision. Compare update mathematics only after fixing that unit.

The separation of predictive storage from policy supervision has a precedent in [MERLIN](https://arxiv.org/pdf/1803.10760). [Lu et al.](https://elifesciences.org/articles/74445v3) motivate learning whether to retrieve from the benefit to prediction and the cost of a misleading episode. Neither establishes the exact architecture for Saccade.

## 5. Eye training and developmental sequence

**AP1.** Keep the current acuity. Use the same normalized predictive objectives for the reference, with equal weight on visual prediction and joint reward/continuation. Pool all 49 descriptors before selecting which alternatives receive labels. Start uniform with continuous shadow teaching, use 80% learned and 20% uniform after qualification, and sample the learned distribution in use. Keep the incumbent and uniform comparisons. The release computation must use the actual architecture on its own histories, including memory. A cheap proxy with empty memory is insufficient for promotion.

Maintain factual episode references, action history and the evidence necessary to reconstruct the agent's prior state. Rebuild features, alternatives and targets under a coherent version of the current world. Refresh calibration from a representative, independently tracked sample. A saved experience can stay informative after a stored hidden vector becomes obsolete. When normalization changes, preserve the interpretation of previously fitted head outputs and requalify the resulting policy. Profile this replay before setting its cadence.

Keep enrichment in the reference and track actual sampling frequencies. Select a target distribution separately from the sampler. Compare natural-frequency credit against the existing enriched risk preference on matched examples. The current sampler draws without replacement after a uniform subset. A raw inverse reward-bin frequency is not the probability a site is included. Use valid inclusion probabilities or an unbiased uniform component for estimating population credit. Preserve explicit tests of rare harms. An observation that rare-event training helps cannot determine the right value of risk for the agent.

Extend the teacher to consequences of actual acquisition. At a bounded sample of sites fork two feasible sharp crops and replay a real suffix using common actions and random numbers. Each candidate must change the actual subsequent write and recall. Score independently selected future evidence and outcomes, including beyond the recent window. Never feed a future examination location back to the present eye. First keep later looks yoked to identify the original glimpse's effect. Then let the eye choose again to assess the full policy. This is predictive credit for observations that become useful later. It requires no acting policy. Keep the immediate loss as the reference and defer horizon weights until the delayed effect is measurable.

**AW1.** Add the motor tokens with the world's prediction training continuing. For the reference, stop imitation gradients at the interfaces to the world, belief, memory and eye. This still allows forward access to memory-informed world features. The motor weights, including any motor-owned query projections, learn from imitation. Measure two counterfactual quantities at zero action weight in gaze training.

- Acuity compares the real selected crop to the same crop degraded to peripheral resolution.
- Allocation compares the real selected crop to other sharp crops at equal acquisition cost.

Use a common prior, same action target, common noise, independent copies of any mutable state, and recompute the post-look retrieval, belief correction and motor logits for each crop. Keep the expert-only mask and prevent leakage of the current action. Use the first demonstrated command as the primary score, with longer horizons reported separately. A later controlled arm can add relevance once the motor consumer is competent. The reference does not assume a fixed equal weight between prediction and relevance.

**AL1.** Evaluate acting on internal needs and learning which queries improve return. Retain predictive learning on real evidence. Train behavioral value and gaze advantage against a pre-look baseline. The return-based signal and its effect on policy require a competent controller. Dream-based credit additionally requires a validated action-conditioned world, coherent histories and isolation of branch evidence. Test whether a change of gaze can manufacture reward under a fixed action sequence. Do not let the world train on imagined outcomes as factual observations.

## 6. Two engineering constraints that could silently change the theory

**Recurrence.** The current trainer can scan Mamba across a chunk before the denoiser runs. If this step's recalled evidence changes Mamba, which in turn affects the next physical pass and its writes, the same schedule no longer computes the intended agent. Specify a one-step causal reference first. Validate chunked or pipelined implementations against it for decisions, gradients, writes, carried state, reset and resume. A stale second pass or a lagged read is a defined approximation that must earn its own validation.

**Credit through time.** Across a chunk boundary, factual state can persist after the training graph has stopped. The current carried memory is detached. Logging a later prediction error cannot by itself teach an older write through a severed gradient. Use short contiguous unrolls for direct credit and reconstruct sampled older write→later read sequences for longer delays, or explicitly train a valid local predictive association on the corresponding real observations. Test that the intended parameters actually receive the signal at delays of interest. The detached gaze teacher can obtain a finite difference by replay even when backpropagation cannot traverse the full delay. Measure wall time, peak memory and full training projection at 64 and 256 steps. No speed claim follows merely from sharing layers.

## 7. Evidence relevant to the first build

I checked the existing saved learned-read S1 samples, terrain reader and earlier clear observations on the 310 witnessed-change returns across 117 DEV episodes. These are paired model draws, scored by an existing terrain probe. Setting only the current store read to its empty prior preserves the other historical inputs and the draw seed.

| Outcome | Number of returns |
|---|---:|
| Both branches correct | 122 |
| Learned read correct, prior wrong | 134 |
| Learned read wrong, prior correct | 4 |
| Both wrong | 50 |
| Total | 310 |

The learned read yielded 256 correct vs 126 with the current prior. The older AP1 single-view read yielded 208, a different reference. Among the 54 learned-read errors, the decoded terrain matched the immediately previous distinct clear state on 29, another earlier clear state on 3, and no previously clear state on 22. Of the 29 immediate reversions, 19 also occurred under the empty-current-read control. This is a test of the added current read. History may still convey earlier recalled content. A stale representation can fail to rescue a mistaken prior, so four harmful flips cannot bound the benefit of a better memory.

Claude's exploratory weight approximation puts 21 errors among 55 high-staleness cases, compared with 18 among 145 low-staleness cases. The immediately previous clear terrain appeared in 16 of those 21 high-group errors and 6 of the 18 low-group errors. Approximately 40% of the estimated stale mass is within poses which also saw the update. This is a fraction of a proxy, not a causal share of mistakes. The scratch calculation uses equal contributions within each pose and geometric visibility. The last change time differs from a clear-sighting definition on 10 of 310 cases. Per-write weights, a learned eligibility test, interference across keys, context, sampling and the terrain reader all affect the final answer.

[The 310 paired cases](../../artifacts/experiments/20261217_learned_place_read/run/witnessed_returns.csv) give the four decoded or observed terrain labels, the previous distinct clear observation, and Claude’s two proxy components. The proxy columns reproduce the original scratch calculation. The clear change time is calculated independently.

Source records in the project include `saccade/eval/ap1_metrics.py`, `saccade/eval/ap1_replay.py`, `artifacts/experiments/20261217_learned_place_read/run/s1/results.samples.npz`, its accompanying reader, and `artifacts/eda/s0/s0_dev_labels.npz`. The stale-mass analysis is preserved with its assumptions as `artifacts/experiments/20261217_learned_place_read/stale_mass.py`. The audit here is descriptive and uses no new generated trajectories.

## 8. Bounded acceptance plan

**Freeze the questions and primary measurements before building.** Agree on margins from baseline variance and the cost budget before unblinding. Use TRAIN for learning and development fixtures, a locked new evaluation partition for confirmation, and episode-level pairing. Repeated crops of one state are not independent observations. Preserve exploratory results separately. A significant component effect cannot replace the final whole-agent test.

| Question | Minimal separating test | Required interpretation |
|---|---|---|
| Where is stale evidence entering? | On identical histories isolate old-only viewpoints, within-pose mixture, both, and neither in the actual learned read. Separately check the terrain reader against the real percept. | Measure recovery, harmful flips and failures to rescue. Diagnostic interventions may use labels. Learned policy inputs may not. |
| Can the system revise the right fact? | Cross a persistent change with transient obstruction, same versus shifted observation, and true versus misleading evidence. Include stable and unobserved locations. | Require better updating across viewpoints without erasing unrelated evidence or forgetting the original event. Check transient hazards separately. |
| Can it recover an experience? | Duplicate the current view and need while exchanging relevant histories. Give distractors the same command and reward, and vary which experience is relevant. Include missing, swapped and stale evidence. | The agent must generate the query. A supplied exemplar is only an information control. Test exact episode identification separately from category match. |
| Does recall alter belief usefully? | Allow one recall. Then deny access to the relevant event, equalize later inputs, and separately exchange Mamba state, temporal cache and store read. Replay the same trace repeatedly. | A later predictive effect must travel through corrected belief and remain calibrated. Repetition alone should not spuriously increase confidence. |
| Does the eye spend the observation well? | Compare the integrated token against its current-only reference with matched histories and training. Intervene on the earlier look, the later read, and both. Also allow self-chosen looks. | The earlier look must change the evidence available later. Check whether a different pre-existing memory causes the eye to spend its next look differently and usefully. |
| Does the whole design improve behavior? | Test the agent's own goals, fixations and commands when changing only a prior encounter changes which action would help. Include the same controls and ordinary free play. | No supplied menu of routes, search cue, hand-timed recall, externally assigned novelty or simulator-only teaching target. Report reward, survival and retained skills. |

**Build order.** Lock the whole interface and the baseline first. Localize stale evidence using the existing world. Preserve separate encounter identity before experimenting with irreversible replacement. Build the shared read into the physical pass, look token, corrected belief and real delayed teacher as one AP1 candidate. Use the old checkpoint for compatibility and cost checks, then train a matched from-scratch AP1 comparison. Add AW1's motor consumer and both measurements, then evaluate closed-loop behavior. Reserve AL1 for learning task return, exploration through action and safe practice in imagination.

**Stop point.** Review this design and the first separating test before any implementation. Any frozen reader, extra component or constructed fixture must name the question it resolves. Any new diagnostic has to lead back to the same integrated candidate or be explicitly parked.

## 9. Open decisions, in order (Claude, 17 December; for Codex's review)

Each is settled in discussion before the next; any test must name the question it answers (section 8's stop point).
One constraint throughout (the generality rule): what Classic validates is built in the form the rover needs; nothing
may rely on Classic's grid or 7×9 screen.

### 1. What experience AP1 learns from — proposed: persistent worlds with per-world laws

Ordinary Classic gives associative recall almost nothing to predict: it never changes its rules and starts a new world
every life, so the weights learn every rule, and the only hidden state tied to an earlier encounter is spatial or
recent (a place's contents, a sapling's age, creatures out of view, the time of day). Full Craftax supplies the missing
signal (per-life potion effects, persistent floors) but the user ruled it out on 12-17: the rover follows Classic, and
the migration would be a detour. Measured instead with support-v2's players, no model
([`20261217_persistent_world_laws`](../../artifacts/experiments/20261217_persistent_world_laws/RESULTS.md), d5b76411):

- **AP1's own corpus.** Lives average 317 steps (the expert's ε = 0.1 lives 668). Body clocks, drinking and zombie hits
  recur every few dozen steps (the belief's job). Rare consequences (a cow eaten, a kill, an arrow hit) occur in a third
  to a half of lives, the second a median ~80 steps after the first; the food cap hides the amount in 74% of cow meals.
  Ripe plants: 2% of lives, eaten a median 915 steps after planting.
- **A world that outlives a life** (on death: the body resets at the world's spawn; terrain, plants, time and light
  persist; creatures are cleared, as Classic treats them as transient — keeping them trapped random players at the
  spawn). In the expert's later lives 40% of cells entering view were last seen in an earlier life, and returns after
  more than 256 steps rise from 8% to 30% of entering cells (random player: 83%, under 1% to 4%); 64-96% of later
  frames show a cell an earlier life changed. Deaths are 87-99.6% to zombies, which roam: a death site rarely carries a
  cause tied to the place.
- **Laws that differ by world.** 21 numeric laws (food and drink yields, the four body clocks, creature damage,
  cooldowns and health, ripening time, day length, spawn chances) become per-world parameters; the patched game
  matches the package exactly under standard laws. Every value tested keeps the expert above the corpus's ε = 0.1
  player (a loose criterion: 2,146 vs 633 steps). Drawn together they halve the expert's lives (2,219 -> 1,185 steps,
  −2.4 achievements) and leave the noisier players' lives unchanged.

Why together: the laws belong to the world, so a law learned in one life (what cows give here) is needed in later
ones, after the body has died. Open: later lives are shorter (800 -> 523 -> 342 steps for the expert; not night starts
or creatures at the spawn; untested: depletion near the spawn); the expert ignores the laws (fine for AP1, which learns
by prediction; AW1 would imitate a law-blind player); comparison with world 1 holds only on first lives under standard
laws, so evaluation keeps such worlds; cost: respawn and per-world laws in the collector, a regenerated corpus
(support-v2 took 1.7 h), multi-life evaluation panels.

### 2. The unit of revision and the encounter trace (section 4)

- **First question, raised by decision 1: what resets at respawn.** The stores persist with the world. Whether the
  belief, the record and the temporal cache reset with the body decides what can cross a death: resetting the belief
  makes memory the only bridge (the cleanest teaching signal); the memory note's principle is to reset only what
  actually changed.
- **Evidence so far.** The stores are World-T3's least squares keyed by pose, with no forgetting: order-invariant by
  construction (a reason they were chosen on 11-28), so a pose seen before and after a change returns a blend. On S1's
  310 witnessed-change returns the learned read's weight on pre-change evidence is about 0.17 on poses that never saw
  the change and 0.11 on old frames inside poses that did (a proxy: `20261217_learned_place_read/stale_mass.py`).
  Against the empty-read control the read rescues 134 cells, harms 4, and 50 are wrong either way; of 54 errors, 29
  redraw the previous terrain, 19 of them also without the read (Codex, `run/witnessed_returns.csv`). On individual
  sightings, a learned gain on "new minus old" weights obstructed views .15 and real changes .83 without labels (Codex,
  `20261217_active_recollection`).
- **Candidates (to evaluate, not decided).** A revisable estimate keyed by the learned place code (the route already
  matches cells across poses through it), not by a grid; the pose stores, with a time code in the key, as the
  separable encounter trace, so repeated visits stay apart (Howard and Kahana's temporal context model is the
  precedent); one write producing both, as one event identity (section 3, step 6).
- **Before proposing a form:** read Gated DeltaNet (arXiv 2412.06464), variable-direction forgetting in least squares
  (Goel, Bruce and Bernstein), Vector-HaSH's two-way binding and the temporal context model; then section 8's first
  test on world 1 (where stale evidence enters).

### 3. The path from retrieval into the belief, and its schedule (sections 3.4 and 6)

- **Today** Mamba reads only the percept and the record: `saccade/train.py` (`p1_losses`) scans the belief over the
  chunk before the memory-informed denoiser runs.
- **Verified write lag.** In `PlaceMemory.chunk` / `solve` (`saccade/model.py`), pending frame a holds chunk time
  a − window and is written at step a + 1, and frame j reads only writes with a + 1 <= j: a read at frame t depends on
  frames up to t − 5 (window + 1, the lag the route uses).
- **So an exact schedule exists** if the belief takes a learned summary of the store read itself, not the denoiser's
  output for frame t: blocks of five frames, Mamba stepping frame by frame inside a block (a query conditioned on the
  prior belief is allowed), one denoiser pass per block, about 13 passes per 64-frame chunk and 52 per 256. It is not
  an approximation, so it can be both the causal reference and the implementation. Reading the denoiser's own output
  for frame t instead makes every frame sequential (64 passes per chunk). To profile on world 1 before deciding.
- **Open:** the null read and source information (a repeated recollection must not count as new evidence); section 3's
  post-glimpse access needs the same dependency analysis; persistence across respawn (decision 2).

### 4. The eye's delayed credit (section 5)

- **Known.** Through the belief, earlier learned looks matter as much as the current one: expected deaths 45.9 with
  uniform looks throughout, 63.9 / 65.5 with one of the two learned, 74.3 with both, against 84 real
  (`20261216_prospective_choice`). Through the stores, a forced earlier sharp look at a site seen again later lifts
  correct drawing on return from 90.2% to 91.4%, all through the store read (the transplant reproduces it); a blurred
  look at the same place gives 91.2%, so where the write lands is most of it. The published eye covers that last
  opportunity 10.6% of the time against 9.5% for uniform looks (inconclusive). Under the current teacher, giving the
  look head earlier frames or the place read changes nothing (`20261217_active_recollection`).
- **To measure before choosing horizons** (section 5's fork and replay): at sampled sites fork two sharp crops, replay
  the real suffix with later looks yoked, and score later evidence and outcomes at increasing delays, separating the
  belief path from the store path by transplanting each. In persistent worlds the store path spans lives, so the
  delays that matter can exceed any replay suffix; the measurement says how much credit a bounded teacher can see.
