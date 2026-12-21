# Saccade · The eye, memory and belief

**Memory design revised 21 December 2026** (user and Claude), tested by Codex and canonical in `saccade/` since
22 December ([AGENT.md](AGENT.md) decision 6 gives the exact form). It has not been trained from scratch yet: the next
AP1 does that. The eye section is unchanged from the design of 18 December.

## Memory in one paragraph

One store per world holds the agent's own experience, one entry per step, written once in the codes the agent used
at that moment. The memory keeps, binds, orders and serves. Every part that needs the past reads it with its own
learned question and its own reading of the answer, trained only by the objective it already has. What matters, and
how much an entry's age matters, is decided by each reader. No game fact or rule decides what is kept or found.

```text
  step t: sensed tokens · look · motion · action · observed outcome · Mamba's state after the step
                                   │ written once, never re-weighted
                                   ▼
                  one store per world: ordered, timestamped, causal, never decays
                                   │ one read interface; each reader its own kernel
        ┌──────────────────┬───────┴──────────┬────────────────────────┐
     denoiser        Mamba, mid-stack       eye, later        motor and value (AW1, AL1)
        each with its own query, key and value projections, trained only by its own loss
```

## Principles

1. **The whole agent remembers.** Memory is a faculty, not a subsystem with rules for its users. Complex use
   comes from how the parts interact with one store.
2. **Store the agent's own codes.** An entry holds what the agent sensed and understood at that moment, in the
   codes it used then. It is lossy and improves as the encoders improve. Entries are not rebuilt when weights
   change: a world's store lives for about 40–80 training updates, and reads that kept their original keys worked.
   Exact raw data stays in the corpus and the simulator logs, for training and evaluation, outside the agent.
3. **One interface, many questions.** Every consumer reads the same entries and learns its own query, key and value
   projections. Keys are per consumer: one shared address made predictions at changed places 13.4% worse (12-20
   pilot). The similarity a reader uses can differ by job (below).
4. **Learned, never ruled.** What is found, how recent it should be and what it means are learned through existing
   objectives. No new training signal, recall task, game fact or recency rule enters the agent.
5. **Legible from the first read.** A read learns its output side first, so its first, diffuse reads must already
   carry signal. Each field is stored in the code its users already have. Raw evidence and freshly learned codes
   failed for this reason (the 12-21 row below).
6. **Distinguish sensing, recalling and imagining.** Dreams read private copies and never write factual entries.
   One observation read twice is not two pieces of evidence.
7. **Present from the start.** Memory develops with the agent in AP1, as the hippocampus matures through use. It
   is not added to a trained world.
8. **Test the need.** Before attributing a failure to architecture, establish that the experience demands the
   skill, the evidence is accessible, the loss rewards its use and credit reaches the relevant weights.

## What memory does, and what the readers do

**The memory** (agreed with the user, 21 December):
1. **Keeps** every step, written once in the agent's own codes. Nothing decays and no strength is applied.
2. **Binds** everything about one moment into one entry.
3. **Orders and links:** each entry's time, life and world boundaries, and the link from a moment to what followed.
4. **Serves:** causal access (a read at `t` sees entries through `t−5`, and earlier lives after a signalled death),
   one store per world, private overlays for dreams, never rewritten by recall or dreams.
5. **Later, when storage is limited (the rover):** compresses or drops entries, chosen by how much the readers have
   used them, as MERLIN overwrites its least-used row, with replay re-encoding old entries into current codes.

**Each reader:** whether and when to ask, what to ask, what counts as a match (its own key over any field, the
entry's age included), how sharply to select, how much recency matters, and how to use the answer.

**Recency and salience are not memory mechanisms.** A shared write strength and a forget gate per reader were
dropped on 21 December. Codex's fits gave them a small, inconsistent gain (+0.001 nats, one of three fits negative)
and learned strengths that disagreed across fits; a common decay cannot single out one stale place; and the outcome
stream gains nothing from forgetting (no time constant beats none by more than 0.0005 nats,
[recency](../../artifacts/experiments/20261221_memory_readings/recency.json)). Salience at encoding, if needed when
storage is limited, is recorded as a fact about the entry for readers to use, never applied as a weight.

## What an entry holds

One entry per world and step, written once the step's evidence exists:

- the sensed periphery tokens, the glimpse with its fixation, and lighting;
- sensed motion and the learned place code;
- the action taken;
- the observed reward and termination, in the categorical code the reward head predicts. This field is a
  scaffold for testing; it is removed once Mamba learns the outcome from its own stored state (user, 21 December);
- Mamba's state after the step, which already carries the outcome because reward and termination enter its input;
- time and life.

There is no belief-at-encoding field and no event type. On death, commit pending entries and reset the body,
recent attention, S4D record, Mamba, action and intention. Keep the store and the weights, and signal the
discontinuity. A new world starts a new store. A dream reads a private overlay.

## Memory operations

**Write.** Every step appends one entry. In training, the denoiser's part comes from the scored pass itself, so it is
computed at that frame's noise level. The level is stored with the entry as a fact and the reader adds its log to the
score; in life and dreams it is constant. This isn't write strength: nothing about the step's content or importance sets
it. The scored pass has already recalled, so an entry also carries some of what was recalled (the 12-22 row below).

**Read.** Consumer `c` asking at step `t` weighs every eligible entry `i` by its own similarity and normalizes:

```text
weight(c, t, i) ∝ similarity_c(q_c(t), k_c(i))        answer = Σ_i weight(c, t, i) · v_c(i)
```

- **Denoiser:** one query per cell; its key draws on the place code and the entry's age, and its value is that
  cell's tokens. Mixed heads, as in Phase 2 and the request-context run: softmax heads, and stick-breaking heads,
  where the newest entry the query accepts takes the weight first
  ([Tan et al. 2025](https://arxiv.org/abs/2410.17980)). Stick-breaking is recency gated by content, inside the
  reader; it added 5.7 and 4.8 points on revision; its cost behind obstructions is unresolved (lower bound −1.43).
  Restricting candidates to the same place stays as a shortcut for cost.
- **Mamba:** one query per step from its residual stream before mixer 4, with the normalized positive kernel
  (eight channels): with Mamba's own stored state as the value it beat softmax clearly (4.5% against 0.7% over no
  history, Codex). Its value can draw on any field, including its own stored state and the observed outcome. Whether
  the percept or the action token asks is open; the two were equal within noise. The kernel read can be kept as an
  associative table (8 × 256 for the outcome read, equal to the row read within 9 × 10⁻⁸).
- **Later:** the eye, the motor (value from the action field) and the value function (returns, in AL1).
- An explicit empty answer is an option per reader, kept only where it helps: the denoiser's reader works with
  one; Phase 3's reader closed with one.

**Time.** The store keeps each entry's time; each reader decides what to do with it. The denoiser has a learned clock on
log age, so its resolution falls with age as the brain's time cells' does
([Cao et al. 2022](https://elifesciences.org/articles/75353)). Mamba's reader has none, which makes its read an exact
8 × 256 table at constant cost.

**What is stored today.** Only what the two readers use, with position, life, world, noise level and time. The full entry
above is the design; the corpus keeps the raw frames, and a new reader (the eye, the motor) adds the field it needs.
Codex's version also archived every sensed field on the CPU; nothing in AP1 reads it.

**Cost.** No mechanism beyond the reads: each reader's projections and heads. Codex projects AP1 at 13.4–13.8 h on a half
original, half persistent mixture, and 14.4 h if the draw is all persistent and heavy. The canonical trainer runs at the
same speed. Longer worlds cost more, so the corpus's world length sets the margin under 14 h.

## One step

- **Predict.** Use legitimate history, the preceding action and available motion. The physical prediction
  cannot see its own answer or a clean current glimpse. The ordinary long-memory read at step t sees
  observations through t−5. The recent window covers the intervening steps.
- **Look.** Awake, use the real periphery. In a dream, generate the periphery first. The eye uses available
  world features to choose one crop. No candidate sees its own sharp evidence before selection.
- **Correct.** After the crop, a refined retrieval may help the belief. Commit one corrected observation
  update. Preserve the actual observation separately from the interpretation.
- **Act.** Consume the logged action in AP1, and later the selected action. The current action cannot
  appear in the inputs used to predict it. A look or action changes the next experience.

## Why this form

**Biology.**
- An index binds what each region sensed at one moment; recall reinstates each region's content
  ([Teyler & Rudy 2007](https://experts.colorado.edu/display/pubid_53637),
  [Wheeler et al. 2000](https://pmc.ncbi.nlm.nih.gov/articles/PMC27159)). Keys sit in the medial temporal lobe and
  values in neocortex ([Gershman, Fiete & Irie 2025](https://arxiv.org/abs/2501.02950v2)). Each system also forms
  memories of its own ([Squire 2004](https://pubmed.ncbi.nlm.nih.gov/15464402/)).
- The brain stores processed codes, not raw input. Codes drift and memories transform
  ([Ziv et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3784308),
  [Moscovitch et al. 2016](https://pubmed.ncbi.nlm.nih.gov/26726963/)). Infant memory is lossy and matures through
  use ([Travaglia et al. 2016](https://pubmed.ncbi.nlm.nih.gov/27428652/)).
- Recency comes mostly from the retrieval cue: the context used to recall drifts over time, so recent memories
  match it better, without traces fading ([Howard & Kahana 2002](https://people.bu.edu/marc777/docs/HowardKahana02-JMP.pdf)).
  Everyday forgetting is attributed to interference ([Wixted 2004](https://cenl.ucsd.edu/Jclub/Wixted_2004.pdf)),
  and "lost" memories are often stored but inaccessible ([Ryan et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC5583719)).
  Active forgetting ([Davis & Zhong 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5657245)) and salience at encoding
  ([McGaugh 2004](https://pubmed.ncbi.nlm.nih.gov/15217324/)) exist as maintenance and as neuromodulatory signals from
  predicting systems. Forgetting helps decisions where environments change
  ([Richards & Frankland 2017](https://public.3.basecamp.com/p/8vUmWMnbvEhA5bz7X7qSaEkS/attachments/33022474-9435-11ee-9030-82252566b7e4/download/persistence-transience-memory.pdf)),
  so its use depends on the job and the world.
- Within the hippocampus one pathway separates patterns to keep distinct episodes and another overlaps them to
  extract regularities ([Schapiro et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075/)): the sharp
  spatial read and the pooling outcome read.

**Prior work.** No published system combines all of this in a world-model agent. Each part has a precedent:
- [MERLIN](https://arxiv.org/abs/1803.10760): one memory of the agent's own latent state, written every step,
  unweighted, read by the world model (three keys) and the policy (one key), each trained only by its own loss and
  setting its own sharpness. Later consequences are added to earlier rows. Nothing decays; when the memory is full,
  the row its readers used least is overwritten.
- [DNC](https://deepmind.google/blog/article/differentiable-neural-computers): the controller decides what is
  written and freed; the memory tracks usage and the order of writes.
- [Stick-breaking attention](https://arxiv.org/abs/2410.17980): the most recent high-scoring entry takes the
  weight first, with no position encoding. [Linear attention](https://proceedings.mlr.press/v119/katharopoulos20a)
  is the positive kernel and its associative table.
- Considered and not adopted on 21 December: learned forget gates
  ([Forgetting Transformer](https://arxiv.org/abs/2503.02130), [Expire-Span](https://arxiv.org/abs/2105.06548v2)) and
  write strength from surprise ([Titans](https://arxiv.org/abs/2501.00663), [MemoWM](https://arxiv.org/abs/2610.10778)).

A capability enters `saccade/` once an arm shows that it costs nothing, within a declared tolerance, where it
isn't needed, and that it can be used when the need exists. It does not have to show that current data needs it.
An explicit graph between entries, selective writes and a separate search are hypotheses for AL1 and the rover.

## Experience

Use persistent Classic worlds. Terrain, plants, laws and time survive respawn. Reset all transient
creature and projectile state, including health, and exclude the former body from spawn occupancy.
Keep standard laws as the reference and vary water, cow and ripe-plant yields for the initial variable
condition. Reserve all 21 laws for stress testing. Do not give the agent the laws.

**Home stays clear.** Classic respawns on the nearest free cell to home, so an occupied home shifts the next life by
about one cell without the agent sensing it (376 of 6,467 later lives, every one with home occupied). Nothing can be
placed on the home cell in the new corpus, so every life starts at the same place. It is a rule of the world, not a signal
to the agent, and simulator positions stay in the logs for evaluation only. Correcting drift from landmarks waits for the
rover, whose drift is continuous.

For the full corpus, preserve player shares by transition, separate entire worlds across splits and
retain a standard first-life panel. Budget, world length, mixture and the case for regional variation
remain open. Compare world-level inference against a small cross-life context. A global constant or a
location statistic can solve some questions without retrieving a particular event.

## Eye and learning

Keep the current acuity and predictive eye. Give equal weight to visual and joint reward/continuation
credit. Teach continuously in shadow, start uniform, then use 80% learned looks after qualification and
the learned distribution in use. Compare with uniform and the incumbent on their own histories. Rebuild
rehearsal and calibration under a coherent model version. Track exposure separately from objective weights.

After memory helps reproducibly, compare two feasible sharp looks at one real moment. Replay the same
actions and subsequent observations with matched noise and separate writes, retrievals and beliefs.
First hold later looks fixed, then allow them to change. Score delays 1–4, 5–8, 9–32, 33–64 and beyond,
including later lives for sensory prediction. Motor returns end at death.

## How we decide

| Phase | Required evidence |
|---|---|
| 1 · Locate the error | [Completed](../../artifacts/experiments/20261217_phase1_evidence/RESULTS.md). Old-only viewpoints and mixed values both contributed stale evidence. |
| 2 · Memory in the world | [Partial pass](../../artifacts/experiments/20261218_phase2/RESULTS.md). The world revised current predictions across views, 14 points above the four-store blend. Its softmax-only reader still trailed the newest sighting by 13.5 points: its weight on new evidence followed their share of sightings. The world's present task never needs a particular earlier visit, because the newest clear sighting is right by construction, so encounter recall is reported, not required. [Capability reader](../../artifacts/experiments/20261218_capability_reader/RESULTS.md), same locked test: +2.95 over Phase 2's reader, which narrowly fails its 98⅓% bound [−0.24, +6.14]; all guardrails pass. The stick-breaking heads added 5.7 points. The belief at encoding, added to shared keys without a gate from the request's state, cost 7.1 points and gave no recall. Without it the reader reaches 77.7% on changes (newest 81.2%), keeps 96.9% behind obstructions (newest 88.5%) and lowers ordinary-frame error below the blend, as the plain mean also does. [Request-context run](../../artifacts/experiments/20261218_request_context/RESULTS.md), 96 fresh worlds, no rehearsal, the whole request from the reader's state: +11.0 over Phase 2's reader (locked pass); the belief at encoding costs nothing within 1 point against the same reader without it (pass, at the bar on changes), though the trained reader keeps the belief term (withholding it at test gains 1.5 points). Use of the belief was not shown: the rehearsal control taught neither arm to recall, so it cannot separate an unusable belief from an unlearnable need, and under that unmet rehearsal the belief arm lost 5.7 points of revision. Stick-breaking heads +4.8 without the belief; removing rehearsal +3.0. Newest still leads where updated sightings are under 5% (−6.3), and the learned output projections write the awake appearance into sleep onsets, because reader training excluded every stationary frame ([audit](../../artifacts/experiments/20261218_request_audit/RESULTS.md)). Stick-breaking's cost behind obstructions is unresolved (lower bound −1.43). |
| 3 · Memory in belief | Allow one recall, deny subsequent access and isolate lasting effects through Mamba. Test calibration and repeated recall. Judge recall of particular encounters here, where the belief can need it. [First run](../../artifacts/experiments/20261218_memory_in_belief/RESULTS.md), packed with the Phase 2 fix (Mamba fine-tuned under AP1's own losses, one read before mixer 4, zero-initialised projection, 1,800 updates, 96 fresh worlds): no use learned. Read on, off, shuffled, and the informative earlier-life transition forced into every head agree within 0.1 point, on the panels and on Codex's 752 cross-life counters. Early on every head read, half the weight on earlier lives; by update 600 the two softmax heads and one stick-breaking head had closed and the other copies the newest readable transition (97.3% over all 96 worlds, Codex's audit). Continued Mamba training alone cost 2.0 points on the cross-life counter and raised sleep-onset error. The world's reader trained on every frame cut the sleep-onset overwrite by 27% (still 2.6× the empty read) with revision intact. |
| 4 · Memory and gaze | Change the earlier memory and measure the next look. Change that look and measure its later benefit through the actual write and read. |
| Memory content, 12-19 to 12-21 | Codex's outcome read on Mamba's forecast features beat a matched fit by 12.6% ([results](../../artifacts/experiments/20261221_ap1_decision/RESULTS.md)). Two thirds of the gain is on damage: mostly a per-world estimate of how dangerous life is, from the player and the damage law; learned addressing adds about 10% ([readings](../../artifacts/experiments/20261221_memory_readings/readings.json)). Phase 3's value projection never trained: its reward column grew late, after the heads had closed. Codex's matched factorial inside Mamba, preliminary and one seed, each against its own no-memory fit: outcome categories 0.1291 against 0.1413; Mamba's own post-step state with a learned reading 0.1316, about 80% of that gain; a plain softmax over rows 0.1303; keys from sensory content and action 0.1303; Phase 3's reader with raw evidence 0.1564 and with outcome categories only 0.1437, both worse than none; learned codes of reward and termination and sensory content alone, no gain ([study](../../artifacts/experiments/20261221_shared_memory/PLAN.md)). The trained read grouped steps by what follows: moving, danger, achievements, going to sleep ([organization](../../artifacts/experiments/20261221_memory_readings/organization.json)). |
| 5 · This design | Asked for: (1) one live store read by the denoiser (softmax and stick-breaking heads) and Mamba (positive kernel, learned value from its own post-step state), trained together with the world and Mamba under ordinary losses, against each reader alone; neither loses beyond a declared tolerance, and each keeps its gain on Phase 2's revision test and the cross-life outcome forecast in all four law conditions. (2) Mamba's value from its own state alone, and with the observed-outcome scaffold. (3) Equal writes, entry age available to both readers' keys. (4) Spatial revision, obstruction, sleep onsets, ordinary frames, denied and misleading memory, the visual guard, cost and exact resume. (5) From scratch in AP1: intact, denied and earlier-lives-cut reads at every 2.56M frames. **[Compatibility passed on a continuation](../../artifacts/experiments/20261221_phase5/RESULTS.md)** (Codex, 12-21). The run continued the law-control parent of world 1 with pretrained readers: 411 updates on the first 768 steps of 216 balanced worlds, perception and eye frozen. It tests sharing, not development; (5) is untested. Mamba stores its layer-3 command state as the key and its layer-3 view of the next step as the value. Spatial entries come from a separate unweighted pass at 7/8 signal. Results: both readers together match the spatial reader alone on revision (82.34%, the same 576 cases) and the belief reader alone on the forecast (0.14519 against 0.14527, 3.3% better than spatial only). No interference and no synergy: two copies of the store would score the same, so one store rests on simplicity. The outcome scaffold adds nothing (+0.00009 nats): remove it. The one-step misleading-belief test failed. On 48 new roots, cutting earlier lives costs 0.0042 nats and permuting them within lives 0.0005: mostly what kind of world this is, about a tenth binding, no single-event recall. Mixed against softmax-only heads: +2.39 points on changes, −0.65 behind obstructions (lower bound −1.56, inside the predeclared 2 points, not the earlier 1) and +0.95% ordinary-frame error [0.07%, 1.92%]. Mamba's learned age exponent ended at 0.0037 (unused); its age-free kernel spreads weight by age as a uniform read would, within 3% per age bin ([reading](../../artifacts/experiments/20261221_memory_readings/recency_kernel.json)). The continuation itself cost 2.30 revision points against the parent, equally with the spatial reader alone (world −1.30, reader −1.13); a quarter learning rate left −1.74. Sleep: average unresolved, rare bad draws, keep the S1 tail check. Exact resume across the 64→256 switch and 201 deaths after pinning seven Mamba-3 kernel configurations. Untested: reads across fields (each reader read only its own), dreams. **The prerequisites it left:** (a) a respawn frame without simulator positions: the inherited eligibility flag used the true respawn, cutting 376 of 6,467 later lives (5.8%) from earlier-life spatial reads. Settled by the clear home cell (Experience), to be built with the corpus. (b) Full AP1 under 14 h, (c) a faster spatial scan, (d) pinned kernels in the resume contract and (e) replacing the four stores: done 12-22, next row. (f) The from-scratch checks of (5) inside AP1: open. |
| Runtime and canonical form, 12-22 | [Codex's runtime study](../../artifacts/experiments/20261221_memory_runtime/RESULTS.md) and [the canonical code](../../artifacts/experiments/20261222_memory_canonical/README.md). **One-pass writer,** matched 411-update fine-tunes against a separate clean pass: changed places +0.56 [−0.35, 1.56], obstruction equal, 16% less time; ordinary error +2.30% [0.14, 5.46] on the first 192 targets (over the 1% guard) and −0.18% [−0.39, 0.03] on 3,072 added afterwards; sleep onsets +4.16% [−0.36, 10.48], unresolved. The old learned write strength made it worse (+2.02% periphery error against +1.39%). Echo: without recall while writing, +1.09 [0.65, 1.61] on changes, +0.16% ordinary error. **Time:** Mamba gains at most 0.022% of the forecast loss from any of four time codes; the denoiser loses 2.69 points on changes without its clock. **Table:** equal to the row read within 2.7 × 10⁻⁷. **Canonical against Codex's code** on his weights: reads and outputs within 0.3%, gradient within 0.5%. All of this is on continuations. Open: quality and time on the real corpus, learning from scratch, dreams, and whether the echo grows over a full run. |

Predeclare tests and controls. Keep learning and scoring separate. A supplied answer, a fitted probe or
an artificial comparison can locate a failure. State exactly what remains untested. Stop to discuss
findings that challenge the design.

Then compare the integrated AP1 from scratch with world 1. AW1 adds imitation and measures acuity
(sharp versus blurred at the same position) and allocation (two different sharp looks), initially with
zero action weight in eye learning. AL1 tests independent decisions, return and qualified dream practice.

[Experience and resets](../../artifacts/experiments/20261217_memory_design_review/DECISIONS.md) ·
[Biological motivation](../../artifacts/experiments/20261218_association_audit/RESEARCH.md) ·
[Shared access](../../artifacts/experiments/20261218_shared_store_review/DISCUSSION.md) ·
[Association and reversal](../../artifacts/experiments/20261218_association_factorial/RESULTS.md) ·
[Shared memory study](../../artifacts/experiments/20261221_shared_memory/BIOLOGY.md)
