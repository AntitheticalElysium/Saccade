# Saccade · The eye, memory and belief

**Memory design revised 21 December 2026** (user and Claude), for Codex to review and test. The experience and
eye sections are unchanged from the design of 18 December. The running recipe is in [AGENT.md](AGENT.md); its
decision 6 describes the place memory in the code today, which changes only when this design passes its tests.

## Memory in one paragraph

One store per world holds the agent's own experience, one entry per step, written in the codes the agent used at
that moment. Every part that needs the past reads it with the same operation, asking its own question. Each part
learns what to ask and how to use the answer from the objective it already has. How strongly an entry is written
and how fast it fades for each reader are learned too. No game fact or rule decides what is kept or found.

```text
  step t: sensed tokens · look · motion · action · observed outcome · Mamba's state after the step
                                   │ write, with a learned strength
                                   ▼
                         one store per world  (fades for each reader at its own learned rate)
                                   │ one read operation, causal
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
3. **One operation, many questions.** Every consumer uses the same attention read over the same entries and
   learns its own query, key and value projections. Keys are per consumer: one shared address made predictions
   at changed places 13.4% worse (12-20 pilot).
4. **Learned, never ruled.** What is written strongly, what fades, what is found and what it means are learned
   through existing objectives. No new training signal, recall task, game fact or recency rule enters the agent.
5. **Legible from the first read.** A read learns its output side first, so its first, diffuse reads must already
   carry signal. Each field is stored in the code its users already have. Raw evidence and freshly learned codes
   failed for this reason (the 12-21 row below).
6. **Distinguish sensing, recalling and imagining.** Dreams read private copies and never write factual entries.
   One observation read twice is not two pieces of evidence.
7. **Present from the start.** Memory develops with the agent in AP1, as the hippocampus matures through use. It
   is not added to a trained world.
8. **Test the need.** Before attributing a failure to architecture, establish that the experience demands the
   skill, the evidence is accessible, the loss rewards its use and credit reaches the relevant weights.

## What an entry holds

One entry per world and step, written once the step's evidence exists:

- the sensed periphery tokens, the glimpse with its fixation, and lighting;
- sensed motion and the learned place code;
- the action taken;
- the observed reward and termination, in the categorical code the reward head predicts. This field is a
  scaffold for testing; it is removed once Mamba learns the outcome from its own stored state (user, 21 December);
- Mamba's state after the step, which already carries the outcome because reward and termination enter its input;
- time, life and the write strength.

There is no belief-at-encoding field and no event type. On death, commit pending entries and reset the body,
recent attention, S4D record, Mamba, action and intention. Keep the store and the weights, and signal the
discontinuity. A new world starts a new store. A dream reads a private overlay.

## Memory operations

**Write.** Every step appends one entry. Its strength `s = sigmoid(a + w·h)` comes from the writer's state `h`
(Mamba after the step) and is shared by every reader, like salience at encoding. `a` starts high (`s ≈ 1`), so
the store begins as plain attention. Later reads inside the training chunk send gradients to `w`; older entries
are detached, and the shared weights carry what was learned.

**Read.** Consumer `c` asking at step `t` scores every eligible entry `i` (observed through `t−5`, or from an
earlier life):

```text
score(c, t, i) = q_c(t) · k_c(i)  +  log s(i)  +  Σ over u from i+1 to t of log f_c(u)
answer         = Σ_i softmax(score)_i · v_c(i)
```

- Strength and forgetting reweight entries. They cannot switch a read off. An explicit empty answer is a
  separate option, kept only where it helps: the denoiser's reader works with one; Phase 3's reader closed with one.
- **Denoiser:** one query per cell. Its key draws on the place code, and its value is that cell's tokens.
  Restricting candidates to the same place stays as a shortcut for cost.
- **Mamba:** one query per step from its residual stream before mixer 4. Its value can draw on any field,
  including its own stored state and the observed outcome. Whether the percept or the action token asks is open;
  the two were equal within noise.
- **Later:** the eye, the motor (value from the action field) and the value function (returns, in AL1).
- Where a consumer's key is fixed at writing, the normalized kernel form of the same read can be kept as an
  associative table (8 × 256 for the outcome read, equal to the row read within 9 × 10⁻⁸).

**Forget.** Each consumer has a forget gate `f_c(u) = sigmoid(b + u_c·x_c(u))` computed from its own stream at
every step, as in the Forgetting Transformer. An entry fades by the product of the gates since it was written. `b`
starts high (`f ≈ 1`, no forgetting). Recency is learned this way instead of ruled: a reader that needs the newest
sighting at a changed place can learn steep decay, and one that counts outcomes across lives can learn none.
A forget gate shifts every older entry equally against newer ones, so it cannot single out one stale place among
equally old entries; only keys or per-entry strength can. Whether strength and forgetting together resolve the
change-versus-obstruction conflict of Phase 2 is untested: a fixed decay alone trades one for the other (Codex,
[age](../../artifacts/experiments/20261221_shared_memory/age.json)).

**Consolidate.** Deferred while worlds hold at most 5,000 entries. For the rover, replay re-encodes old entries into
current codes, compact summaries replace old rows, and deletion follows strength and forgetting.

**Cost.** One scalar per entry, two small linear layers per consumer and two additions per score.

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
- Strength is set at encoding by novelty, arousal and nearby strong events
  ([Lisman & Grace 2005](https://itb.biologie.hu-berlin.de/~kempter/Hippocampus_Journal_Club/Articles/lisman05.pdf),
  [McGaugh 2004](https://pubmed.ncbi.nlm.nih.gov/15217324/), [Frey & Morris 1997](https://www.nature.com/articles/385533a0.pdf)).
  Forgetting is active ([Davis & Zhong 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5657245)).

**Prior work.** No published system combines all of this in a world-model agent. Each part has a precedent:
- [MERLIN](https://arxiv.org/abs/1803.10760): one memory of the agent's own latent state, written every step and
  read by the world model (three keys) and the policy (one key), each trained only by its own loss. Later
  consequences are added to earlier rows. It has no learned strength or forgetting.
- [Forgetting Transformer](https://arxiv.org/abs/2503.02130): a learned forget gate inside softmax attention.
  [Expire-Span](https://arxiv.org/abs/2105.06548v2): a learned lifespan per memory.
- [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [Titans](https://arxiv.org/abs/2501.00663) and
  [MemoWM](https://arxiv.org/abs/2610.10778): write strength from surprise, or from what the model cannot predict.
- [Generative Agents](https://arxiv.org/abs/2304.03442): one memory stream for all behaviour, retrieved by relevance,
  importance at writing and recency, with hand-set weights.

A capability enters `saccade/` once an arm shows that it costs nothing, within a declared tolerance, where it
isn't needed, and that it can be used when the need exists. It does not have to show that current data needs it.
An explicit graph between entries, selective writes and a separate search are hypotheses for AL1 and the rover.
Keep the four-store learned blend as a reference until the new read replaces it.

## Experience

Use persistent Classic worlds. Terrain, plants, laws and time survive respawn. Reset all transient
creature and projectile state, including health, and exclude the former body from spawn occupancy.
Keep standard laws as the reference and vary water, cow and ripe-plant yields for the initial variable
condition. Reserve all 21 laws for stress testing. Do not give the agent the laws.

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
| 5 · This design | For Codex to predeclare and run. (1) One store read by the denoiser and Mamba, trained together, against each alone: neither loses beyond a declared tolerance, and each keeps its gain on Phase 2's revision test and the cross-life outcome forecast. (2) Mamba's value from its own state alone, and with the observed outcome. (3) Write strength and forgetting from their neutral start: no cost where unneeded; on Phase 2's change and obstruction cases, against the stick-breaking heads. (4) From scratch in AP1: intact, denied and earlier-lives-cut reads at every 2.56M frames. |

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
