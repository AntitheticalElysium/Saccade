# Saccade · The eye, memory and belief

**Design agreed 18 December 2026.** The running recipe is documented in [AGENT.md](AGENT.md).
This is the design for the next AP1. Each phase tests one requirement before we train the whole agent.

## Principles

The whole agent remembers. Its senses determine what evidence it acquires. Experience persists in a shared
store. The world, belief and eventually the policy learn when to use it. Learned weights carry general
knowledge across worlds.

```text
  earlier experience ──► shared history ◄── actual observation and consequence
                               ↕                              ▲
                     learned request and read                 │
                               ↕                              │
         world · belief · eye · later, motor and value ──► look and act
```

1. **Share experience.** Keep encounters individually accessible. A later observation can change what the
   agent expects without erasing what happened earlier.
2. **Preserve the source.** Distinguish sensing, recalling and imagining. Reading one observation twice
   gives no additional independent evidence.
3. **Learn access, both ways.** A request comes from the consumer's available state. The response may be
   empty. The answer changes that state, and a later layer or step can ask again using what was retrieved.
   The belief at encoding is stored with each encounter as part of its address, so what the agent knew,
   including what it had recalled, shapes how the encounter is found later. Later consequences are attached
   to the encounter that preceded them. Recall and imagination never rewrite stored evidence.
4. **Let use develop.** Learn from the consequences of predictions, looks and actions. The experiment
   measures revision, association and rejection of misleading evidence. No game facts or rules for what
   deserves attention go into the agent. Each part trains only on its own task. No question is manufactured
   for it: the world is not trained to recall an earlier state on cue. Recalling a particular encounter is
   taught by the consumers that need it and serves as a diagnostic elsewhere.
5. **Test the need.** Before attributing a failure to architecture, establish that the experience demands
   the skill, the evidence is accessible, the loss rewards its use and credit reaches the relevant weights.

## What persists

Keep one ordered history per world. Preserve the reduced periphery, the one actual sharp crop, fixation,
lighting measurements, sensed motion, time and continuity. Link an executed action to its observed outcome
when that outcome arrives. Each field becomes readable only after it exists. World and episode identifiers
control isolation and scoring. They cannot identify the answer for the learner.

Store the belief at encoding with each encounter as its context. The learned key decides how much to use
it, so giving it does not make it mandatory. Addresses, contexts and estimates are interpretations.
Rebuild them when their source or encoder changes, or track their version. Keep the original evidence
recoverable. The [sensor replay check](../../artifacts/experiments/20261218_memory_contract/EVIDENCE.md)
gives the exact reference for Classic.

On death, commit the terminal evidence and pending writes. Reset body, recent attention, S4D record,
Mamba, action and intention. Keep the world's history and weights. Signal a discontinuity and handle
uncertain relocalization explicitly. A new world starts with separate history. Dreams use private copies.
Imagined observations never become factual evidence or world-training targets.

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

## Starting architecture

Retain the learned spatial code, spatial RoPE, recent attention and record. We give the agent
capabilities and let need decide their use:

- independently encoded encounters with shared keys and values. Keys are learned from the encounter's
  content, time, where the cell was seen and the belief at encoding;
- requests from each consumer's own state, so each request sets its own sharpness. The whole request,
  including how much it relies on the stored belief, comes from that state. The current belief reaches it
  through the consumer's normal inputs, not as a separate input, so a request can turn the belief down to
  nothing;
- several heads, both softmax and stick-breaking (the most recent entry that the request accepts takes
  the mass first), each with an empty answer;
- a later request that can depend on an earlier answer. Earlier stages can make information available
  to later consumers.

A capability enters `saccade/` once an arm shows that it costs nothing, within a declared tolerance, where
it isn't needed, and that it can be used when the need exists. It does not have to show that current data
needs it. The candidates for a read are
the sightings matched to the same place. That is a shortcut for cost: the target is the location code
inside the learned key, so retrieval can cross places and survive drift in position.

Keep the four-store learned blend as a reference. A maintained map, explicit links, selective writes,
compression and a separate search are hypotheses about behaviour or speed. Require measured benefits
before adopting them. Keep field availability, reset and gradient behavior identical when comparing implementations.
Check a one-step causal reference before accelerating it. Carrying a value across a detached boundary does
not imply credit to its original write.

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

Predeclare tests and controls. Keep learning and scoring separate. A supplied answer, a fitted probe or
an artificial comparison can locate a failure. State exactly what remains untested. Stop to discuss
findings that challenge the design.

Then compare the integrated AP1 from scratch with world 1. AW1 adds imitation and measures acuity
(sharp versus blurred at the same position) and allocation (two different sharp looks), initially with
zero action weight in eye learning. AL1 tests independent decisions, return and qualified dream practice.

[Experience and resets](../../artifacts/experiments/20261217_memory_design_review/DECISIONS.md) ·
[Biological motivation](../../artifacts/experiments/20261218_association_audit/RESEARCH.md) ·
[Shared access](../../artifacts/experiments/20261218_shared_store_review/DISCUSSION.md) ·
[Association and reversal](../../artifacts/experiments/20261218_association_factorial/RESULTS.md)
