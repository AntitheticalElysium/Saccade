# The belief owned by the request, trained on the world's own task · plan and locked tests

18 December 2026 · Claude, at the user's request (one run, the three agreed decisions) · Design
[466b753a](../../../saccade/design/EYE_AND_MEMORY.md) · Previous run
[capability reader](../20261218_capability_reader/RESULTS.md) (3c646e5e) · Settings: [config.yaml](config.yaml)

Written before any fitting and before any prediction on the fresh worlds. Nothing below changes after
training starts.

## The three decisions this run implements

1. **The request decides how much the stored belief counts.** The score of an entry for one head is
   q_s(h)·k_s(entry)/√16 + q_c(h)·k_c(belief at encoding)/√8. Both query parts come from the denoiser's
   hidden state h, so the request can scale the belief term down to nothing. The current belief reaches h
   through the denoiser's normal belief input. There is no direct belief input to the request (Codex's form;
   it implements the agreed decision without a separate gate).
2. **The world trains only on its own task.** No recall-on-cue rehearsal for the agreed reader.
3. **Acceptance rule:** a capability costs nothing, within a declared tolerance, where it isn't needed, and
   can be used when the need exists.

Adopted from Codex's review:
- the request-owned form;
- fresh held-out worlds;
- the softmax-only control without belief;
- separate removals of the incoming and the stored belief in the previous reader.

Not adopted: Codex's acceptance wording ("measurable benefit where experience demands it ... justify its
computational cost"). It would require a capability to show a benefit on current data, contrary to the agreed
principle, and the user placed cost after function.

## Readers, trained together per seed on identical present and cold-present requests

| Reader | Heads | Belief | Rehearsal | Question it answers |
|---|---|---|---|---|
| **request context** | 2 softmax + 2 stick-breaking | owned by the request | no | the agreed reader |
| no belief | 2 + 2 | none | no | does the belief cost anything where it isn't needed? |
| softmax, no belief | 4 softmax | none | no | do the stick-breaking heads help in this configuration? |
| request context, recall | 2 + 2 | owned by the request | yes | positive control: is the belief used when a need for it exists? |
| no belief, recall | 2 + 2 | none | yes | its control under the same need |

**Rehearsal for the two recall arms.** Four requests per update, Phase 2's share. The denoiser is cold and
receives the belief held just before the requested step through its normal input: the agent's state at that
moment, reinstated. No direct cue enters the reader. The other arms skip those requests, so they train on 12
requests per update.

**Evaluated alongside, without training:**
- Phase 2's reader;
- the capability reader and its no-belief arm (replication on fresh worlds);
- the capability reader with its incoming belief removed, its stored belief removed, and both removed
  (Codex's separation);
- the five references (empty, four-store blend, plain mean, newest, newest clear).

## Same as before, and checked

- **Unchanged:** Phase 2's corpus and training worlds, frozen AP1 world 1, candidates, values, injection,
  schedule, optimizer, seeds and statistics.
- **Training batches:** this loop reproduces Phase 2's first-world losses (0.0586 / 0.0583, 0.2127 / 0.2129,
  0.2400 / 0.2405 against the logged 0.0587 / 0.0583, 0.2131 / 0.2130, 0.2401 / 0.2406).
- **Evaluation:** Phase 2's reader and all five references reproduce bit-for-bit through this evaluation and
  data folder. That is 44 of 44 comparisons of hard labels and MSE on both validation worlds.
- **[Preflight](preflight.json):**
  - Gradients reach every weight of every arm.
  - A request-context reader whose belief request is zeroed gives exactly the no-belief reader's forecast
    (difference 0.0).
  - Changing everything after the forecast step changes nothing (0.0).

## Fresh held-out worlds

[fresh.py](fresh.py) ran Phase 2's own collect.py and encode.py, unchanged except for the output folder and
the batch count:
- keys 21826019–21826022 and rule seeds 21827019–21827022, never used before;
- 96 worlds (216–311): standard and variable laws, the same action-noise mix, the published AP1 eye;
- all of Phase 2's acquisition checks pass, and all 312 maps are distinct ([fresh_worlds.json](fresh_worlds.json)).

The cases come from Phase 2's selection, counted from scoring labels only: 576 first returns per change,
192 stable, 192 obstructed, 192 ordinary frames, 286 matched recall pairs and 384 broader pairs.

## Locked tests on the fresh worlds

Whole-world bootstrap, 10,000 resamples, Phase 2's generator. Seeds are averaged within a case.

**Primary.** Changes, two-sided 98⅓%, and the same sign in both seeds.

1. Request context − Phase 2's reader > 0.
2. Request context − four-store blend > 0.
3. Request context − empty read > 0.

**Guardrails.** One-sided 95% lower bound above −1 point:
- stable places and unrelated cells, against Phase 2's reader;
- stable places and unrelated cells, against the blend.

**Tolerance: the belief costs nothing where it isn't needed.** Request context − no belief. Each one-sided
95% lower bound must be above −1 point on:
- changes;
- stable places;
- obstructed places;
- unrelated cells.

The one-sided 95% upper bound of the ordinary-frame MSE difference must be below +1% of no belief's MSE.

**Tolerance under need.** The same five checks for request context, recall − no belief, recall.

**Usability: the belief can be used when the need exists.** Both answers correct on the matched pairs. Both
one-sided 95% lower bounds must be above 0:
- request context, recall − no belief, recall (both with the belief reinstated);
- request context, recall − the same weights with the stored belief withheld.

**Reported, descriptive 95%:**
- **Against newest:** changes, obstructed places, bright and dim light (split at 0.5), rare updates (updated
  evidence under 5% of sightings), previous-life changes, and Phase 2's panels.
- **Ordinary frames:** terrain, MSE and changed-cell MSE, against Phase 2's reader, the blend, the plain mean
  and newest.
- **Stick-breaking in this configuration:** no belief − softmax, no belief.
- **Rehearsal's effect:** each recall arm − its no-rehearsal twin.
- **Replication:** the capability reader's no-belief arm − Phase 2's reader, on fresh worlds.
- **Codex's separation:** the capability reader with incoming, stored, or both beliefs removed.
- **Causal checks for request context:** pre-change only, post-change only, chronology reversed against its
  sham, and the cold condition.
- **Use of the belief:** accuracy with the belief term withheld at test, the share of focus predictions that
  change, and the size of the belief and sensory terms in the score.
- **Recall:** all arms, the reinstated-belief empty read, exchanging the two encounters' stored beliefs, and
  forcing the requested encounter through the recall reader's values.

## What each outcome rules out

- **Primaries and guardrails pass.** The agreed reader beats Phase 2's on fresh worlds. This rules out that the
  previous run's gain came from an inspected test set.
- **Tolerance passes.** The request-owned belief no longer imposes itself, so the previous run's cost came from
  the direct belief input and the rehearsal pressure, not from having the belief in the key.
- **Tolerance fails.** A belief in the key costs revision even when the request can refuse it. The belief would
  then be the problem, not how it entered.
- **Usability passes.** The capability is used when a need exists, so it meets the acceptance rule.
- **Usability fails.** It is harmless but not shown usable, and does not enter `saccade/` yet.
- **Tolerance under need fails while tolerance passes.** Even a request-owned belief interferes once a
  competing need trains it.
- **Softmax without belief loses to no belief.** The stick-breaking heads carry revision in the final
  configuration.

## Limits

- A frozen world with new readers; joint training is untested.
- Two seeds and 96 fresh worlds.
- The place filter is a shortcut for cost.
- The belief is frozen AP1's.
- Recall is tested only with the requested moment's belief reinstated: a generous cue.
- No policy, eye or dream use is tested.
