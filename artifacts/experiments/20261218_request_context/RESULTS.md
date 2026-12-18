# The belief owned by the request, trained on the world's own task · results

18 December 2026 · Claude · [Plan and locked tests](PLAN.md) (69cc000e) · [Analysis](locked_tests.py) ·
[Estimates](results.json) · [Predictions](predictions.npz) · Frozen AP1 world 1, checkpoint 10 · **96 fresh
held-out worlds (216–311)**, collected for this run · Phase 2's harness, cases, noise and statistics

## Locked decisions

| Locked test | Estimate | Interval | Seeds | Rule | Result |
|---|---:|---|---|---|---|
| 1 · request context − Phase 2's reader, changes (576) | +11.02 | 98⅓% [+7.90, +14.32] | +9.29, +12.76 | lower > 0 | **pass** |
| 2 · request context − four-store blend | +26.43 | 98⅓% [+23.03, +29.98] | +24.96, +27.91 | lower > 0 | **pass** |
| 3 · request context − empty read | +40.45 | 98⅓% [+36.34, +44.36] | +38.98, +41.93 | lower > 0 | **pass** |
| Guardrail · stable (192) vs Phase 2's reader | +1.11 | one-sided 95% lower +0.33 | | > −1 | pass |
| Guardrail · stable vs blend | +4.10 | lower +2.60 | | > −1 | pass |
| Guardrail · unrelated cells (34,273) vs Phase 2's reader | +0.60 | lower +0.48 | | > −1 | pass |
| Guardrail · unrelated cells vs blend | +1.06 | lower +0.90 | | > −1 | pass |
| **Tolerance** · request context − no belief | see below | | | all five | **pass** |
| **Tolerance under need** · request context, recall − no belief, recall | see below | | | all five | **fail** |
| **Usability** · the belief used when a need exists | see below | | | both > 0 | **fail** |

**Tolerance, five checks** (request context − no belief; one-sided 95% lower bounds, bar −1 point):

| Check | Difference | Lower bound | Seeds |
|---|---:|---:|---|
| Changes | −0.22 | **−0.998** | +0.26, −0.69 |
| Stable | +0.07 | +0.00 | |
| Obstructed | +0.26 | −0.46 | |
| Unrelated cells | +0.06 | +0.02 | |
| Ordinary-frame MSE, upper bound relative to no belief | −0.6% | +0.61% (bar +1%) | |

The change check passes with no margin: −0.998 against −1.

**Tolerance under need** (the two rehearsal arms): changes −5.69, lower bound −7.14 (seeds −6.68, −4.69).
The other four checks pass: stable lower −0.13, obstructed −0.46, unrelated −0.18, MSE upper +0.95%.

**Usability** (both answers correct on 286 matched recall pairs, belief reinstated):
- request context, recall − no belief, recall: +0.09, lower −0.13;
- request context, recall − the same weights with the stored belief withheld: +0.09, lower −0.09.

## What the locked outcomes rule out

Each reading below follows PLAN.md's outcome map, with the competing explanation where one remains.

1. **Primaries and guardrails pass.** On worlds nobody had seen, the request-context reader beats Phase 2's
   reader by 11 points. The previous run's no-belief reader also replicates on these worlds: +8.27 over Phase 2's
   reader [+5.73, +10.96], against +10.03 on the old test set. The previous gains did not come from an inspected
   test set.
2. **Tolerance passes.** Belief at encoding in the key, with the whole request coming from the consumer's state,
   costs no more than 1 point anywhere it was measured. The plan read this as: the previous run's cost came
   from the direct belief input and the rehearsal pressure, not from the belief in the key. Two descriptive
   readings support that:
   - On the previous reader, removing the incoming belief recovers +6.99 [+5.64, +8.38]. Removing the stored
     belief recovers +2.71 [+1.48, +3.97].
   - The no-belief reader without rehearsal beats the previous run's no-belief reader by +2.97 [+1.84, +4.14].
     That reader trained on rehearsal with no cue at all, so this compares no rehearsal with that form of it.
     Within this run, rehearsal with the belief reinstated cost the no-belief reader 2.13.

   The pass has no margin, though. And the trained reader does not refuse the belief term where it isn't needed.
   Withholding the term at test improves changes by **+1.54 [+0.74, +2.37]**. The term's average size is about a
   third of the sensory term's (4.5 against 13.2), not zero. It costs little, and it is not switched off.
3. **Usability fails, and the test could not have passed.** Neither rehearsal arm learned to recall:
   - request context, recall: 0.22%;
   - no belief, recall: 0.13%;
   - the empty read with the same belief reinstated: 0.35%.

   Both put 0.3–0.4% of their attention on the requested encounter. The rehearsal loss fell from .26 to .17 in
   the first half of training, then stayed flat. The plan called the reinstated belief a generous cue. It was
   not enough to create a need either reader could meet. So this result does not show that the belief is
   unusable: the positive control never produced the need it was meant to create. By the plan, the stored
   belief stays out of `saccade/`.
4. **Tolerance under need fails while tolerance passes.** The plan's reading: even a request-owned belief
   interferes once a competing need trains it. The competing explanation is that the "need" was never met:
   - Exchanging two encounters' stored beliefs changes no recall answer.
   - Withholding the stored belief changes nothing that resolves.
   - In the recall arm, the belief term grew to 7.6, against 4.5 without rehearsal.

   So an objective the reader could not satisfy trained the belief term up, and revision paid 7.60 points
   [−9.87, −5.43] against the same reader without rehearsal. In the no-belief arm, rehearsal cost 2.13
   [−4.17, −0.06]. The interference is real. It is not shown to come from using the belief for recall. Telling
   these apart needs a need that a reader can actually meet.
5. **Softmax without belief loses to no belief.** On changes the gap is +4.82 [+3.43, +6.23], positive in both
   seeds (+1.74, +7.90). The stick-breaking heads carry revision in the final configuration. Where they aren't
   needed they cost:
   - ordinary terrain −0.13 [−0.24, −0.04];
   - obstructed places −0.39 [−1.63, +0.39];
   - ordinary-frame MSE −0.00013 [−0.00065, +0.00020].

   The point estimates are within 1 point. The one-sided lower bound on obstructed places is −1.43, though
   ([Codex's audit](../20261218_request_audit/RESULTS.md)). Under the tolerance rule, then, the heads' cost behind obstructions is
   unresolved, so they do not yet qualify. The heads also cut changed-cell MSE by 0.0102 [0.0059, 0.0149].

## Terrain correct, all readers (fresh worlds)

| Reader | Changes (576) | Stable (192) | Obstructed (192) | Ordinary cells (11,581) |
|---|---:|---:|---:|---:|
| Empty read | 39.0% | 76.8% | 72.4% | 95.30% |
| Four-store blend | 53.0% | 94.5% | 95.3% | 96.58% |
| Plain mean | 39.0% | 98.3% | 99.1% | 97.19% |
| Newest sighting | 79.9% | 95.2% | 86.6% | 96.77% |
| Newest clear sighting | 80.0% | 96.0% | 97.3% | 96.79% |
| Phase 2's reader | 68.5% | 97.5% | 96.9% | 97.00% |
| Previous capable reader (direct belief, rehearsal) | 71.1% | 98.3% | 98.4% | 97.07% |
| Previous no-belief reader (rehearsal) | 76.7% | 98.7% | 98.4% | 97.13% |
| **Request context** (2 + 2 heads, request-owned belief) | **79.5%** | **98.6%** | **98.6%** | **97.19%** |
| Request context, belief withheld at test | 81.0% | 98.7% | 98.3% | — |
| No belief (2 + 2 heads) | 79.7% | 98.6% | 98.4% | 97.13% |
| Softmax, no belief (4 softmax heads) | 74.9% | 98.2% | 98.8% | 97.26% |
| Request context, recall (rehearsal) | 71.9% | 99.3% | 98.6% | 97.22% |
| No belief, recall (rehearsal) | 77.6% | 99.3% | 98.5% | 97.24% |

**Against the newest sighting** (request context, descriptive 95%):

| Group | n | Request context | Newest | Difference |
|---|---:|---:|---:|---|
| Changes | 576 | 79.5% | 79.9% | −0.43 [−1.97, +1.09] |
| Obstructed | 192 | 98.6% | 86.6% | **+12.04 [+8.85, +15.69]** |
| Changes, bright (light ≥ 0.5) | 346 | 85.7% | 85.3% | +0.43 [−1.57, +2.43] |
| Changes, dim | 230 | 70.1% | 71.9% | −1.74 [−4.09, +0.52] |
| Rare updates (updated sightings < 5%) | 83 | 63.6% | 69.9% | **−6.33 [−10.86, −1.97]** |
| Previous-life changes | 209 | 80.9% | 82.3% | |
| Changed-cell MSE | 576 | .05150 | .06275 | **−.0112 [−.0197, −.0030]** |

On these worlds, the gap to newest on changes is unresolved, in bright and in dim light. On the old test set
it was −3.45 for the no-belief reader, concentrated in dim light. One gap remains resolved: where updated
sightings are under 5% of a place's sightings, request context trails newest by 6.3 points. It still beats
Phase 2's reader there by +6.63 [+1.14, +12.85]. This is the softmax share problem: a few new sightings
among many old ones. The memory predicts the sensory code better than newest, with 18% lower changed-cell MSE.

Phase 2's panels, changes (request context / newest): same 85.8 / 83.3, stale 74.4 / 71.9, passive
81.1 / 74.7, once 82.9 / 90.8.

## Ordinary frames

| Reader | Terrain | Full-frame MSE |
|---|---:|---:|
| Request context | 97.19% | .01748 |
| No belief | 97.13% | .01759 |
| Phase 2's reader | 97.00% | .01703 |
| Plain mean | 97.19% | .01643 |
| Newest | 96.77% | .01641 |
| Four-store blend | 96.58% | .01798 |

- **Terrain:** request context is +0.19 over Phase 2's reader [+0.05, +0.33] and +0.62 over the blend. It ties
  the mean (+0.00).
- **MSE:** every difference among the learned readers, the mean and newest is unresolved, with wide, skewed
  intervals. For example, request context − Phase 2's reader is +0.00045 [−0.00082, +0.00266], and − mean is
  +0.00105 [−0.00047, +0.00351]. Codex's correction holds here too: the plain mean beats the blend
  (−0.00155 [−0.00222, −0.00094]), and no learned reader is shown to beat the mean.

**One frame dominates the MSE means** (post hoc; [diagnose.py](diagnose.py) `frame`). World 273, step 3474,
light 0.27:
- Every reader built on my head design fails it: request context .191, no belief .219, softmax-only .260,
  the recall arms .13–.14, the previous capable reader .152, the previous no-belief reader .170.
- Phase 2's reader scores .0098, the empty read .0087, the statics .009.
- The errors spread over 51–63 of 81 cells; Phase 2's reader and the empty read exceed 0.1 on only 3.
- Output magnitudes are normal: mean norm 3.44 against the truth's 3.55 and the empty read's 3.54.
- The places there hold 47–495 sightings each (median 216; median age 266 steps, 38% older than 1,000).

The frame needs no memory, and these readers overwrite it. **Cause, found by [Codex's audit](../20261218_request_audit/RESULTS.md):** the
agent falls asleep at this step (the preceding command is sleep, and no cell returns), and Classic redraws the
whole map dim and grey. On 380 other sleep onsets across 95 worlds, the learned output projections write the
awake appearance back. Restoring them to their initial form removes the excess error. Reader training never
included a stationary or sleeping frame, because Phase 2's selection requires returning cells.

I first reported these MSE contrasts with world 273 left out. That was wrong: the frame is one case of a
systematic failure on sleep onsets, not an outlier. The values remain in results.json (`posthoc`), but they do
not describe the operating distribution.

## Separating the previous run's belief cost (Codex's 2 × 2, previous capable reader, fresh worlds)

| Incoming belief in request | Stored belief in key | Changes | vs full |
|---|---|---:|---|
| yes | yes | 71.1% | — |
| no | yes | 78.1% | +6.99 [+5.64, +8.38] |
| yes | no | 73.8% | +2.71 [+1.48, +3.97] |
| no | no | 79.1% | +8.07 [+6.51, +9.61] |

- Removing the stored belief after the incoming one adds +1.09 [+0.09, +2.06].
- Removing the incoming belief worsens ordinary-frame MSE by +0.00047 [+0.00008, +0.00097]. This replicates
  Codex's reading of competing demands on the old test set.
- Removing the stored belief changes ordinary MSE by −0.00007 [−0.00019, +0.00003].

So the previous run's cost came mostly from the current belief entering the request directly.

## Use of the belief and the heads (request context)

| | Changes | Stable | Obstructed | Ordinary |
|---|---:|---:|---:|---:|
| Withheld at test − full (terrain points, or MSE) | **+1.54 [+0.74, +2.37]** | +0.07 | −0.33 [−0.85, +0.13] | +0.00031 [−0.00006, +0.00089] |
| Focus predictions that change when withheld | 5.6% | 0.1% | 0.8% | 0.7% |
| Mean size of the belief term in the score | 4.5 | 5.1 | 5.4 | 4.3 |
| Mean size of the sensory term | 13.2 | 13.2 | 13.0 | 11.5 |
| Belief term, rehearsal arm | 7.6 | 7.6 | 7.6 | 7.1 |

At the final sampler step, attention on changes was split as follows:

| Reader | Softmax heads: post-change evidence | Softmax heads: empty answer | Stick-breaking heads: post-change evidence | Stick-breaking heads: empty answer |
|---|---:|---:|---:|---:|
| Request context | .39 | .37 | .92 | .05 |
| No belief | .41 | .25 | .83 | .14 |

## Causal checks (request context, changes)

| Condition | Terrain correct |
|---|---:|
| Post-change sightings only | 85.3% |
| Pre-change sightings only | 11.2% |
| Chronology sham | 79.4% |
| Chronology reversed | 23.8% |
| Cold denoiser | 70.7% |
| Cold, empty read | 21.3% |

The reader uses post-change evidence (+74.1 [+69.6, +78.4]) and order (+55.6 [+51.7, +59.4]). It carries a
cold denoiser (+49.5 [+44.3, +54.4]).

## Encounter recall (286 matched pairs, reported)

| Reader | Both right | Earlier right | Later right | Attention on requested encounter | Empty answer |
|---|---:|---:|---:|---:|---:|
| Exact (oracle) | 52.5% | 73.1% | 69.7% | — | — |
| Request context, recall (belief reinstated) | 0.2% | 8.0% | 82.3% | 0.4% | 11.8% |
| … stored belief withheld | 0.1% | 8.1% | 83.2% | 0.4% | 13.3% |
| … stored beliefs exchanged | 0.2% | 7.9% | 82.3% | 0.5% | 11.8% |
| … requested encounter forced through its values | 70.6% | 87.8% | 79.4% | 100% | 0% |
| No belief, recall (belief reinstated) | 0.1% | 6.6% | 83.6% | 0.3% | 20.8% |
| Request context (belief reinstated) | 0.6% | 15.1% | 23.6% | 0.2% | 27.2% |
| Empty read, belief reinstated | 0.3% | 17.4% | 23.4% | — | — |
| Phase 2's reader (its own cue) | 4.1% | 14.6% | 59.8% | 2.2% | 0.2% |

The values hold the earlier encounter (forced: 70.6%). Neither recall arm learned to find it. Training shows the
same thing:
- The recall arms' cold-present loss stayed more than twice the other arms' (.105–.121 against .046–.050).
- Their rehearsal loss stopped falling at .17–.18.

The two cold tasks competed, and neither was won.

## Checks

- **Before fitting** (PLAN.md):
  - Phase 2's training batches reproduce.
  - Phase 2's reader and the five references reproduce bit-for-bit (44 of 44).
  - Preflight: a zeroed belief request equals no belief exactly, and there is no future access.
  - Exact repeats pass on the validation worlds.
  - The analysis dry run passes.
- **After the test** (post hoc, [diagnose.py](diagnose.py) `previous`): the previous run's readers, loaded through
  this evaluation, reproduce that run's saved predictions on its test world 120 bit-for-bit. That covers hard
  labels, focus MSE, frame MSE and unrelated cells, 32 of 32 ([run/diagnose.log](run/diagnose.log)). So the
  change in their ordinary-frame MSE between test sets (.01638 → .01746 for the no-belief reader) comes from the
  worlds, not the code.
- The post-hoc block in [locked_tests.py](locked_tests.py) leaves every locked value in results.json unchanged.

## Deviations from the plan

None in the locked procedure. Added after the test, descriptive only:
- intervals for readings the plan listed as levels (belief withheld, the 2 × 2, rehearsal on stable and obstructed
  places, no belief − previous no-belief reader);
- the ordinary-frame tail, the light split and the world-273 frame;
- the reproduction check above.

## Limits

- A frozen world with new readers. Joint training is untested.
- Two seeds and 96 fresh worlds. The tolerance change check sits at its bar.
- The usability test had no need that either reader learned. It cannot separate "unusable belief" from "need not
  learnable from this cue".
- The place filter is a shortcut for cost. The belief is frozen AP1's.
- Readers of this head design overwrite sleep onsets through their learned output projections, which never trained on stationary frames ([Codex's audit](../20261218_request_audit/RESULTS.md)).
- No policy, eye or dream use is tested.

## Reproduction

```
python artifacts/experiments/20261218_request_context/fresh.py collect|encode|verify
python artifacts/experiments/20261218_request_context/preflight.py
python artifacts/experiments/20261218_request_context/train.py
python artifacts/experiments/20261218_request_context/evaluate.py reproduce|validate|test
python artifacts/experiments/20261218_request_context/locked_tests.py
python artifacts/experiments/20261218_request_context/diagnose.py previous|frame
```
