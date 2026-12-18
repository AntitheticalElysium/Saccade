# The reader with the given capabilities · results

18 December 2026 · Claude · [Plan and locked tests](PLAN.md) (d60480d9) · [Analysis](locked_tests.py)
(86dced9a) · [Estimates](results.json) · [Predictions](predictions.npz) · Frozen AP1 world 1, checkpoint 10 ·
96 held-out persistent Classic worlds · Phase 2's harness, cases, noise and statistics

**Locked verdict: the first primary test fails narrowly.** The capability reader beats Phase 2's reader on
witnessed changes by +2.95 points. Its 98⅓% interval is [−0.24, +6.14], and both seeds are positive. It beats
the four-store blend (+16.95) and the empty read (+30.61). All four guardrails pass.

**What the controls show matters more than the verdict.**
- **The stick-breaking heads helped:** +5.69 points [3.63, 7.70] against the same reader with four softmax heads.
- **The belief at encoding hurt:** −7.09 [−8.75, −5.48] against the same reader without it.
- **The reader with both head forms and no belief** scores 77.71% on changes. That is +10.03 [7.68, 12.41]
  over Phase 2's reader, positive in both seeds, and 3.45 points below the newest sighting. It keeps a lead of
  +8.38 over the newest sighting where the last sighting was obstructed.
- **Encounter recall failed again:** 2.11% both answers correct.

The belief comparisons were predeclared attribution contrasts with descriptive intervals, not primary tests.

## Locked tests

| Test | Estimate | Interval | Seeds | Rule | Result |
|---|---:|---|---|---|---|
| 1 · capability − Phase 2 reader, changes (573) | +2.95 | 98⅓% [−0.24, +6.14] | +3.80, +2.09 | lower > 0 | **fail** |
| 2 · capability − four-store blend | +16.95 | 98⅓% [+12.96, +20.86] | +18.15, +15.75 | lower > 0 | pass |
| 3 · capability − empty read | +30.61 | 98⅓% [+26.24, +34.87] | +31.81, +29.41 | lower > 0 | pass |
| Stable (192) vs Phase 2 reader | +0.39 | one-sided 95% lower −0.26 | | > −1 | pass |
| Stable vs blend | +5.66 | lower +3.45 | | > −1 | pass |
| Unrelated cells (34,117) vs Phase 2 reader | +0.25 | lower +0.18 | | > −1 | pass |
| Unrelated cells vs blend | +0.79 | lower +0.60 | | > −1 | pass |

The descriptive 95% interval for test 1 is [+0.35, +5.58].

## Terrain correct, all readers

| | Changes (573) | Stable (192) | Obstructed (191) | Ordinary frames (11,514 cells) |
|---|---:|---:|---:|---:|
| Empty read | 40.0% | 72.0% | 75.4% | — |
| Four-store blend | 53.7% | 91.8% | 93.9% | 98.02% |
| Phase 2 reader | 67.7% | 97.1% | 96.8% | 97.85% |
| Softmax only (4 softmax heads, belief) | 64.9% | 97.0% | 97.1% | 97.86% |
| **Capability reader** (2 + 2 heads, belief) | 70.6% | 97.5% | 97.1% | 97.99% |
| Capability reader, belief withheld at test | 79.1% | 97.5% | 96.3% | 97.80% |
| **No belief** (2 + 2 heads) | **77.7%** | **97.7%** | 96.9% | **98.12%** |
| Newest sighting | 81.2% | 97.1% | 88.5% | — |
| Plain mean | 40.9% | 97.3% | 97.6% | — |

Comparisons of the no-belief reader, descriptive 95%:

| Comparison | Difference | 95% interval | Seeds |
|---|---:|---|---|
| Changes vs Phase 2 reader | +10.03 | [+7.68, +12.41] | +8.64, +11.43 |
| Changes vs newest | −3.45 | [−5.75, −1.20] | |
| Obstructed vs newest | +8.38 | [+6.12, +10.68] | |
| Stable vs Phase 2 reader | +0.65 | [−0.07, +1.50] | |
| Unrelated cells vs Phase 2 reader | +0.41 | [+0.31, +0.51] | |
| Ordinary terrain vs Phase 2 reader | +0.28 | [+0.17, +0.40] | |
| Ordinary terrain vs blend | +0.11 | [−0.15, +0.36] | |
| Ordinary periphery MSE vs blend | −0.0010 | [−0.0017, −0.0003] | −0.0011, −0.0009 |

Full-periphery MSE on ordinary frames: no belief .01638, capability .01686, softmax only .01685, Phase 2
reader .01728, blend .01736, empty .02284.

The no-belief reader is the first learned reader in this line that is never worse than both the blend and
Phase 2's reader on any of these measures. It is 5.6% below the blend on ordinary-frame MSE, against 0.5% for
Phase 2's reader. That gain is not unique to it: the plain mean (.01656) is also resolved below the blend
(Codex's check), and the reader's lead over the mean is unresolved. On the 96 fresh worlds of the
[next run](../20261218_request_context/RESULTS.md), ordinary-frame MSE differences between learned readers,
the mean and newest are all unresolved; one frame dominates them.

**Panels, changes only.**

| Panel | Phase 2 reader | Capability | No belief | Newest |
|---|---:|---:|---:|---:|
| Previous life (227) | 59.9% | 71.0% | 78.1% | 82.3% |
| Change ≥ 256 observations ago (230) | 63.5% | 72.4% | 78.4% | 82.6% |
| Obsolete viewpoint (95) | 67.9% | 68.9% | 77.9% | 87.4% |
| Passive (90) | 68.8% | 73.2% | 82.5% | 78.9% |

## Where the belief cost

- **Withholding the belief from the trained capability reader at test raises changes from 70.6% to 79.1%**
  (+8.44 [6.94, 9.99]). Stable and obstructed places are unchanged. The rest of that reader revises well; the
  belief term pulls weight toward the wrong evidence.
- **The weight on post-change evidence follows its share of sightings** (final sampler step, averaged over
  heads; stick-breaking heads' leftover counts as no weight):

  | Reader | Weight on post-change evidence | Share of sightings under 5% |
  |---|---|---|
  | Phase 2 reader | 0.29 + 0.72 × share | 0.20 weight, 52.0% correct |
  | Softmax only | 0.24 + 0.78 × share | 0.17 weight, 40.0% correct |
  | Capability | 0.25 + 0.47 × share | 0.22 weight, 41.4% correct |
  | **No belief** | **0.46 + 0.44 × share** | **0.43 weight** |

  The newest sighting scores 57.5% in that lowest bin. The no-belief reader puts more weight on the updated
  evidence at every share.
- **A flaw in my implementation.** The belief part of a request was added to the request, not scaled by the
  request's own state. The belief-to-belief term of the score is therefore independent of the hidden state, so
  its sharpness is fixed per belief and a request cannot switch it off. That is the same kind of restriction I
  identified in Phase 2's cue, one level down.
- **A second pressure.** The inherited rehearsal requests (a quarter of training requests) are the only place
  where the belief is the cue. They push the shared keys to use it.
- **This experiment cannot separate the two.**

## Causal checks (capability reader, changes)

| Check | Result |
|---|---|
| Only pre-change evidence | 9.9% |
| Only post-change evidence | 87.1% (+77.3 [73.6, 80.7]) |
| Chronology reversed at the address | 35.0% |
| Sham reversal elsewhere | 70.7% (sham − reversed +35.7 [32.8, 38.6]; Phase 2 reader: +21.6) |
| Other cells, post-only − pre-only | −0.01 |
| Cold (no recent frames, no Mamba) | 68.9% vs 20.7% empty |

Order matters more to this reader than to Phase 2's, as expected from the stick-breaking heads.

**Heads** (mean over the four sampler steps and four depths):
- On changes, the softmax heads put 0.39 of their weight on post-change evidence and abstain almost never.
- The stick-breaking heads put 0.45 on it and abstain 0.54 of the time. On stable places they abstain 0.55.

## Encounter recall (reported, not a gate)

284 matched pairs. The request carries the belief at the requested step, a verbatim copy of the stored one.

| Treatment | Both correct |
|---|---:|
| No belief (no cue) | 0% |
| Capability reader | 2.11% [1.36, 2.96] |
| Softmax only | 2.90% |
| Phase 2 reader | 3.74% |
| Phase 2, untrained | 4.75% |
| Capability: stored beliefs of the two encounters exchanged | 1.85% (−0.26) |
| Capability: requested encounter erased | 2.07% (−0.04) |
| Capability: belief from 4 steps earlier | 1.98% (−0.13) |
| Supplied evidence (Phase 2) | 53.52% |
| Forced through Phase 2's values | 51.19% |
| **Forced through the new values** | **69.98%** |

- The trained reader barely uses the belief to find a visit. The requested encounter gets 1.0% of the weight,
  and exchanging, erasing or drifting the cue changes almost nothing.
- The evidence is usable: forced through the new values, 70% of pairs come out right.
- The training losses agree. The rehearsal loss in epoch 2 was 0.145–0.180 with the belief cue, against
  0.186 with no cue.
- Phase 2's reader reached 0.054–0.057 with its whole-previous-frame cue, without recalling particular
  visits. That cue most likely picks out the period around the requested step (lighting, creatures, nearby
  frames) rather than the visit.

## What the locked outcomes rule out

- **Test 1 failed.** The plan read a failure as "the limit is the frozen decoder or the evidence". The
  controls contradict that reading: the no-belief reader closes most of the gap to the newest sighting with
  the same decoder and evidence.
- **The stick-breaking heads carry part of the revision** (+5.7 within the capability reader). Softmax-only
  attention stays count-limited (64.9%).
- **The belief at encoding, built as an additive, ungated part of shared keys, imposed itself.** It cost
  revision and delivered no recall. By the design doc's rule it does not enter `saccade/` as built.
- **Recall stays low with a verbatim belief cue.** The fixed sharpness of Phase 2's cue was not the only
  bottleneck. A cue that is present but under 1% conflicting pressure in training was not learned.

## Deviations from the plan

- **Evaluation batching.** The new readers hold about 4× more per stored entry. To fit in memory, the
  evaluation batched fewer draws at once when a part was large (0215850c). Each draw kept its own noise and
  context, and exact repeats passed on both validation worlds.
- **Head readings.** My per-head record was not reset between sampler steps, so the saved values sum the four
  steps. Dividing by 4 gives the exact mean, which is reported above. The `mass` field, which Phase 2's
  scoring resets each step, is final-step only and unaffected.

## Limits

- A frozen world with a new reader; joint training is untested.
- Two seeds and 96 test worlds.
- The place filter is a shortcut for cost.
- The belief is frozen AP1's.
- Phase 2's teaching distribution was kept, rehearsal included, so the comparison stayed paired.
- The belief comparisons are descriptive attribution contrasts, not primary tests.
- No policy, eye or dream use is tested.

## Reproduction

From the project root, with Phase 2's acquired archive and the world-1 checkpoint:

```sh
d=artifacts/experiments/20261218_capability_reader
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python $d/preflight.py
.venv/bin/python $d/train.py --check     # batches reproduce Phase 2's first logged world
.venv/bin/python $d/evaluate.py reproduce # Phase 2's reader bit-for-bit on validation worlds
.venv/bin/python $d/train.py              # ~13 min per seed
.venv/bin/python $d/evaluate.py validate  # exact repeats
.venv/bin/python $d/evaluate.py test      # ~42 min
.venv/bin/python $d/locked_tests.py
```

Without a GPU, `locked_tests.py` regenerates [results.json](results.json) from
[predictions.npz](predictions.npz) and Phase 2's `paired.npz`.
