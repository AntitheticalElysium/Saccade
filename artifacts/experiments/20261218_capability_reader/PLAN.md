# The reader with the given capabilities · plan and locked tests

18 December 2026 · Claude, at the user's request · Design [a6dcb5ff](../../../saccade/design/EYE_AND_MEMORY.md) ·
Phase 2 [0a7b48ea](../20261218_phase2/RESULTS.md) · Settings and sources: [config.yaml](config.yaml)

Written before any fitting. Nothing below changes after training starts.

## Question

Phase 2's learned reader revised changed places, 14 points above the four-store blend, but trailed the newest
sighting by 13.5 points. Its weight on post-change evidence followed their share of the place's sightings
(weight ≈ 0.29 + 0.72 × share, r = 0.54, on the archived predictions). Its cue for a particular occasion
had one sharpness for every request.

The design now gives capabilities and lets need decide their use:
- the belief at encoding inside learned keys;
- requests that set their own sharpness;
- several heads, softmax and stick-breaking.

Trained exactly as in Phase 2, does the world use them to revise changed places better, without losing
unchanged ones?

## Claim, competing explanations, separating controls

**Claim.** The capability reader beats Phase 2's reader on witnessed changes, with no loss on stable places
or unrelated cells.

| Competing explanation | Separating control |
|---|---|
| More capacity | The capability reader has 44,748 parameters. Phase 2's reader has 97,994. |
| Different training | Identical worlds, rows, packs, noise, schedule and optimizer. This loop reproduced Phase 2's first-world losses (0.0587 / 0.0583, 0.2128 / 0.2129, 0.2400 / 0.2406 vs the logged 0.0587 / 0.0583, 0.2131 / 0.2130, 0.2401 / 0.2406; the residue is GPU training noise). Phase 2's reader was trained on these same batches. |
| Different evaluation | Phase 2's reader reproduced bit-for-bit through this evaluation (hard labels, MSE, read mass and null on both validation worlds, both groups). All archived Phase 2 arms pair with the new ones. |
| The gain comes from one capability, not the set | Two trained controls on identical batches: **softmax only** (all four heads softmax) and **no belief** (no stored or request belief). |
| Leakage through the stored beliefs | [Preflight](preflight.json): changing every observation, value, condition and belief after the forecast step changes the forecast by 0.0. Gradients reach every weight of every arm. |

## What stays identical to Phase 2

Corpus, splits, frozen AP1 world 1 checkpoint 10, encoder, values (the fixed four-depth sensory encoding),
candidates (all sightings matched to the place by the frozen camera code), injection into the denoiser at the
same four places, write lag (reads see t−5), training mixture (8 present, 4 cold present, 4 rehearsal per
update; the same enrichment), 1,152 updates per seed, seeds 1812 and 1813, AdamW schedule, the held-out
cases, four paired draws, the terrain probe, the world bootstrap.

The inherited teaching distribution is kept as it was, to keep the comparison paired. Nothing is added to
strengthen any need.

## The reader

- **Keys** (shared by the four reads): learned from the cell's periphery code, lighting and transition
  record, fixation coverage, where in the view the cell was seen, log age, camera score, and the **belief at
  encoding** (the prior belief AP1 held just before that observation).
- **Requests**: from the denoiser's hidden state at each cell and read depth, plus the belief the request
  carries. The query is not normalised, so each request sets its own sharpness.
  - Present forecast: the prior belief at the forecast step, which the denoiser already receives.
  - Cold present: zero belief, as for the denoiser.
  - Rehearsal: the prior belief at the requested step. This replaces Phase 2's cue, the preceding periphery.
- **Heads**: four heads of 16 dimensions. Two are softmax with a learned empty score. Two are
  stick-breaking (Tan et al. 2024, eq. 1): weight = sigmoid(score) × the product of (1 − sigmoid) over more
  recent entries. The leftover mass is the empty answer.
- **Values**: unchanged, with one identity-initialised 16 × 16 adapter per depth and head.
- A later read's request comes from the layer after the earlier answer, as in Phase 2.

## Locked tests

All intervals resample whole held-out worlds 10,000 times (Phase 2's generator). Fits are averaged within a
case and the four draws are averaged, as in Phase 2.

**Primary.** First return per witnessed change, 573 cases. Two-sided 98⅓% intervals (Bonferroni over three).

1. Capability reader − Phase 2's reader. Pass: lower bound > 0.
2. Capability reader − four-store blend. Pass: lower bound > 0.
3. Capability reader − empty read. Pass: lower bound > 0.

Each primary also requires the same sign in both seeds.

**Guardrails.** One-sided 95% lower bound above −1 point. Both are tested against Phase 2's reader and
against the blend:
- stable controls (192);
- unrelated clear cells of the change cases.

**Reported, descriptive 95%:**
- against the newest sighting on changes;
- obstructed stable places;
- ordinary frames (terrain and MSE);
- Phase 2's special panels;
- weight on post-change evidence against its share of sightings;
- mass by head type;
- the causal checks: pre-change only, post-change only, chronology reversal against its sham;
- belief withheld at test;
- the cold condition.

**Attribution, descriptive 95%:** capability reader − softmax only, and capability reader − no belief. Each
on changes, obstructed places, stable places and recall.

**Encounter recall: reported, not a gate.** Both answers correct on the 284 matched pairs, for:
- the capability reader;
- softmax only;
- no belief (no cue: zero by construction).

Against Phase 2's references (supplied evidence 53.52%, forced through its values 51.19%), with four
evaluation-only manipulations:
- exchange the stored beliefs of the two competing encounters (answers should swap if belief carries identity);
- erase the requested encounter;
- drift: the request carries the belief from 4 steps earlier;
- force the requested encounter through the new values.

The rehearsal cue is a verbatim copy of the stored belief. A belief differs between distant visits more than
a periphery does, so this test is easier than Phase 2's. The drift stress asks whether recall survives a
cue that is not a copy.

## What each outcome rules out

- **Test 1 passes and softmax only loses the gain.** The gap to the newest sighting came from the attention
  form. This rules out that learned access to separate encounters cannot revise as well as recency.
- **Test 1 passes and softmax only keeps the gain.** The gain comes from the belief or from having several
  heads. The stick-breaking heads are unused for this need.
- **Test 1 fails.** Ordering and context do not close the gap in a frozen world. The limit is then the frozen
  decoder's use of evidence (post-change evidence alone gives 86.0%) or the evidence itself.
- **A guardrail fails.** The capability costs on unchanged places and does not enter `saccade/` as built.
- **Recall.** High with both the copy and drift: context separates episodes. High only with the copy: lookup,
  not recall that generalises. Low: the fixed sharpness was not the bottleneck.

## Limits

- A frozen world with a new reader; joint training is untested.
- The place filter is a cost shortcut.
- The belief is frozen AP1's; it was never trained to serve retrieval.
- Two seeds.
- The inherited mixture includes Phase 2's rehearsal at about 1% of target weight on conflicting answers.
- No policy, eye or dream use is tested.
