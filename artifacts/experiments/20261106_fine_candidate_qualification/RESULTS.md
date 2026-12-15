# Boundary-entry source qualification — completed CPU stage

Native GPU continuation is now complete; see [NATIVE_RESULTS.md](NATIVE_RESULTS.md).
The account below preserves the earlier CPU-stage result and its then-current
stopping point.

2026-11-06. F3's GPU evaluation remained active throughout. The source stage
took 69.4 s (systemd peak about 1.8 GiB); the pre-crop control took 10.6 s.
Both explicitly hid CUDA, used low-priority cores 10/11, and confirmed that
Torch never initialized CUDA. No training or sealed F3 source was changed.

## What ran

- Enumerated 1,400 eligible recent-absence creature observations in the first
  400 legacy DEV episodes: cows 572, zombies 582, skeletons 246. Only 96 pass
  the old guaranteed-visibility geometry. Census matches the earlier audit.
- Screened every source with F2 and F3's own frozen S1 coarse reader. F3
  source misses: cows 120, zombies 133, skeletons 56; F2: 127, 140, 72.
  These are finite-reader misses, not absent-information proofs.
- Selected 36 fixed cases: 8 F3-missed and 4 F3-clear, different episodes per
  kind, in corpus order; no native forecast selected any case. Only 2/36
  satisfy the old interior rule.
- Exact-replayed all 36 factual sources and their recorded successors.
  Removal changed no pixels outside the selected source cell under shared
  static keys. Kept all rejections.
- Per case, rendered 32 fresh source noise keys for both alternatives and
  32 paired one-step simulator futures. The event is kind-level occupancy
  in the visible one-step reachable region; disappearance out of view is
  allowed and counted, not mistaken for failure.

## Retained operational source candidates

F3 passes 2/36; F2 also passes 2/36, with one shared case. Neither count is a
population estimate, a F3 efficacy comparison or evidence of native fine use.

| F3 case | Coarse kind-reader present recall | Native pre-crop TSP present choice | Native fine reconstruction present choice | True successor reader sensitivity | True world event, present / removed |
|---|---:|---:|---:|---:|---:|
| Skeleton, episode17/frame821 | 6/32 | 15/32 | 30/32 | 27/32 | 32/32 / 0/32 |
| Zombie, episode29/frame197 | 19/32 | 10/32 | 24/32 | 31/31 | 31/32 / 0/32 |

For these two cases all coarse absence readings, fine absence choices, TSP
absence choices and successor specificity are correct. The zombie has one
legitimate out-of-view successor; the reader correctly recognizes that absence.
Both candidates fail the old interior rule. Their simulator slots were last
geometrically visible 192 and 17 steps earlier, respectively: these are
re-entries, not demonstrated new identities.

Fine and TSP columns use the SAME two-template pixel-contrast readout after
their native decoders. The coarse column uses a learned five-kind classifier;
those different instruments must not be treated as equal-task accuracy scores.
On skeleton source draws, fine correctly chooses present on 15 draws where TSP
chooses absent, with zero reverse cases. For zombie it is 15 versus 1. This is
better source rendering from the fine input, not proof of better future belief.

The pre-crop control used the full real prefix, real past actions and outcomes,
S1's common seeded uniform fixation history, and CPU float32 reference Mamba.
No current fine crop or future observation entered TSP. None of the 3 cases
in the union of F2/F3 source passes is already distinguished on both alternatives
by native TSP at the declared 75% threshold.

F2's extra zombie (episode2/frame195) passes its source gate; F3 fine's present
choice there is 23/32, one draw below threshold. F2 fails the skeleton's future
reader check (21/32 sensitivity). These threshold differences are not evidence
that F3 created or destroyed information. In both worlds cows have no source
passing every check. F3 two-sided fine reconstruction passes 17/36 cases, but
source redundancy, future-reader reliability or their conjunction rejects most.

## What remains unknown

This supplies two operational candidates rather than another pathway null.
It does NOT establish:

- that all full-coarse/history readers would miss the fact (native TSP is one
  observer, not an optimal sufficiency test);
- that native F3 can generate the named forecast even on coarse-clear controls;
- that changing only past fine evidence changes the forecast;
- where information is irreversibly lost, or whether an actor benefits.

The sample is exploratory, only 32 noise draws per source and a small selected
case bank. The zombie's fine score is exactly on the screening threshold;
independent confirmation and matched native controls are necessary for a strong
claim. The present/removed pair shares a factual prefix; removal tests local
observation response and is not claimed to preserve a feasible alternative past.

No native-generation or layer-intervention GPU experiment has been launched:
F3's evaluation has priority. No search expansion, training repair or automatic
follow-up was triggered. Next native test, if pursued, must use the same 16-step
sampler on both worlds, source-independent competence controls, same-gaze fine
content controls, and physical-cache equality checks.

## Evidence

`PLAN_INITIAL.md` is the exact original pinned protocol. `PLAN.md` appends the
pre-crop control declared before those readings. `PINS.json` and
`PRECROP_PINS.json` preserve both identities. `catalogue.json` contains every
screened source and selection; `rows.json` has all 36 outcomes and gate failures;
`precrop.json` has all 6 case/world controls. `pair_*.npz` preserve both source
and simulator-future images and truth masks. `SUMMARY.json`, `STATUS.json` and
`PRECROP_STATUS.json` are the machine-readable completion records.
