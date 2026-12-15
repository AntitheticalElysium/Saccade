# Boundary-entry fine-evidence qualification, 2026-11-06

This is the source/instrument stage of the revised fine-pathway experiment. It
does not train anything, test an architecture repair, or interpret F3's general
evaluation. It runs on CPU with CUDA hidden, two numerical threads, low process
priority and a 6 GiB hard memory limit. F3's evaluation keeps the GPU.

## Question and fixed source rule

The old guaranteed-next-visibility filter excluded 93.14% of creature source
observations following eight frames of geometric absence. Relax only that
filter: use the same first 400 legacy DEV episodes, current visible cows,
zombies and skeletons at L1 distance >=3, awake, health >2, lighting <0.5,
actions 0..4, time >=8, and no other active same-kind object within L1 <=3.
Require no geometric visibility of the same simulator slot in the preceding
eight frames. Slot reuse and a recurrent memory of earlier sightings remain
possible. These sources are not claimed to be fine-only.

Screen all eligible current observations using each world's own frozen S1
coarse reader and CPU perception weights. Select, per kind, the first eight
different-episode F3 coarse-missed sources and first four different-episode F3
coarse-clear references, in episode/time/cell order. A miss is an argmax other
than the true kind; a clear reference is the correct argmax. The cohorts are
disjoint within each kind. No generation or fine decoder output selects sources.
Keep all selected failures; do not replace them after qualification.

## Measurements

1. Exact replay of the selected factual source and stored successor. Counterpart
   removes only that mob, sets its health to zero, and recomputes occupancy at
   its position from the remaining mobs. Removal is an observation-response
   intervention, not a claim that the common earlier history generated it.
2. Resample 32 source rendering keys shared by the present/removed alternatives.
   Read them with the checkpoint-specific S1 coarse reader. Reconstruct the
   focused crop with the native fine encoder/decoder. On the changed cell's
   differing pixels, classify each decoded alternative by its distance to the
   two true rendered alternatives. Report both sensitivity and specificity;
   background-only output must fail. Report recovered contrast as well.
3. Roll out the same action for one simulator step with 32 fresh, paired keys.
   The named forecast is the presence of the selected kind in the visible part
   of the five-cell one-step reachable world region. Boundary cases may leave
   view: report that probability rather than demand presence in every future.
   Evaluate the reader on the true successor frames, conditioned on actual
   event presence/absence, and report the branch-specific event probabilities.
4. Report F2 and F3 instrument readings on these *same sources*. These are
   checkpoint-specific instruments, not a causal F2-vs-F3 outcome comparison.

Operational source gate, declared before measurement: native fine template
choice >=0.75 on EACH source alternative, coarse source sensitivity <0.75,
coarse source specificity >=0.75, true successor event probability gap >=0.25,
and successor reader sensitivity and specificity >=0.75 where those outcomes
exist (missing positive/negative outcomes cannot pass). These are screening
thresholds, not proof of information absence/presence. No finite-reader miss
proves redundancy is resolved. Coarse history, recurrent prior and pre-crop TSP
still need to be excluded before a causal fine-route conclusion.

## Interpretation and stopping

- Zero qualifying sources: this bounded screen has not supplied a usable
  prerequisite; no pathway verdict and no automatic expanding search.
- Qualifying sources: preserve them for matched native competence and fine
  intervention tests at the same 16-step sampler on F2/F3. Do not call a source
  gate a successful fine-use test. GPU measurements wait behind F3's evaluation.
- Exact replay or lineage mismatch: stop and report the instrument failure.
- Store all source metadata, row-level failures, paired observations and
  checkpoint/reader/script hashes. No changes to sealed F3 sources.
