# Learned retrieval among views of one place (AP1 world 1, ckpt_10)

The user, 12-17: test the change to the place read on world 1 (full S1 and dream panels), with a learned preference,
not a hard most-recent rule, learning alongside the rest of the system if it can.

## The problem (Codex, `20261217_memory_in_action/MECHANISMS.md`; code: `saccade/model.py` route)

Each aligned cell is read from one earlier pose: the best location score among poses that saw it (`val.max(-1)`).
Poses that saw the same cell differ in score only by residuals of the learned camera offsets (median gap between the
best and second view 0.0013 in the normalised score, this folder's check), so time plays no part. 135 of 568
changed cells were read from a view that never saw the change.

## The candidate (`readscore.py`)

Every earlier pose whose sighting passes the same null is a candidate (median 9 per aligned cell); the cell reads the
softmax-weighted blend of their store reads. Score = a * match + b * log(frames since that pose's latest stored
sighting). a, b start at 0 (an even blend), no sign constraint. Which cells are aligned, the recent-sighting rule
(the temporal cache keeps those), the native and empty reads, the stores and their writes: unchanged.

**Teacher: the world's own loss.** Only G1 reads the place memory; the blend is differentiable in the weights, so G1's
gradient reaches a and b exactly. No extra target, no labels. In AW1 and the next AP1 the same two numbers train with
everything else; here the world is frozen and only they learn.

## Checks before learning (`fit.py parity`, `run/parity.json`)

- Supported and aligned cells identical to canonical: yes.
- With the score reduced to the match alone (a = 1e7, b = 0) the reads equal canonical's except 3 of 18,314 cells
  (1 exact tie, 2 near-ties below fp32 resolution of the steep score).
- G1's gradient at zero: match −1.0e-8, log age +6.7e-6 (descent lowers b: newer views).
- Cost: donor groups per chunk 1,346 -> 9,176.

## Run

1. `fit.py fit N`: continue checkpoint 10's training stream (streams, carry, record, stores) with every world weight
   frozen; Adam on (a, b) at 0.05; G1 only. Log (a, b) per update; stop when stable.
2. Held-out G1 on monitor chunks: canonical read, even blend (0, 0), learned (a, b). (As run, these chunks came from
   the fitting stream, so not held out; see RESULTS.md section 2.)
3. Full S1 with the learned (a, b) (`s1_learned.py`), against world 1's S1: archived places, returns after a
   witnessed change, unchanged places, creatures, everything else.
4. Dream panel (Codex's full-history harness, sensed displacement so only the read differs), paired seeds: terrain
   agreement and changed places.

**Claim:** the world's own error learns to prefer the newer view of a place, enough to fix stale changed places.
**Competing:** the signal is too weak (changed places are rare; for unchanged places all views agree), so the
coefficients stay near the even blend, or drift. **Separating:** the fit's trajectory, held-out G1 against the even
blend, and S1's changed-place panel against unchanged places.

**Risk to watch:** in a dream the newest view of a place can be a dreamed one, so a learned preference for recent
views carries a dream's own drawing forward (source confusion). Within 15-step dreams, returns to a place drawn 5+
frames earlier are rare; the dream panel shows gross harm.
