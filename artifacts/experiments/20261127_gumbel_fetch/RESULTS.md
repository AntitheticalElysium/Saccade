# The fetch trained by Gumbel Reranking: results (2026-11-27)

The plan and bars are in PLAN.md (commit f8a7f1ed). Training stopped at about update 1400, the user's call: the update
1000 checkpoint already showed the drift. The readings use `selector_1000.pt`.

**Verdict: fails, and the cause is now measured (sections 4 and 5).**
- Trained by the world's own loss through Gumbel Reranking's relaxed mask, the separate fetch score learns what the
  shared score learned: view share and recency.
- The world's own loss prefers the opposite. The selection gradient, measured directly, points the wrong way whatever
  the scale.
- **The surprise:** the starting rule alone, untrained, fetches as well as anything trained here, Codex's
  counterfactual selector included.

## 1. Panel (Codex's: 16 DEV episodes, 12 starts, the split world at update 2000; the same 1,507 cells for every arm)

Reading 1, matched minus first sighting, for surprising revisits by steps since last seen (95% intervals):

| Fetch | Place shown | 2–16 | 17–64 | 65–256 | 257+ | First sightings, surprising / predictable |
|---|---:|---:|---:|---:|---:|---:|
| The read's own score (Codex) | 0.724 | +0.500 [0.41, 0.58] | +0.321 [0.17, 0.43] | +0.083 | −0.049 | 0.323 / 0.821 |
| **Gumbel-trained, update 1000** | **0.699** | +0.482 [0.38, 0.56] | **+0.291** [0.10, 0.41] | +0.086 | −0.011 | 0.320 / 0.820 |
| **Starting rule (entering share), untrained** | **0.990** | +0.496 [0.42, 0.56] | **+0.462** [0.38, 0.54] | +0.372 | +0.317 | 0.340 / 0.821 |
| Counterfactual selector (Codex) | 0.980 | +0.524 [0.45, 0.59] | +0.462 [0.38, 0.53] | +0.393 | +0.355 | 0.323 / 0.823 |
| Coverage-trained control (Codex) | 0.980 | +0.489 | +0.411 | +0.354 | +0.338 | 0.337 / 0.823 |

The bands past 64 steps hold 21 cells each.

**Bars:**
1. Coverage of at least 0.95: **fails**, 0.699.
2. No worse than the starting rule: **fails**. At 17–64 steps it scores +0.291 against +0.462, the intervals barely
   touching. Past 64 steps the point estimates are far lower.
3. +0.469 at 17–64: **fails**.
4. The first-sighting guard (0.311): passes.

**The bank** (Codex's 374 held-out fourth-slot counterfactuals, `run/bank.json`):
- The Gumbel-trained score picks the read's own fourth frame on 314 of 374 requests, a change of 0.0%.
- Entering share gives −3.76% [−6.1, −0.7] and Codex's selector −3.72%.
- Within a request, its score tracks view share at 0.95 and recency strongly, entering share at 0.20. It doesn't
  track the bank's loss (−0.04; entering share −0.27).

## 2. What the world's own loss prefers, by noise level (`level_split.py`, `run/level_split.json`)

Setup:
- The same frozen world, on stage B's training streams: 28 chunks after 12 to warm up.
- The fetch is the hard top 4 by each rule. Noise and levels are shared across rules.
- The error is the unweighted flow error per world cell.

Entering-share fetch minus the read's own score's fetch:

| Signal level | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All world cells | −3.6% | −2.2% | −3.7% | −2.2% | −0.2% | +0.8% | +1.3% | +1.3% |
| Memory cells | −32% | −31% | −33% | −26% | −17% | +0.1% | −0.4% | +1.9% |

- **Weighted as G1 weighs them** (the ramp 0.9τ + 0.1):
  - all cells −1.5% [−2.0, −1.1];
  - memory cells −24% [−28, −21].
- **The world's own loss prefers the entering-share fetch, certainly.** At high signal recent frames help slightly, by
  about 1%, but the ramp doesn't flip the total. This rejects the hypothesis that the ramp makes the loss prefer
  recency.
- The Gumbel-trained score at update 1000 against the read's own: −0.1% [−0.4, +0.2] overall, the same fetch.

## 3. The selection gradient's direction (`grad_direction.py`, `run/grad_direction.json`)

Setup:
- The gradient of G1 with respect to each pool frame's fetch score, at the starting rule, with no training.
- The pool is the top 8 plus 8 sampled, over 12 chunks after 4 to warm up: 13,780 drawn frames.
- κ = 1 is the paper's value. At κ = 40 the starting rule's spread is about 1.5, the scale of the paper's reranker
  logits.

| Within-pool correlation of the push with | κ = 1 | κ = 40 |
|---|---:|---:|
| Entering share | +0.020 | −0.003 |
| View share | +0.018 | +0.016 |
| Age (older higher) | −0.020 | −0.024 |
| Mean push on the starting rule's own top 4 / the rest | +1.3e-10 / −4.4e-11 | **−1.5e-8 / +5.0e-9** |

- **My κ hypothesis is not supported.** In the paper's regime the push still favours view share and recent frames. It
  lowers the very frames that the loss, compared over whole fetches, prefers.
- **The per-frame signal is weak:** the correlations are all within ±0.025. The drift comes from small biases
  accumulating over updates.

## 4. Why it fails: the credit audit (`credit_audit.py`, 2,026 requests, `run/credit_audit.json`)

The user (11-27): understand why Gumbel fails and test CLaRa without training.

**Setup:**
- The same frozen world and training streams.
- The reference fetch R is the starting rule's top 4. There are five candidates outside R: the starting rule's fifth,
  the read's own score's best (recent), the most view share, and two random frames.
- **The truth, finite:** R's fourth replaced by each candidate, and each candidate added as a fifth frame at mask
  0.25, 0.5 and 1. The loss is ramp-weighted over signal levels 0, 2, 4 and 6, with the same noise throughout.
- **Three first-order estimates of the replacement,** from one backward at R:
  - **Gumbel Reranking's mask derivative;**
  - **CLaRa's straight-through estimate:** the gradient on the slot's inputs, dotted with candidate minus R4. It
    covers content, location code and facts; presence keeps R4's, since it isn't a continuous input;
  - **Codex's suggestion:** the read recomputed exactly per candidate, then linear after it.

| Estimate | Within-request correlation with the truth, all cells | Memory cells | Best candidate agrees |
|---|---:|---:|---:|
| Gumbel mask derivative | 0.49 | 0.48 | 0.61 |
| CLaRa straight-through | **0.03** | **0.03** | 0.31 |
| Codex, exact read then linear | **0.87** | **0.95** | 0.66 |

**Mean replacement effect,** frames with memory cells (all cells):

| Candidate | Finite | Gumbel estimate | Codex estimate |
|---|---:|---:|---:|
| The read's own best (recent) | **−0.227** | −2.88 | −0.363 |
| Most view share | −0.077 | −2.57 | −0.189 |
| Starting rule's fifth | −0.024 | −0.236 | −0.048 |
| Random | −0.033 | −0.27 / −0.17 | −0.080 / −0.075 |

- **At the starting rule's set, the best single change is a recent frame,** by the finite truth too. Gumbel's push
  toward recency there is right in direction.
- **But Gumbel's estimate overstates 10–30×,** most for the frames the read attends to strongly (recent, view). The
  inclusion curves saturate: the recent frame's −0.054 / −0.068 / −0.078 at masks 0.25 / 0.5 / 1, against a slope at
  0 that predicts −1.04.
  - **Most of the overstatement is inside the read:** Gumbel's estimate over Codex's is 7.6× for the recent frame, 9.8×
    for the most view share, 4× for the starting rule's fifth, 2–3× for random.
  - **The smaller part is downstream:** Codex's over the truth is 1.6–2.5×.
- **CLaRa's estimate is blind here,** as its form predicts:
  - its straight-through mixture keeps R4's presence, so it can't see a cell R4 doesn't show;
  - it linearises the rotary location code across frames at different places.
  - CLaRa's candidates are interchangeable compressed vectors; ours are located sets of cells.

## 5. The interaction: recent and entering frames complement each other (`set_audit.py`, 1,004 requests, `run/set_audit.json`)

On the same requests, sets of 4 drawn from E1..E4 (the starting rule's top 4) and S1..S4 (the read's own score's top
4 among the other frames):

| Set (frames with memory cells), against E4 | All cells | Memory cells |
|---|---:|---:|
| 1 recent + 3 entering | −1.24% [−1.8, −0.8] | −1.9% [−4.3, +0.2] |
| 2 recent + 2 entering | **−1.43%** [−2.1, −0.9] | **−2.9%** [−5.9, −0.2] |
| 3 recent + 1 entering | −1.40% [−2.2, −0.7] | −1.8% [−5.6, +1.8] |
| 4 recent | **+5.9%** [+3.7, +8.7] | **+46%** [+30, +64] |

- **Mixes beat both pure sets.** The recent frame that helps is the freshest not already in the set: median age 2,
  against 9–14 for the entering frames.
- **Its value depends on the set (diminishing returns).** Swapping E4 for it gains −1.44% [−2.2, −0.8] when E1–E3
  hold no frame at most 2 steps old (257 requests). It gains only −0.28% [−0.47, −0.12] when they already hold one
  (747 requests).
- **Why a fresh frame helps through the read,** consistent with `20261126_frame_read/memory_job.json`:
  - the window and the record carry the recent frames at screen positions, not places;
  - after the camera moves, the read is the only place-aligned route for the fresh view;
  - there, the memory-only fetch cost +1.8% on the previous cells of recently moved frames, and nothing on still
    frames.
- **The attention probe** (one frame added to E4 at mask 1, attention captured):
  - mean shares per world cell: the recent frame 0.20, the starting rule's fifth 0.15, random 0.05;
  - implied per-cell factors 1/(1 − p) of 1.6, 1.2 and 1.1;
  - same order as the overstatement, but far smaller on average. If the softmax explains it, the overstatement
    concentrates on the few strongly attended cells that carry the loss. That is not measured.

## What this says

**Three things interact:**
1. **The read's best fetch is a set with diminishing returns.**
   - The read has two jobs: the place-aligned fresh view after motion, and memory places.
   - With 4 slots the jobs compete, and the best set holds both.
   - The first fresh frame is worth much; the next ones about nothing; four of them cost memory cells 46%.
2. **A score that rates each frame alone, with a top-k fetch, can't represent that.**
   - It has no input saying a fresh frame is already chosen.
   - Training raises what recent frames share (view share, low age), and so raises all of them together.
   - Where the credit is measured decides the direction:
     - from the starting rule's set it favours recency (this audit);
     - from three recent donors, entering share (Codex's bank).
   - The rule's own fetch ends at the entering end. The read's score and the Gumbel score end at the recent end.
3. **First-order credit overstates the frames the read attends to most,** 10–30× for Gumbel's mask derivative. That
   speeds the overshoot.

Codex's estimate (exact read, linear after) is the most faithful first-order credit, but it doesn't touch point 2.

## The deduplication question (the user, 11-26)

This is it: "if frames A & B are the same, and C is different but A & C would be more useful, the network wouldn't see
it".
- Measured: a second fresh frame is nearly worthless once one is in the set. An entering frame is worth most once the
  fresh view is covered.
- None of Gumbel Reranking, CLaRa or Codex's selector conditions a frame's score on the frames already chosen.
  - Gumbel's and Codex's credit is conditional on the set, but their scores are not.
  - CLaRa's sequential selection only masks frames already taken.

## Limits

- One run, one seed, a frozen world whose read was trained with a drifting fetch.
- Training stopped at about update 1400.
- The panel is small: 21 cells in each band past 64 steps.
- The gradient check covers 12 chunks at the starting rule only.
- The audits are first-order around one set (the starting rule's), in a world whose read and its own score were
  trained with a drifting fetch. The read's attention to recent frames, and so the overstatement, may differ in a
  world trained with a better fetch.
- The set audit compares 5 fixed mixes, not the best set per request. The per-cell attention probe averages over
  every world cell, not the cells that carry the loss.

## Cost

- Training: 2.45 s per update, about 57 min to update 1400.
- Panel: 4 min. Noise-level split: 2 min. Gradient check: 6 min. Credit audit: 14 min. Set audit: 2 min.
