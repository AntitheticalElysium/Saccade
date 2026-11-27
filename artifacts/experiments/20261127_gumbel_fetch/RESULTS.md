# The fetch trained by Gumbel Reranking: results (2026-11-27)

The plan and bars are in PLAN.md (commit f8a7f1ed). Training stopped at about update 1400, the user's call: the update
1000 checkpoint already showed the drift. The readings use `selector_1000.pt`.

**Verdict: fails.**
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

## What this says

- **Two credits disagree in sign:**
  - **finite credit** (whole fetches compared, section 2; Codex's counterfactual swaps) prefers entering share;
  - **first-order credit** (the derivative of the loss with respect to a frame's mask) prefers view share and recency.
- **A likely mechanism, not measured:** in this read the derivative at an included frame measures how much more
  weight it should get against the window, the null and the other frames. That is the read's weighting question, not
  whether to include the frame. The paper's frozen reader has no null and no score of its own.
- **Codex's first-order suggestion is also first-order,** though finite inside the read (the attention output
  recomputed for each alternative). It sits between the two and is untested. These results make a first-order
  estimate's sign the thing to check first.
- **A learned fetch hasn't yet beaten the starting rule** on this panel. The starting rule is the entering share,
  computed from the learned location code. Every attempt to learn the fetch through the world's gradient (the
  shared score, the score split, Gumbel) moved it toward recency.

## Limits

- One run, one seed, a frozen world whose read was trained with a drifting fetch.
- Training stopped at about update 1400.
- The panel is small: 21 cells in each band past 64 steps.
- The gradient check covers 12 chunks at the starting rule only.

## Cost

- Training: 2.45 s per update, about 57 min to update 1400.
- Panel: 4 min. Noise-level split: 2 min. Gradient check: 6 min.
