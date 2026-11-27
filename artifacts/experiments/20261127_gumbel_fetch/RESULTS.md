# The fetch trained by Gumbel Reranking: results (2026-11-27)

The plan and bars are in PLAN.md (commit f8a7f1ed). Training stopped at about update 1400, the user's call: the update
1000 checkpoint already showed the drift. The readings use `selector_1000.pt`.

**Verdict: Gumbel fails. Sections 6-7 test the cause: frames were scored one at a time while the value belongs to the set.
Section 8 adopts the solved form, CovRAG's coverage-maximizing retrieval, which passes the 17–64 bar with no
training. Sections 4-5 are the first pass, partly corrected.**
- **A bug in train.py's log:** its "memory cells shown" line combined the stored frame's cells with the drawn view's
  memory cells, two different index spaces. Its ~1.0 values are meaningless. The panel's coverage is computed
  correctly.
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
- **Corrected 11-27 (Codex):**
  - My "five-fold" comparison (−1.44% when E1–E3 hold no fresh frame, −0.28% when they hold one) was confounded. The
    frame offered differed between the groups: median age 2 against 6.
  - Restricted to frames exactly 1 step old: −2.04% [−3.30, −0.93] (98 requests) against −1.22% [−2.14, −0.48] (62),
    with overlapping intervals.
  - Over all 1,004 requests the mixes are −0.66% / −0.70% / −0.63% against E4, and 4 recent +3.30%. Two recent
    against one: −0.043% [−0.175, +0.095].
  - The same-frame test that replaces it is in section 6.
- **Why a fresh frame helps through the read,** consistent with `20261126_frame_read/memory_job.json`:
  - the window and the record carry the recent frames at screen positions, not places;
  - after the camera moves, the read is the only place-aligned route for the fresh view;
  - there, the memory-only fetch cost +1.8% on the previous cells of recently moved frames, and nothing on still
    frames.
- **The attention probe is invalid** (Codex, 11-27; withdrawn). It averaged the heads before 1/(1 − p), and indexed
  the drawn view's cells with the stored frame's presence mask, so its numbers below don't test the softmax
  explanation:
  - mean shares per world cell: the recent frame 0.20, the starting rule's fifth 0.15, random 0.05;
  - implied per-cell factors 1/(1 − p) of 1.6, 1.2 and 1.1;
  - same order as the overstatement, but far smaller on average. If the softmax explains it, the overstatement
    concentrates on the few strongly attended cells that carry the loss. That is not measured.

## 6. The same frame's value changes with the set (`same_frame.py`, 1,009 requests, `run/same_frame.json`)

Codex's design: the same query, candidate, swap and noise; only the other three frames change.

| The same frame's value, all requests | All cells | Memory cells |
|---|---:|---:|
| The newest frame not in E, replacing E4, with E1–E3 around it | −0.67% [−0.96, −0.42] | +0.2% [−1.4, +1.8] |
| … with E1, E2 and the second-newest frame around it | −0.26% [−0.49, −0.05] | +0.2% [−1.9, +2.2] |
| E4 against a random frame, with E1–E3 around it | **+0.18%** [+0.02, +0.35] | +0.4% [−1.4, +2.2] |
| … with the three newest frames around it | **−6.1%** [−7.8, −4.6] | **−82%** [−109, −61] |

- The fresh frame's value depends on the set: +0.40% [+0.21, +0.62]. It is never a gain on memory cells.
- The entering frame's value depends on the set by −6.3% [−8.0, −4.8], and −82% on memory cells. After three entering
  frames it is worth less than a random frame.

## 7. Credit fidelity and on-policy learning (`credit_audit.py` with CA_REF=recent; `exact_onpolicy.py`)

**From the four newest frames** (1,009 requests, `run/credit_audit_recent.json`):
- The finite effect of swapping in the best entering frame is −2.19 on frames with memory cells, against −0.08 for
  the 5th newest.
- Both first-order credits rank the entering frames first: within-request correlation 0.58 (Gumbel) and 0.81
  (Codex).
- So first-order credit sees the entering frames' value from a recent set. The "exclusion trap" is not supported.

**A per-frame fetch score trained on-policy by exact swaps** (its own top 4, the fourth swapped for four
alternatives; PDist; 30 chunks, about 6,000 credited requests per run):

| Credit | Coverage, chunks 16–30 (min) | Own set vs E4, all cells | vs E4, memory cells | Panel: shown, 2–16 / 17–64 / 65–256 / 257+ |
|---|---:|---:|---:|---|
| (Starting rule, untrained) | | 0 | 0 | 0.990, +0.496 / +0.462 / +0.372 / +0.317 |
| All cells, lr 2e-3 | 0.94 (0.78) | +0.17% | +6% | 0.888, +0.509 / +0.365 / +0.275 / +0.273 |
| All cells, lr 5e-4 | 0.93 (0.89) | +0.34% | +7% | 0.918, +0.505 / +0.406 / +0.312 / +0.285 |
| Memory cells, lr 2e-3 | 0.97 (0.96) | **+1.55%** | +3.3% | **0.974, +0.513 / +0.450 / +0.377 / +0.347** |

- **Exact credit stops the runaway drift,** unlike the read's own score and Gumbel.
- **With all-cell credit, the learner matches E4 on all cells but loses memory recall,** at both learning rates. The
  lower rate only slows it, so the loss isn't an oscillation artifact.
- **With memory-cell credit, it keeps memory recall** at the starting rule's level, but is 1.55% worse on all cells:
  it gives up the fresh view.
- **In every run a better fourth frame exists per request:** the best alternative beats the learner's own fourth by
  1.8% to 3.3% on all cells (chunks 16–30).

## 8. The solved problem, adopted: CovRAG's coverage-maximizing retrieval (`covrag.py`, no training)

**The problem, stated exactly (the user, 11-27):** each frame was scored alone and the top 4 taken, but a fetch's
value belongs to the set. This is a known problem class:
- Seq2Slate (Bello et al. 2018): a pointwise ranker's score "will not change if it is placed in a different set";
- OptiSet (2026): top-k by individual relevance "fails to exploit combinatorial gains among passages and often
  introduces substantial redundancy".

**The closest application:** CovRAG (Joo et al. 2026, arXiv 2606.02479).
- It is memory retrieval for an autoregressive diffusion video world model (a Diffusion Forcing backbone).
- Its section 1 states our failure: "scoring candidates independently and retrieving the top-n can identify
  individually relevant frames without ensuring that the retrieved set is collectively informative. Multiple frames
  may redundantly explain the same region".
- **Its fix (section 4.2, Algorithm 1):** greedily pick the frame with the largest residual coverage gain
  g_j = sum_v (1 − m_ctx(v)) m_{j→t}(v), then add its coverage to m_ctx.
- The same operation is the brain's inhibition of return in Itti, Koch & Niebur 1998, section 2.4. Local inhibition
  at the winner allows "the next most salient location to subsequently become the winner, but it also prevents the
  FOA from immediately returning to a previously-attended location".

**The adaptation:**
- Coverage is score_diag's cover (the drawn cells each stored frame shows, from the learned location code), not depth
  warping. Ties go to the newest frame.
- The context is tested three ways. The read and its own score (weighting, null) are unchanged. Same world, panel and
  streams as sections 1-2.

| Fetch | Shown | 2–16 | 17–64 | 65–256 | 257+ | First sightings | World loss vs E4, all cells | Memory cells |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E4 (entering top 4) | 0.990 | +0.496 | +0.462 | +0.372 | +0.317 | 0.340 | 0 | 0 |
| **CovRAG, context = previous frame** | **1.000** | +0.496 | **+0.481** | +0.393 | +0.333 | 0.324 | **−0.76%** [−0.93, −0.59] | +1.3% [+0.05, +2.65] |
| CovRAG, context = nothing | 1.000 | +0.488 | +0.478 | +0.391 | +0.330 | 0.327 | −0.65% [−0.83, −0.47] | +2.6% [+1.0, +4.3] |
| CovRAG, context = 8-frame window (as written) | 0.908 | +0.443 | +0.483 | +0.394 | +0.334 | 0.323 | +0.29% [+0.02, +0.57] | +14.5% |
| The read's own score | 0.724 | +0.500 | +0.321 | +0.083 | −0.049 | 0.323 | +1.56% | +31.8% |
| Codex's counterfactual selector | 0.980 | +0.524 | +0.462 | +0.393 | +0.355 | 0.323 | | |

- **With the previous frame as context, it passes the protocol's 17–64 bar** (+0.481 against +0.469; interval
  [0.39, 0.56]), the first fetch to do so on this panel. It also beats the fixed mixes of section 5 on the world's
  loss (−0.66% to −0.70%).
- **Why it works:** after the places the previous frame doesn't show are covered, every remaining gain is zero, and
  the ties fill the rest with the newest frames. One rule yields the mix of section 5.
- **Per level, all cells:** −0.2 / −0.3 / 0.0 / −1.1 / −1.3 / −1.0 / −1.3 / −1.5% at signal levels 0–7.
- **Memory cells:** +0.9 / +2.1 / +4.9% at levels 0–2, about zero above.
- **The window context, as written, loses within-window recall** (2–16 +0.443; memory cells +14.5%). The window here
  isn't place-aligned, as measured on 11-26.
- **Cost:** 0.82 s per chunk in this harness, against 0.79–0.97 s for score-ranked fetches. The four greedy steps are
  mask updates, not world passes.
- **Watch in P1:** the read's null on shown revisits is 0.13 here (E4 0.05). This read and its own score were
  trained with a drifting fetch and will co-adapt in the full run.

## 9. Is the temporal cache useful, and can the place memory take its place? (`window_audit.py`, 2,059 requests per world)

The user, 11-27: "have we actually verified that this information is useful to the denoiser?"

**What the cache is** (saccade/model.py `dense_time`):
- dense temporal attention in 2 of the 8 blocks, over the previous 4 frames;
- every token, including the 18 HUD cells, glimpse and lighting;
- 1D time rotary; keys and values are those frames' hidden states at that depth.

**The read covers only the 63 map cells**, with place-only keys and time-free values.

Only the drawn frame's temporal context changes. Its own input, memory tokens and read stay the same, with the same
noise, ramp-weighted over levels 0, 2, 4 and 6. Against (cache right, read E4):

| Setting | All cells | HUD | Previous, still | Previous, camera moved | Memory | New |
|---|---:|---:|---:|---:|---:|---:|
| Cache off (frame-read world) | **+11.2%** [10.1, 12.5] | +6.0% [3.1, 9.2] | +20.0% | +12.2% | +4.6% | +2.0% |
| Cache off (P1.5, read inert) | **+10.7%** [9.9, 11.6] | +6.6% | +17.1% | +13.3% | +3.1% | +1.8% |
| Cache off, read = the 4 newest frames | +19.2% | +6.2% | +20.0% | +11.5% | +119% | +0.3% |
| Cache off, read = 2 newest + 2 entering | +10.4% | +6.3% | +20.5% | +11.4% | +4.1% | +0.1% |
| Cache on, read = 2 newest + 2 entering | −0.36% [−0.7, −0.0] | +0.1% | +0.3% | −0.5% | +0.3% | −1.1% |
| Cache wrong (another stream's frames) | +1,263% | +32% | +1,243% | +1,605% | +714% | +227% |
| Cache shuffled (own frames, wrong order) | +1.7% [1.3, 2.2] | +1.2% | +0.4% | +2.4% | +0.3% | +0.3% |
| Read off, cache on | +14.1% | +0.7% | +4.1% | +4.6% | +139% | +0.8% |

- **The cache is useful: 11% of the loss** in both worlds. Most of it is on cells the previous frame shows (still +17
  to +20%, moved +12 to +13%), then the HUD (+6.0 to +6.6%), which the read never covers.
  - By level, off costs +12.8 / +12.4 / +12.3 / +6.2% at signal 0, 2, 4, 6.
- **It's relied on heavily.** A wrong cache multiplies the error 12-13× (P1.5: +1,122%). The record swap of 11-26
  showed the same kind of trust.
- **Its time order matters a little:** shuffled +1.7%, moved cells +2.4%.
- **Without training, recent frames through the read don't replace it.** With the cache off, previous-cell losses
  are the same whether the read gets the 4 newest frames or the entering ones (+20.0% / +11.5% against +20.0% /
  +12.2%). The read was trained with the cache present and never had to carry them. Whether a trained read could is
  not tested.
- **The cache and the read are complementary at test time:** cache off +11.2%, read off +14.1%. Most of the read's
  value is memory cells (+139%).
- **Corrected 11-27 (Codex): the two "2 newest + 2 entering" rows are confounded.** The arm took the newest and the
  entering frames from independent rankings without removing duplicates. The entering rule breaks ties newest first,
  and on requests without memory cells (66%) its top frame is the newest about two thirds of the time. So many of
  those reads held only 2 distinct frames. The other rows stand.

## 10. The missing element: each cell chooses for itself (`train_fixed.py`, `pool_audit.py`)

**Reserving recent slots doesn't stop the drift** (train_fixed.py: 2 guaranteed newest frames plus 2 Gumbel-trained
slots, train.py's regime, 500 updates):
- the learned score's within-pool correlation with view share rose from 0.40 to 0.92, and with age (older higher)
  from −0.17 to −0.79;
- memory cells shown by the 4 fell from 0.98 to 0.91;
- panel: 0.888 shown, +0.500 / +0.404 / +0.217 / +0.263. The fixed rule (2 newest + 2 entering, deduplicated) gives
  0.990, +0.510 / +0.479 / +0.404 / +0.331.

**What every learned fetch here shared:**
- one set of frames per drawn frame, shared by all 63 map cells;
- scored by a separate frame-level score over summary facts that include view share and age;
- credited by a loss where 94.6% of drawn map cells are ones the previous frame shows (the pool audit's counts:
  116,082 previous, 4,340 memory, 2,214 new).

**The literature routes per query,** with the attention's own affinity on pooled content features and no age input:
- Mixture of Contexts: "each query dynamically selects a few informative chunks";
- DecMem: "Blocks with the top-k scores are chosen to represent the fine-grained memory context C_t,i for q_t,i";
- Landmark: "For each token, we compute the attention score for all the tokens in the k highest scoring blocks".

**The test, frozen, no training** (pool_audit.py, 1,978 requests; window_audit's requests, noise, levels and kinds;
the cache on). The pool is 16 distinct frames: 8 best entering, 4 newest not among them, 4 random.

| Read, vs E4 | All cells | HUD | Previous, still | Previous, moved | Memory | New |
|---|---:|---:|---:|---:|---:|---:|
| mix (2 newest not in E, E1, E2), shared | −0.55% [−0.80, −0.31] | 0.0% | +0.19% | −0.69% | +0.19% | −1.4% |
| E8, shared | −0.13% [−0.40, +0.12] | +0.1% | +0.1% | −0.1% | −1.65% | +0.7% |
| **pool16, every cell's attention chooses** | **−0.76%** [−1.14, −0.41] | 0.0% | +0.05% | **−0.79%** | **−3.45%** [−6.5, −0.7] | 0.0% |
| pool16, each cell routed to its top 4 by affinity | −0.50% [−0.95, −0.09] | −0.1% | +1.43% [+0.9, +2.1] | −0.40% | −3.76% [−8.1, +0.2] | −1.2% |
| pool16, routed to top 2 | +0.04% | −0.3% | +2.64% | +0.2% | −3.5% | −1.1% |

**Panel** (gain over first sightings; raw accuracy beside it, Codex's recomputation, checked from the saved files):

| Fetch | Gain 2–16 / 17–64 / 65–256 / 257+ | Raw 17–64 revisit (54 cells) | Raw first sighting (199) | Null, first sightings |
|---|---|---:|---:|---:|
| E4 (entering top 4) | +0.496 / +0.462 / +0.372 / +0.317 | 84.26% | 34.05% | 0.913 |
| 2 newest + 2 entering | +0.510 / +0.479 / +0.404 / +0.331 | 84.26% | 32.54% | 0.886 |
| pool16, dense | +0.517 / +0.480 / +0.402 / +0.346 | 83.80% | 31.91% | 0.756 |
| pool16 routed to 4 | +0.486 / +0.468 / +0.386 / +0.350 | 83.80% | 33.04% | 0.874 |

**What this says** (corrected 11-27 after Codex's review):
- **The pool's nomination was hand-built** (8 entering + 4 newest + 4 random). What the test shows is that the
  existing read, choosing per cell inside a broader pool, extracts more from it, mostly on memory cells. Against the
  deduplicated mix, dense 16 is −0.22% on all cells and −3.63% on memory cells (Codex; the saved intervals are
  against E4, so there is no paired interval for that comparison). It does not show a learned nomination.
- **The panel is roughly tied.** Raw revisit accuracy is 83.80–84.26% in every arm; the dense pool's gain comes with
  a lower first-sighting baseline. Its lower null rate is partly the softmax denominator: more keys lower the null
  everywhere, including first sightings (0.913 → 0.756), where nothing should be read.
- **The majority-vote account is plausible, not isolated.** The learned selectors also shared the same frame-level
  facts, ranking and relaxed training signal; 94.6% is a cell count, not a share of the gradient.
- **The routing criterion is raw content + place affinity in a read never trained to route,** and it costs still
  cells 1.4%. In Mixture of Contexts and DecMem, routing keys train with routing in the loop.
- **Not shown:**
  - that routing learned in training holds;
  - the cost: the dense pool is 4 times today's 4-frame read. Block routing with pooled keys (DecMem) is the
    literature's way to bound it; the real cost is the gather and memory traffic, not the nominal top-k (Codex).

## 11. Where the read's per-cell attention goes in the 16-frame pool (`pool_attention.py`, 1,188 requests)

The same frozen split world, pool and kinds as section 10, dense read, the cache on. For the drawn frame at levels 2
and 6, each drawn map cell's attention mass (heads averaged) on the pool's three parts and the null, and the
attention-weighted age of what it reads. Level 2 shown; level 6 is within 0.01 of it everywhere.

| Cell kind | Cells | Entering (E1–8) | Newest not entering (N1–4) | Random (X1–4) | Null | Weighted age (steps) |
|---|---:|---:|---:|---:|---:|---:|
| Previous, camera still | 17,886 | 0.611 | 0.277 | 0.067 | 0.043 | 10.6 |
| Previous, camera moved | 52,055 | 0.628 | 0.272 | 0.080 | 0.021 | 17.2 |
| Memory | 2,484 | **0.846** | **0.051** | 0.078 | 0.020 | **68.9** |
| New (no earlier sighting) | 1,323 | 0.123 | 0.080 | 0.052 | **0.715** | 31.7 |

- **Per cell, the read's own affinity allocates by need, not by recency.** Memory cells put 85% of their mass on the
  entering frames (the ones that show their place) and 5% on the newest; what they read is 69 steps old on average.
  Previous cells read both, and younger frames. New cells mostly read the null.
- This holds although the read's recency-trained frame score is still added to every logit. The recency drift lives
  in the shared per-frame fetch, not in the per-cell affinity.
- **Limits:** a frozen read trained under a drifting fetch; heads averaged; the pool is still hand-nominated, so this
  says how the read allocates inside it, not how a learned nomination would behave.

## What this says (first pass, before sections 6-7)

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
