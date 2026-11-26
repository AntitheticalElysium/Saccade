# The score's two jobs learn from different cells: results (2026-11-27)

**Verdict: coverage and reading 1 fail; the guards pass.**
- The split roughly halves the drift toward recent frames but doesn't stop it. Memory cells shown fall to 0.862 at
  update 1000 and 0.773 at 2000, against the bar of 0.95. The continued world without the split reached 0.637 and
  0.487.
- Reading 1 improves a lot on stage B's trained score (+0.449 / +0.313 against +0.325 / -0.011). It stays below the
  locked bar (+0.470 / +0.469) and below the fixed stage B (+0.535 / +0.513).
- Every guard passes. Cells the previous frame shows are at most +0.9% worse than in the continued world, new cells are
  0.3% better, and memory beyond the window is 19% better.

**What the result says about the culprit** (section 4). In the two worlds without stage B's shock, the drift goes
against the loss. Summed over the read's cells, the starting rule's ranking with the trained level has the lower
training error: -1.6% in the continued world, which is certain, and -0.75% here, which is less certain. The drift's
common cause is how the score learns:
- the fetch picks frames with no gradient;
- so the score only learns to weigh the frames it has fetched, and evicting a frame costs nothing in its gradient.

This corrects the frame read's chain, which named the retrieval's summed objective. The correction is made in place
there.

The run: `run.sh`, one seed, exit 0.
- Fine-tune 22:58-00:24, coverage 00:32, reading 1 00:46, guards 00:50.
- Outputs:
  - `run/score_diag.json` (coverage);
  - `run/eval_2000.json` (reading 1);
  - `run/memory_job.json` (guards);
  - `run/train_log.json`.
- Training G1 was slightly below the continued world's at every logged update (0.001237 against 0.001248 at 2000).

## 1. Coverage: fails (bar: at least 0.95 at updates 1000 and 2000)

The trained score's top 4 on stage B's training streams (`score_diag.py`, `SCORE_RUN` this run):

| | Prior | Split 1000 | Split 2000 | Continued 1000 | Continued 2000 |
|---|---:|---:|---:|---:|---:|
| **Memory cells shown, all** | 0.979 | **0.862** | **0.773** | 0.637 | 0.487 |
| at 2-16 steps | 0.976 | 0.980 | 0.969 | 0.941 | 0.855 |
| at 17-64 steps | 0.989 | 0.856 | 0.720 | 0.463 | 0.082 |
| at 65+ steps | 0.975 | 0.556 | 0.318 | 0.044 | 0.000 |
| Fetched frames from the last 8 | 0.80 | 0.817 | 0.874 | 0.962 | 0.989 |
| Learned part's standardised weight on log age | | -0.034 | -0.072 | -0.054 | -0.116 |
| Its fit on the frames' facts (R²) | | 0.66 | 0.80 | 0.97 | 0.98 |
| Learned part's spread within a drawn frame | | 0.070 | 0.131 | 0.097 | 0.198 |
| Prior part's spread | | 0.0086 | 0.0091 | 0.0082 | 0.0085 |

- **The places lost are the old ones.** Memory 2-16 steps back stays served (0.969). Beyond 64 steps, coverage falls
  from 0.975 to 0.318.
- **The learned part is still mostly frame age, at about 60% of the continued world's weight.**
- **The learned part takes over the selection early.** Its spread is 8 times the prior's by update 1000. The prior's
  ordering, the share of cells a frame shows that the previous frame doesn't, is a few hundredths of a logit.

## 2. Reading 1: fails the locked bar, worse than the fixed stage B

Class-matched revisit minus first sighting, surprising cells, 120 panel episodes, update 2000:

| Read | 2-16 steps | 17-64 | 65-256 | 257+ | First sightings (surprising / predictable) |
|---|---:|---:|---:|---:|---:|
| **Split, correct (4 frames)** | **+0.449** [0.427, 0.470] | **+0.313** [0.282, 0.346] | +0.162 | +0.051 | 0.328 / 0.829 |
| Split, 8 frames | +0.468 | +0.396 | +0.283 | +0.081 | 0.325 / 0.834 |
| Split, empty memory | +0.018 | -0.013 | -0.038 | -0.021 | 0.344 / 0.797 |
| Split, wrong place | +0.013 | -0.010 | -0.025 | +0.054 | 0.317 / 0.787 |
| Stage B, trained score | +0.325 | -0.011 | -0.041 | -0.031 | 0.334 / 0.840 |
| Stage B, prior score | +0.553 | +0.529 | +0.495 | +0.459 | 0.283 / 0.832 |
| The fixed stage B | +0.535 | +0.513 | | | 0.313 / 0.814 |

- **The locked bar fails:** +0.449 against +0.470, and +0.313 against +0.469.
- **Against the fixed stage B: worse** (below +0.495 and +0.467).
- **The first-sighting guards pass:** 0.328 against 0.311, and 0.829 against 0.799.
- **The read works whenever it fetches the place.**
  - It gains +0.436 when a fetched frame shows the place and -0.017 when none does.
  - Fetched frames show the place for 0.767 of cells, against stage B's 0.338.
  - So the whole shortfall is the fetch.
- **The identity swap passes:** wrong minus empty is +0.405 against the bar of +0.30.
- **The null does its declared job.** It takes 0.888 / 0.894 of the weight on first sightings, 0.874 on revisits whose
  place no fetched frame shows, and 0.073 on revisits it shows.

## 3. Guards: pass

The memory job (`memory_job.py`, `MJ_RUN` this run) at update 2000, the trained setting against the continued world's:

| Cells | Count | Split | Continued | Change | Bar |
|---|---:|---:|---:|---:|---|
| Previous, still, unchanged | 514 k | 0.01909 | 0.01891 | +0.9% | at most +2%: **pass** |
| Previous, camera moved in the last 8 | 1.86 M | 0.03490 | 0.03481 | +0.3% | at most +2%: **pass** |
| Previous, still, changed to new | 21 k | 0.0908 | 0.0918 | -1.1% | |
| Previous, still, reappearing | 1.6 k | 0.325 | 0.321 | +1.2% | reported |
| Memory within the window | 33 k | 0.0649 | 0.0686 | -5.4% | |
| Memory beyond the window | 47 k | 0.146 | 0.180 | **-18.8%** | reported (proxy 0.117) |
| New (never seen) | 60 k | 0.2377 | 0.2385 | -0.3% | at most +1%: **pass** |
| HUD | | 0.00757 | 0.00759 | -0.3% | |

- **The level, trained by every cell, still protects never-seen places.**
- **Reappearing cells are still served by no fetch.** They are 0.325 with the read and 0.331 with it off.

## 4. What the result says about the culprit

**The drift goes against the loss.** The memory job's settings share streams and every noise draw:
- "trained": the score as learned;
- "memory-ranked": the prior's ranking with the trained level;
- "prior": the learned part zeroed;
- "read off".

Each value is the flow error summed over the read's cells (the periphery, 40 chunks):

| World | Trained | Memory-ranked | Prior | Read off | Memory cells: trained / memory-ranked |
|---|---:|---:|---:|---:|---:|
| Split, update 2000 | 106,102 | **105,306 (-0.75%)** | 107,246 (+1.1%) | 121,498 | 8,971 / 7,444 |
| Continued, update 2000 | 107,585 | **105,849 (-1.6%)** | 106,679 (-0.8%) | 122,109 | 10,671 / 7,784 |

- **How sure the direction is.** The memory job gives 95% intervals over chunks per kind, not for the total. Take
  every kind's interval at its worst end at once, a very conservative test.
  - In the continued world the memory-ranked total is still lower, by at least 840.
  - Here the test reaches +40, so this world's -0.75% isn't certain by that measure. With only the two large terms at
    their worst ends (memory beyond the window, moved frames), it is still lower by 400.
- **Stage B was the exception.** Its loss preferred the recent fetch by +0.54% (`20261126_frame_read/fetch_value.json`),
  because the shock had made the cells the previous frame shows depend on the read.
- **So without the shock, the score moved to a ranking its own loss rates worse.** That is certain in the continued
  world and the point estimate here.
- On the memory cells alone, the only cells that train the ranking here, it is clear.
  - The ranking they trained serves memory within the window slightly better (0.0649 against 0.0675).
  - It costs memory beyond the window 31% (0.146 against 0.111; interval of the difference [-0.041, -0.029]).
  - Their summed error is 21% higher than under the starting rule's ranking.

**Why gradient descent can do that: the fetch has no gradient.**
- `FrameMemory.fetch` scores every stored frame with no gradient, then takes the top 4 and, in training, 4 more sampled
  by score (Gumbel top-k).
- The score's gradient comes only through the read's logits on the frames already fetched. It says how much weight
  each fetched frame should get against the others and against the null.
- Which frames get fetched follows from that weighting, with no price on evicting one. A frame that leaves the top 4
  also stops receiving gradient, unless the sampling happens to draw it.
- The score's spread is about 0.1, against the Gumbel noise's 1.3, so the sampled frames are close to uniform over a
  store of hundreds of frames. The chance of drawing back the one frame that shows an old place is small.
- **The memory cells' weighting gradient points to recent frames, starting from the right ranking:**
  - its log-age covariance is -1.27e-9 here, -1.37e-9 in the continued world and -2.04e-9 in stage B;
  - with the split, it is the only gradient that reaches the ranking;
  - following it evicts old frames, which raises those same memory cells' error.

**A known class of failure: a selector trained only through what it selected.** Verified in the papers, pointers only:
- RAG (Lewis et al. 2020, appendix H, "Retrieval Collapse"): the retriever "would 'collapse' and learn to retrieve the
  same documents regardless of the input", and "the generator would learn to ignore the documents".
- Sparsely-gated mixture of experts (Shazeer et al. 2017, §4): the top-k gate "tends to converge to a state where it
  always produces large weights for the same few experts. This imbalance is self-reinforcing, as the favored experts
  are trained more rapidly and thus are selected even more". Their remedy is a soft balancing constraint.
- REALM (Guu et al. 2020, §3): the retriever's gradient is summed over the top k documents only, and "document z
  receives a positive update whenever it performs better than expected". Its cold start ends in "a vicious cycle",
  which REALM avoids by warm-starting the retriever.

**Correction of the earlier chain.** The frame read's chain ended: "the retrieval's objective, one fetch budget shared by
all cells, trained by the loss summed over them". The totals above contradict that in the continued world. There the
loss summed over all cells prefers the memory ranking, and yesterday's own memory job had already shown it (+1.1%
against -2.9% of world-cell error).
- The previous cells' 30-to-1 majority made the pull larger and faster: the split halves it.
- The cause in both worlds is that the selection is learned only through the weighting.

## 5. Where the memory cells' pull toward recent frames comes from (`drift_source.py`, run 11-27)

Codex ran `drift_source.py` at the user's request, in this world at update 1000, on 48 chunks after 16 warm-up chunks
(the script's arguments; its default is 60 and 20), with 230 sampled stored frames. Output: `run/drift_source.json`.

**The check passes.** Under Adam's preconditioning, estimated from the per-update gradients, the predicted change of
every stored frame's score correlates at 0.995 within a drawn frame with the observed change from update 1000 to 2000.
The raw gradient predicts it at -0.64, so the decomposition must be read with Adam's preconditioning.

| Part of the score's gradient | Share of the pull toward recent frames (Adam) | Gradient norm |
|---|---:|---:|
| The level (trained by every cell) | 0.49 | 9.6e-6 |
| The ranking between the top 4 and the 4 sampled frames | 0.48 | 1.4e-6 |
| The ranking within the top 4 | 0.05 | 1.9e-7 |
| The ranking within the sampled frames | -0.01 | 1.7e-7 |

- **Half the drift isn't the ranking at all.** The level reaches every frame's score through the MLP the ranking shares.
  My prediction from the raw gradient (a pull away from recency, the old text of this section) had the right raw sign,
  +6.3e-7, but the wrong conclusion: under Adam the level pulls toward recency. The straight-through split separates
  the two jobs' gradients, but not their parameters.
- **The other half is the contrast with the sampled frames.** The sampled frames are older than the top 4 (log age 4.34
  against 1.68) and show a memory cell's place half as often (0.14 against 0.28). Per frame, the memory cells' ascent on
  them is negative (-2.5e-10, top 4 +3.5e-10). Pushing the group down teaches "old means low".
- **What could find the useful old frame, the ranking within the sampled frames, gets almost no gradient:** an eighth of
  the between-group part's norm, and no share of the drift.
- **The drift favours frames that show much of the drawn view, not what the previous frame doesn't.** The two big parts
  raise the score with the view share (+0.39 and +0.41, Adam units) and barely with the entering share (+0.02 each). So
  the score learns to fetch near-duplicates of the previous frame.

**The same from the counterfactual bank** (`20261127_learned_selector/run/predictive_bank.pt`: 4,906 requests in this
world at update 2000. Three fetched frames are held, and five alternatives each fill the fourth slot under the same
noise. The whole periphery's error is read):
- The trained score's own fourth pick shows 0.825 of the drawn view but 0.019 that the previous frame doesn't.
- A uniformly random fourth frame is +0.29% worse on average and better on 48% of requests. 87% of random frames show
  nothing the previous frame doesn't (+0.22%). The 4.7% that show more than 5% are 1.8% better.
- The frame with the most entering share is 3.6% better than the trained score's pick, and better on 53%.

## Limits

- One run, one seed.
- The totals in section 4 are the flow term on every row (the bootstrap rows take the flow target here, not their
  bootstrap target), on the periphery's cells, on chunks of the training streams.
- The memory-cell mask is the learned location code's.
- Reading 4 (dreams) isn't run.

## Cost

2.57 s per update, the same as the continued world. 1 h 26 min of fine-tuning, then 26 min of readings.
