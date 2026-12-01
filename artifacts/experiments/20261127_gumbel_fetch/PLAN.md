# The fetch trained by Gumbel Reranking: plan (2026-11-27)

The user (11-27): read Gumbel Reranking and CLaRa, "if you think they're promising enough, feel free to run a test
immediately".

**Why this test.**
- **The score split's culprit, measured (`20261126_score_split` section 5):**
  - The fetch has no gradient. The score learns only through the read's weighting of frames already fetched.
  - Half the drift toward recent frames comes from the level through shared parameters, half from the contrast
    between the top 4 and the sampled frames.
- **Gumbel Reranking's remedy:**
  - The selection becomes a relaxed, stochastic top-k mask that multiplies each candidate's attention, trained by the
    reader's own loss.
  - With a multiplicative mask, a candidate's credit is the first-order effect of including it. That credit doesn't
    shrink with its attention weight, as an additive score's does.
  - The Gumbel noise is the exploration. The paper finds it necessary: NQ EM 46.2 with it, 12.7 without.
- **Separate parameters,** because the shared score's level is half the drift. Gumbel Reranking's reranker is separate
  from its frozen reader.

**The design** is in `train.py`'s docstring: a pool of 16 frames, relaxed top 4, tau 0.5, kappa 1.0. Only the fetch
score learns, on the world's G1 loss over every cell. Stage B's recipe for new weights, 2,000 updates.

**Readings (`evaluate.py`), on Codex's panel** (`20261127_learned_selector`: 16 DEV episodes, 12 starts, the split
world at update 2000, the read and its own score unchanged, the fetch the hard top 4):
- the Gumbel-trained fetch score at updates 1000 and 2000;
- the starting rule alone (the score's start: entering share), so that what training adds is measured;
- Codex's arms, read from its files: the shared score +.500 / +.321 / +.083 / −.049, the counterfactual selector
  +.524 / +.462 / +.393 / +.355.

Also, on CPU: Codex's held-out bank of fourth-slot counterfactuals (374 requests), scored by the trained fetch score.
Codex's counterfactual selector gives −3.72% there, ranking by entering share −3.76%.

**Bars, fixed before results:**
1. **Coverage:** the fetch score's top 4 show the place for at least 0.95 of memory cells (the training log at updates
   1000 and 2000, and the panel's per-read share). This is the score split's bar.
2. **Reading 1, against the starting rule:** no worse at any gap band, beyond the episode-clustered intervals.
3. **The protocol's bar:** at least +0.469 at 17–64 steps.
4. **Guard:** surprising first sightings no lower than 0.311.

**What would count as the method working:** bars 1, 2 and 4, and a fourth-slot loss on the held-out bank no worse than
the counterfactual selector's.

**Limits:** one run, one seed, a frozen world. The panel is small: 21 cells in each band past 64 steps.
