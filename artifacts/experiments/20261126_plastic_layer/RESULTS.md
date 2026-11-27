# A Mamba-gated plastic layer learned from natural play: results (2026-11-27)

The design, its sources and the bars are in PLAN.md (commit bf614bfb). The run is `run.sh`: a smoke stage, the 2,000
updates of training, then `evaluate.py` on the trained layer at update 2000. Outputs are in `run/`:
`evaluation_2000.json`, `evaluation_2000_units.json` and `train_log.json`.

**Verdict: the premise fails.** Learned from natural play alone, the layer carries neither changed rule to its next
occurrence. It learned a short-lived correction memory instead: about 5 frames. That memory slightly improves natural
play everywhere and almost never changes a drawn counter.

**Why (section 5, measured 11-27):**
- For water, the write's content doesn't transfer: P1.5's features have no shared direction for the amount.
- For food it does, isolated from forgetting (+7 drawn on 0.18 of draws at 16 times the write). The trained layer
  forgets an eat long before the next one, and its step is about a sixteenth of the size needed.
- With forgetting off, about 500 frames of dense writes erase the eat anyway (section 6). The small state can only
  hold the recent past.

## 1. Carrying the changed rule (the premise): fails

Share of 8 draws giving the changed increment under the changed rule, by earlier confirmations in the episode. The
draws with and without the layer use the same noise.

| Event | Confirmations | Events | With the layer | Without |
|---|---|---:|---:|---:|
| Water +2 | 0 | 20 | 0.000 | 0.000 |
| | 1 | 20 | 0.000 | 0.000 |
| | 2+ | 139 | **0.013** | 0.015 |
| Food +1 extra | 0 | 20 | 0.000 | 0.000 |
| | 1 | 20 | 0.000 | 0.000 |
| | 2+ | 14 | **0.027** | 0.009 |

- The bar was at least 0.50 at 2+ confirmations. Both events fail.
- Food's 0.027 against 0.009 is 3 draws against 1, out of 112.
- **The layer almost never changes a draw.** Paired draws differ on 0.3% of water draws and 1.5% of food draws under
  the changed rule, and on 0.3% and 0.8% under the game's rule.
- The world's error at the counter's cell at events, with the layer against without, changes by −0.03% (water) and
  +0.18% (food) in total. Per event it moves by about 6% (water) and 3% (food) either way.

**False positives under the game's rule** (the changed increment drawn) pass the 0.05 bar: water 0.005, food 0.029.
They equal the world's own rates without the layer, 0.005 and 0.031, so they say nothing about the layer.

## 2. Natural play: passes, with a small gain

| Episodes | Map cells, with / without | Change | HUD cells, with / without | Change |
|---|---:|---:|---:|---:|
| Water, the game's rule | 0.04655 / 0.04681 | −0.57% | 0.00774 / 0.00807 | −4.1% |
| Water +2 | 0.04603 / 0.04630 | −0.59% | 0.00991 / 0.01024 | −3.2% |
| Food, the game's rule | 0.04520 / 0.04551 | −0.69% | 0.00897 / 0.00931 | −3.6% |
| Food +1 extra | 0.04479 / 0.04510 | −0.70% | 0.00861 / 0.00894 | −3.8% |

- The gain is consistent: all 80 episode-rule units are better on both map cells (−0.06% to −0.92%) and HUD cells
  (−2.1% to −8.6%).
- **The true increment drawn under the game's rule** is unchanged. Water at 2+ confirmations: 0.823 with, 0.824 without.
  Food: 0.386 with, 0.388 without. So the layer doesn't repair P1.5's recurring drink misses either.

## 3. The gates: no ramp at events

| Episodes | η, counter cell at events | η, other cells at events | η, counter cell elsewhere | α at events | α elsewhere |
|---|---:|---:|---:|---:|---:|
| Water, the game's rule | 0.626 | 0.597 | 0.644 | 0.892 | 0.880 |
| Water +2 | 0.610 | 0.598 | 0.621 | 0.893 | 0.880 |
| Food, the game's rule | 0.674 | 0.617 | 0.674 | 0.905 | 0.889 |
| Food +1 extra | 0.688 | 0.624 | 0.673 | 0.905 | 0.889 |

- **The step size doesn't rise at events.** At the counter's cell it is the same at events as elsewhere, within 0.02,
  and lower at water events. The counter cell's slightly higher rate is the cell's own, present at every frame.
- **Forgetting is fast and almost constant.** α is 0.88–0.89 everywhere, a half-life of about 5.5 frames. At events it
  is 0.012–0.016 higher.
- **The belief sets α, not the bias.** The four heads' biases stayed at 0.990, their starting value. α fell from 0.99 to
  0.88 over the first 500 updates through the belief term: weights of norm 0.12–0.31 on the layer-normed belief.

## 4. What the saved readings already say about why

The events split by the gap since the previous event of the same kind (from `evaluation_2000_units.json`):

| Event | Gap since the previous one | Events | Changed increment drawn, with / without | Paired draws differing | α^gap at 0.88 |
|---|---|---:|---:|---:|---:|
| Water +2 | 1–3 frames | 76 | 0.023 / 0.026 | 0.5% | 0.88 |
| | 4–16 | 13 | 0 / 0 | 0 | 0.46 |
| | 17–64 | 13 | 0 / 0 | 0 | 0.002 |
| | 65+ | 57 | 0.002 / 0.002 | 0.2% | 0 |
| Food +1 extra | 65+ (all) | 34 | 0.011 / 0.004 | 1.5% | 0 |

- **Food: every repeat comes 65 or more frames later.** By then the layer keeps about 0.88^65 ≈ 0.0002 of the earlier
  write, so food never tested whether the layer's content transfers. The PLAN called food "the informative case", and
  it couldn't be. In the readings, one food event under the game's rule was 17–64 frames from the previous one; the
  other 75 were 65+.
- **Water: retention is not what is missing.** Half the repeats (76 of 159) come 1–3 frames after the previous drink,
  where 0.88 of that drink's write is still held. There the error at the counter's cell is the same with and without
  the layer (1.795 and 1.795), and 0.5% of draws change. The write the previous drink left doesn't move the next drink's
  prediction.
- **What the outer loop could ask for.** Training differentiates through the writes only within a 64-frame chunk (the
  chunk start truncates them, as for the world's carried states). So no gradient ever rewarded retention beyond 64
  frames, shorter than every food gap here. But within 64 frames it chose a 5-frame memory, so that truncation isn't why
  α is short.
  - Two explanations for the short memory remain, not separated:
    - natural streams only reward recent corrections;
    - the write is summed over 81 cells with unit-normalised errors (see PLAN's step-size correction), so the state
      needs fast forgetting to stay bounded.
  - The state's norm fell from 432 at update 100 to 155 at update 2000 as α fell.

**Against my prediction written before the result:**
- **Water failed, as predicted, and for the predicted reason** (section 5): the correction a drink stores is unrelated
  to what the next drink needs. The step works on its own frame and the keys half match.
- **Food was not informative in the trained layer, because it forgets.** With forgetting removed (section 5), its
  write transfers, as predicted.
- **The request risk showed**, as a short memory that serves natural play's frame-to-frame corrections.

## 5. Why: the write's content transfers for food, not for water (`water_step.py`, run 11-27)

Run at the user's go-ahead ("read and run what you need"). The trained layer at update 2000, the evaluated episodes
and write pass: its trajectory matches `evaluate.py`'s exactly at every water event. At the counter's cell, for each
pair of events (an earlier one, then the next):
- **water:** the 76 drinks 1-3 frames after a drink, 19 episodes;
- **food:** all 34 eats after an earlier eat, 20 episodes. These are 161 to 1,000+ frames apart, median 501.

Three readings:
1. **Own frame:** the error with the state before the write, and with k times the write added (TTT's diagnostic, Sun et
   al. 2024 Figure 4: "One step of gradient descent is able to reduce TTT loss from ℓ(W_{t−1}; x_t) to ℓ(W_t; x_t)").
2. **The next event, isolated:** S_0 plus k times the earlier event's write alone. With no decay and no other writes,
   forgetting plays no part.
3. **Direction:** the cosine between what the write adds to the counter cell's hidden state and the descent direction
   of that cell's error.

Errors are totals over pairs, relative to the same frames without the write.

| | Water | Food |
|---|---:|---:|
| Own frame, write ×1 / ×4 / ×16 | −7.5% / −26% / −55% | −8.5% / −30% / −64% |
| Own frame better, at ×1 | 97% of pairs | 100% |
| Own frame, direction against descent | +0.52 | +0.64 |
| Query cosine, the two events' counter cell (4 heads) | 0.43–0.58 | 0.57–0.63 |
| … the same, event against a frame 5 before it without one | 0.25–0.39 | 0.31–0.52 |
| **Next event, isolated write ×1 / ×4 / ×16** | **+0.1% / +1.3% / +18.5%** | **−2.3% / −8.6% / −17%** |
| Next event better, at ×1 | 51% of pairs | 76% |
| **Next event, direction** (episode-clustered 95% interval) | **−0.03 [−0.08, +0.02]** | **+0.25 [+0.18, +0.34]** |
| Changed increment drawn: slow world / ×1 / ×16 | 0.026 / 0.023 / 0.012 | 0.004 / 0.015 / **0.18** |

- **The inner step works.** On its own frame the write always descends and lowers the error, for both events. It is
  weak at its trained size, −8%.
- **The keys half match.** Two events' counter cells share more than an event and a frame without one, and the read
  delivers about 60% of the write's size to the next event (residual norm 10.2 of 16.8 for water, 12.5 of 20.6 for
  food).
- **The content transfers for food and not for water.**
  - For water, what one drink writes is unrelated to what the next drink needs (cosine −0.03), so a stronger write
    only hurts.
  - For food, the earlier eat's write points the right way (+0.25). It lowers the next eat's error at every size.
  - At 16 times its size, it draws the changed +7 on 0.18 of draws (+0.17 over the slow world, interval [+0.11,
    +0.24]), on 44% of pairs.
  - This matches P1.5's own gradients: consecutive eats agree at 0.20, drinks at 0.03 (`20261126_surprise_evidence`).
    It is Sun et al. 2020's condition (Theorem 1): a test-time gradient step helps when the gradients correlate.

**So the trained layer's failure has three parts:**
1. **Water: representation.** P1.5's late features have no shared direction for "water added", so a correction learned
   at one drink is a correction for that digit only (the PLAN's prediction). A layer on frozen features can't change
   that.
2. **Food: forgetting, and behind it capacity.** α 0.88 leaves nothing of an eat by the next one, though the
   isolated write transfers. Section 6: with forgetting off, the writes in between erase it anyway.
3. **Both: step size.** The trained step is about a sixteenth of what draws a changed rule.
   - The rate is capped at 1 per normalised error (a sigmoid).
   - The output map was still growing at a constant pace when training stopped: 0.92 at update 100, 1.72 at 2000.

Parts 2 and 3 are what natural play asks for: corrections that pay off within a few frames, and steps small enough not
to harm the many frames where nothing changed.

## 6. Forgetting off along the real trajectory: the writes in between erase the eat (`STEP_ALPHA1=1`, run 11-27)

The capacity question from ATLAS (Behrouz et al. 2025, Proposition 1): a matrix memory "can store the mapping of at
most O(d_k) pairs of (k_i, v_i) with linearly independent keys", and this layer writes 81 cells per frame into
32-dimensional keys per head.
- **The run:** the food pairs again, with forgetting switched off along the episode (α = 1).
- **What the next eat reads:** the real accumulated state, that is the earlier eat's write plus every write since the
  episode began. `run/food_step_alpha1.json`.

| At the next eat | Earlier eat's write alone (section 5) | The real accumulated state, forgetting off |
|---|---:|---:|
| Error, ×1 / ×16 | −2.4% / −17% | +0.3% / **+20%** |
| Direction against what the next eat needs | +0.26 | **−0.08** |
| Changed +7 drawn at ×16 (slow world 0.004) | 0.17 | **0.018** |
| State norm (the eat's write: 90) | | 602 |

- **Retention isn't enough.** Even with nothing forgotten, the other writes since the episode began, about 500 frames
  of 81 cells each, swamp the eat's write. Their sum points the wrong way.
- So the trained α of 0.88 isn't only a learned habit: a dense write into a small state can only keep the recent past.
- **What a design needs:** writes sparse enough that an event survives (Titans' surprise-gated writes, ATLAS's
  learned γ pruning), or a much larger state (TTT-E2E, LaCT). The second costs compute: TTT-E2E reports training "3.4×
  slower" than full attention at 8K context.

## Limits

- One run, one seed. The base is frozen.
- 20 episodes per event, off-policy under the changed rule (the stored actions replayed). Only 14 food events have 2 or
  more confirmations.
- Training writes use the chunk form, with diffusion-forcing contexts. The readings' writes use the life form, one noise
  draw per frame.
- The only events are HUD counters.

## Cost

- Smoke stage: 1 min 40 s.
- Training: 1 h 8 min, 2.04 s per update. P1.5 frozen, the layer's writes and their second derivative through the head
  only.
- Readings: 20 min.
