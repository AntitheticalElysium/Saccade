# A Mamba-gated plastic layer learned from natural play: results (2026-11-27)

The design, its sources and the bars are in PLAN.md (commit bf614bfb). The run is `run.sh`: a smoke stage, the 2,000
updates of training, then `evaluate.py` on the trained layer at update 2000. Outputs are in `run/`:
`evaluation_2000.json`, `evaluation_2000_units.json` and `train_log.json`.

**Verdict: the premise fails.** Learned from natural play alone, the layer carries neither changed rule to its next
occurrence. It learned a short-lived correction memory instead: about 5 frames. That memory slightly improves natural
play everywhere and almost never changes a drawn counter.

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
- **Water failed, as predicted.** But not yet for the predicted reason. The predicted cause, that each drink lands on a
  different digit, so its error is a digit-specific correction, is one of three that the saved data can't separate:
  - the write is too weak to move a digit even on the frame it was written on;
  - the next drink's query doesn't match the previous drink's key;
  - the stored correction points the wrong way for the next digit.
- **Food was not informative.**
- **The request risk showed**, as a short memory that serves natural play's frame-to-frame corrections.

## 5. Open, and the one measurement proposed (not run)

**Why the write at one drink doesn't move the next drink's prediction 1–3 frames later.** A readings-only pass on the
76 water +2 events with a drink 1–3 frames earlier, using the trained layer, would separate the three causes:
- **The inner step's own effect:** re-read the frame the write was made on, with the state after the write. Does the
  error at the counter's cell fall? If not, the step is too weak, whatever the keys.
- **The key match:** the cosine, per head, between the counter cell's query at the earlier drink and at the next one.
- **The direction:** the residual the read adds at the next drink, against the change that would draw its true digit.

About 10 minutes on the GPU. It needs the user's go-ahead (review before run).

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
