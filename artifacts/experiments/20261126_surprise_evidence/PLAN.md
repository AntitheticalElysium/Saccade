# Does the world's own evidence ramp up when a rule changes? Plan (2026-11-26)

**The user's question (11-26).** The fast route should "ramp up": each confirmation strengthens the belief that the
denoiser is wrong for this specific event, and the route acts only once there is enough evidence. Is prediction error
the signal for that, and would it work in our world?

**What this test measures.** It is a premise test. It doesn't select an architecture. In the water rule change
(`20261122_rule_change`: drinking gives +2 instead of +1, DEV episodes replayed exactly), it asks three things:
- Is a ramp of evidence there to be read?
- Does raw prediction error tell the change apart from ordinary surprise?
- Can a local weight change carry the new rule to the next drink?

## The procedure

- **The world:** P1.5 checkpoint 10. The belief, the record and perception stay frozen at their recorded values. Only
  the denoiser adapts.
- **Episodes:** the first 40 of the rule-change panel, each replayed under rule B (+2) and rule A (+1, the check
  against the stored frames).
- **The fast copy.** Each episode and rule starts from P1.5's denoiser weights. Every 8 frames, from frame 8:
  1. **Draws** at the drink events in the next 8 frames, with the current fast weights (8 draws, the rule-change
     panel's sampler and seeds). The slow world's draws with the same seeds are already in
     `fast_channel_units.json`, and the smoke run checks they reproduce.
  2. **Evidence before learning** (prequential): the world's own loss on each of those 8 real frames, per cell, under
     the slow weights and under the fast weights, with the same noise.
     - Four noise draws per frame: the target at a signal level drawn uniformly on the shortcut grid, at the finest
       step; the context at the sampler's context signal; the target's glimpse blank, as the sampler leaves it.
     - **Evidence = slow loss minus fast loss.** It is positive where the copy that has lived the episode so far
       predicts the new frame better than the world does.
  3. **One update** of the fast copy on those frames' loss: Adam continuing P1.5's own moments (first and second, its
     betas and step count), our fine-tune rule, with no weight decay.
     - The smoke runs showed the alternatives fail. Krause et al.'s RMS rule with P1.5's fixed second moments
       diverges, because some weights have near-zero moments. Without momentum (RMSprop continuing the moments), the
       copy's loss on map cells is about 20x the slow world's after a few blocks.
     - An episode whose weights become non-finite is recorded as diverged and stopped.
- **Dose:** η = 3e-6 (P1.5's final learning rate) and η = 1e-5.
  - The plan first named 1e-4 (life's learning rate) and 1e-3. On the two smoke episodes, 1e-4 makes the copy's
    map-cell loss 1.8x the slow world's after 6 updates and about 50x by frame 250. That is reported as a finding: at
    life's rate, the world learning from its own recent blocks wrecks itself.
  - At 1e-5 the ratio is 1.0-1.5, and at 3e-6 it is 1.0-1.09. These two are run.
  - The rates were chosen on the smoke episodes (DEV episodes 0 and 1, part of the 40) by damage alone, before any
    reading was computed. The smoke's drink-event outputs were printed, which is disclosed.

## Readings and bars (fixed before results)

The drink cell is the HUD cell whose real tokens change most at drink events under rule A (reported). Intervals are
episode-bootstrap 95%.

**Reading 1: does the evidence ramp up with confirmations?**
- **What is read:** the evidence at the drink cell on drink frames, by the number of earlier +2 drinks in the episode
  (rule B: 0, 1, 2-3, 4+), against rule A's drink frames by the number of earlier drinks.
- **It ramps if,** at one dose at least, both hold:
  - rule B's evidence after one or more confirmations is above zero (interval above 0);
  - it is above rule A's at the same counts (the interval of the difference of means is above 0).
- **Sanity:** rule B with no earlier +2 should be near rule A's.

**Reading 2: is raw prediction error the signal, or the evidence?** Two detectors of "the world is wrong about this
event":
- the slow world's raw loss on the cell;
- the evidence.

The positives are drink-cell events under rule B with one or more earlier +2 drinks. The negatives are:
1. rule A's drink-cell events with one or more earlier drinks (the same event, rule unchanged);
2. every other cell of every frame, both rules (ordinary surprise: night static, creatures, new terrain).

AUROC is reported for each detector against each set of negatives.
- *The evidence is the better signal* if its AUROC against negatives 2 is at least raw error's plus 0.05, and its
  AUROC against negatives 1 is at least 0.75.
- *Raw error suffices* if raw error's AUROC is at least 0.9 against both.
- Otherwise unresolved.

**Reading 3: can the override carry the rule to the next instance?**
- **What is read:** the share of +2 draws at rule B's drink events with the fast weights, by the number of earlier +2
  drinks, paired with the slow draws; and rule A's +2 share with the fast weights.
- **It carries if,** at one dose: with two or more earlier +2 drinks, rule B's +2 share is at least 0.50, and rule
  A's is at most 0.05.
  - The 0.50 is the water revision's bar for "absorbed".

**Reading 4: what the copy learns elsewhere** (reported, no bar).
- The mean evidence on map cells and on the other HUD cells, per frame.
  - Positive means it learned this episode's specifics, which is legitimate.
  - Negative means damage.
- The share of non-drink cells whose evidence exceeds the median of rule B's confirmed drink events: the false alarms
  a threshold at that level would raise.

## Limits

- One checkpoint, one rule change (a HUD value), and rule-B episodes off-policy (actions chosen under rule A).
- The inner learner is plain normalised SGD on every denoiser weight. There are no learned rates, no gate and no keys.
  So this tests whether the signal and the content are there, not the mechanism that would read them.
- The evidence is a difference of denoising losses under shared noise: a relative score in the world's own currency.
  Kingma & Gao (2023) give the condition under which a weighted denoising loss is an ELBO. This test doesn't rely on
  it.
- The fast weights see frames only up to the start of the 8-frame block that contains the event.
