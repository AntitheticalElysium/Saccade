# Does the world's own evidence ramp up when a rule changes? Results (2026-11-26)

PLAN.md fixed the bars before the runs. The runs:
- `evidence.py run 3e-6` and `run 1e-5`: 40 episodes each, both rules;
- `summary.json`;
- `ramp_arithmetic.py`, the gate's arithmetic with a perfect key (`ramp_arithmetic.json`).

**The setup.** P1.5 checkpoint 10's denoiser lives each episode as a fast copy, learning every 8 frames. The step is
Adam continuing P1.5's moments. The drink cell is HUD cell 65 (95% of real drink changes).

## Doses (smoke, two episodes)

- **At 1e-4 (life's learning rate) the copy wrecks itself.** Its map-cell loss is 1.8 times the slow world's after 6
  updates and about 50 times by frame 250.
- Krause et al.'s RMS rule with P1.5's fixed second moments diverged to non-finite weights. RMSprop continuing the
  moments, without momentum, also wrecked the world.
- At 1e-5 the copy's map loss is 1.0-1.5 times the slow world's, and at 3e-6 it is 1.0-1.09 times. These two were run.

## Reading 1: does the evidence ramp up with confirmations? Weakly, and only after 4 or more

Evidence at the drink cell (slow loss minus fast loss, before learning the frame), by earlier confirmations:

| | Rule A 0 | A 1 | A 2-3 | A 4+ | Rule B 0 | B 1 | B 2-3 | B 4+ | B (1+) minus A (1+) |
|---|---|---|---|---|---|---|---|---|---|
| 1e-5 | −0.020 | −0.021 | +0.005 | −0.138 | −0.052 | +0.047 [−0.04, 0.16] | +0.033 [−0.10, 0.19] | **+0.223** [0.12, 0.33] | **+0.269** [0.14, 0.39] |
| 3e-6 | −0.009 | −0.002 | +0.002 | −0.047 | −0.022 | +0.020 [−0.01, 0.06] | +0.018 [−0.04, 0.09] | **+0.097** [0.04, 0.15] | **+0.107** [0.04, 0.16] |

- **The bar is met on the pooled difference**, at both doses.
- **But the ramp is slow.** After one or two to three confirmations the interval includes zero. It is above zero only
  after four or more.
- **Rule A's evidence turns negative late** (−0.138 at 4+): the copy gets worse at the trained rule as it accumulates
  steps.

## Reading 2: raw prediction error or the evidence? Raw error suffices here

AUROC for telling confirmed +2 drinks (293) from the negatives:

| Detector | Against rule A's drinks (512) | Against every other cell of every frame (320,000 sampled) |
|---|---:|---:|
| **Raw error** (the slow world's own loss on the cell) | **0.98** | **0.995** |
| Raw error, first +2 only | | 0.996 |
| The evidence (1e-5 / 3e-6) | 0.71 / 0.68 | 0.68 / 0.67 |

- **By the declared reading, raw error suffices** (at least 0.9 against both).
  - The world's own loss on a HUD digit drawn wrong is large next to ordinary per-cell surprise.
  - The gate's arithmetic with a perfect key agrees (`ramp_arithmetic.json`): 0 of 2,163 rule-A drinks are as
    surprising as the first +2's tenth percentile.
- **Limits:**
  - AUROC hides base rates. Every frame has 62 world cells, and 0.5% of other cells above a threshold is about 0.3 false
    alarms per frame. That rate is what requiring repeated surprise at the same place, the ramp, would remove.
  - One event type, a HUD digit.
- **The evidence is the weaker detector** because the copy is: it barely learns the +2 (reading 3).

## Reading 3: does the copy carry the rule to the next drink? No

| Dose | B with 2+ earlier +2: +2 drawn | +1 drawn | A with 2+: +2 drawn |
|---|---:|---:|---:|
| 1e-5 | **0.022** | 0.589 | 0.009 |
| 3e-6 | **0.012** | 0.693 | 0.008 |

**It fails the bar**, which was +2 drawn at least 0.50 with rule A at most 0.05. The slow world draws +2 on 0.003 to
0.011 of these events. After 4 or more confirmations the copy draws +1 less often (0.53 at 1e-5), but not +2.

## Reading 4: elsewhere

- **Map cells' mean evidence:** −0.035 at 1e-5, a small cost; −0.003 at 3e-6.
- **False alarms:** cells above the confirmed events' median evidence are 0.5% / 0.7%.

## The gate's arithmetic with a perfect key (`ramp_arithmetic.py`, the stored P1.5 draws, all 150 episodes)

- **Rule B:**
  - one confirmation gives +4.6 nats and half-opens the gate (prior odds of change 1/100);
  - two give +9.8 and open it;
  - P(+2) goes 0.004 → 0.25 → 0.62 → 0.87.
- **Rule A:** the gate opens on 14% of drinks, only where the world under-draws +1 (P(observed) 0.71 → 0.95).

## What it shows

- **The world's own surprise at the changed event is large and specific.** Raw error detects it, and a gate on
  repeated surprise would open after one or two confirmations given the right event.
- **What fails is the content.** The world's whole-denoiser gradient, at rates that don't wreck it, doesn't make it
  draw +2 at the next drink. That is why the evidence ramps so slowly.
- **Why the gradient fails** is measured by `gradient_alignment.py` (results to follow).

## Limits

- One checkpoint, one rule (a HUD digit), off-policy rule-B episodes, 40 episodes.
- The inner learner is plain Adam on every denoiser weight, with no learned rates.
- Doses were chosen by damage on two smoke episodes, which are part of the 40.
