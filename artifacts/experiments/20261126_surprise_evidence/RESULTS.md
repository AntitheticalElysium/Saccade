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
- **Why the gradient fails** is measured by `gradient_alignment.py` (the next section).

## Why the gradient fails (`gradient_alignment.py`, 20 episodes, `gradient_alignment.json`)

The setup:
- P1.5 checkpoint 10, with no update between events.
- At consecutive drink events (276 pairs under rule A, 159 under rule B, all +2 then +2), each gradient is taken over 4
  noise draws.
- Cosines are computed for the denoiser's whole weights and per group: input, blocks 0-7, head.

| | Rule A | Rule B |
|---|---:|---:|
| **Transfer:** cos(one drink's error gradient, the next drink's), all weights | 0.041 | **0.027** |
| Same, the best group | 0.22 (input) | 0.11 (block 6) |
| Same, 10th / 90th percentile | −0.13 / 0.23 | −0.17 / 0.23 |
| **Step taken:** cos(the 8-frame block's gradient, the next drink's) | 0.007 | 0.059 |
| The drink cell's share of the block's loss | 0.004 | **0.51** |
| **Noise:** cos(consecutive blocks' gradients) | 0.36 | 0.30 |

**An oracle-focused step** goes along the previous drink's error gradient alone, sized as a fraction of each group's
weight norm. It is then measured on the next drink:

| Step size | Rule B: next drink's loss | Its other cells | +2 drawn | Rule A: +1 drawn |
|---|---:|---:|---:|---:|
| none | 1.73 (median) | | 0.013 | 0.82 |
| 1e-4 | −1% (falls on 57%) | +0.0001 | 0.010 | 0.83 |
| 1e-3 | +0.4% (falls on 50%) | +0.009 | 0.051 | 0.68 |
| 1e-2 | +4.8 | +1.09 | 0.085 (a wrecked world) | 0.06 |

**What it shows.**
- **Drowning is ruled out under rule B.** The changed drink carries half its block's loss, yet the step taken is nearly
  orthogonal to the next drink's gradient (0.059).
- **The condition of Sun et al. (2020) fails for the event itself.** Two occurrences of the same changed event, both
  +2, have nearly orthogonal error gradients in P1.5's weights: 0.027 overall and at most 0.11 in any group.
  - So even the step an ideal plasticity gate would choose, along that event's error alone, barely moves the next
    occurrence: −1% at a safe size.
  - At a size that starts to move it, the collateral on the other cells is as large as the change.
- **Gating "when and where" doesn't supply what is missing.** The missing piece is a parameterisation in which one
  occurrence's update carries to the next.
  - The TTT-layer and OML/ANML results get that from an outer loop trained with the inner loop running.
  - P1.5's weights were never trained that way.

**The noise ceiling (`gradient_noise_ceiling.py`, the same 20 episodes, `gradient_noise_ceiling.json`).** At each
drink, two independent 4-draw estimates of the same gradient:

| | Rule A | Rule B |
|---|---:|---:|
| Self-agreement (same drink, independent draws), all weights | 0.78 | **0.78** |
| Self-agreement, by group | 0.68-0.82 | 0.67 (input) to 0.96 (head) |
| Transfer to the next drink (independent draws) | 0.025 | 0.031 |
| **Transfer corrected for the noise** (Spearman's correction, median per pair) | 0.041 | **0.038** |
| Corrected transfer, best group | 0.43 (input) | 0.12 (block 6) |

- **The noise explanation is ruled out.** A 4-draw estimate agrees with itself at 0.78. So the near-zero transfer is
  real: in P1.5's weights, two occurrences of the same changed event ask for nearly orthogonal changes.
- Under rule A, the input layers carry a shared part (0.43). Under rule B, no group does (at most 0.12).

**Limits.**
- One checkpoint, one event (a HUD digit), 20 episodes, off-policy rule-B episodes.

## Why orthogonal, does it hold for another event, and what a frozen P1.5 allows (`event_gradients.py`)

The user asked (11-26) before committing to meta-training. The setup:
- P1.5 checkpoint 10, no update between events.
- **Two rule changes:**
  - drink: +2 instead of +1, 179 events in 20 episodes;
  - food: one more than the game's +6 (cow) or +4 (plant), 54 uncapped events in 20 episodes. The food digit is HUD
    cell 64 (from the pixels, 100% agreement).
- Error gradients are taken over 4 noise draws and stored unit-normalised.

**Stiffness** (Fort et al. 2019: the cosine between examples' gradients), medians:

| | Drink (rule B) | Food (rule B) |
|---|---:|---:|
| Consecutive events, same episode | 0.026 | **0.203** |
| Any two events, same episode | 0.030 | 0.218 |
| Events in different episodes | 0.020 | 0.227 |
| Against the other episodes' mean direction | 0.26 | 0.61 |
| A random map cell's gradient, same frame / next event | 0.000 / 0.000 | 0.001 / 0.000 |
| Best group, consecutive | 0.11 (block 6) | 0.31 (head) |

Drink against food: 0.029. Random cells against each other: 0.011.

- **Both events share structure that unrelated cells don't.** A random cell's gradient is at 0.000 to the event's,
  and the events are at 0.02-0.03 (drink) and 0.20 (food) to each other.
- **Food's is eight times stronger than drink's.** About 7% of a drink gradient's energy lies along what all drinks
  share (0.26 to the other episodes' mean), against about 37% for food (0.61).
- **A reading consistent with the literature, not separated here.**
  - Tangent features align with the directions the training targets varied along (Baratin et al. 2021; Atanasov et
    al. 2021).
  - Within-class stiffness decays as training goes on, "until even stiffness for inputs within the same class is lost"
    (Fort et al. 2019).
  - The drink's increment never varied in training: always +1. The food's did: +6 or +4, and capped. So the world
    would have a shared, adjustable "how much food" direction and no "how much water" one.
  - A competing reading, not ruled out: eating scenes are more alike than drinking scenes.

**Top-k subspace of the other episodes' gradients** (held-out consecutive pairs, projected):
- Drink transfer rises only from 0.026 to 0.063 at k = 8 (positive on 60%).
- Food rises from 0.20 to 0.27 (positive on 79%).
- Principal directions add little over the mean direction.

**One step from P1.5**, sized per group as a share of the group's weight norm, as in `gradient_alignment.py`. Read at
the next event; the true increment is drawn out of 8 draws.

| Direction, size | Drink: +2 drawn | Drink: event loss | Drink: other cells | Food: +1 extra drawn | Food: event loss | Food: other cells |
|---|---:|---:|---:|---:|---:|---:|
| none | 0.013 | | | 0.004 | | |
| own previous event's gradient, 3e-4 | 0.015 | −0.03 (falls 56%) | +0.0006 | **0.077** | −0.42 (71%) | +0.0007 |
| same, 1e-3 | 0.051 | +0.01 (49%) | +0.0093 | **0.191** | −0.30 (59%) | +0.0066 |
| other episodes' mean direction, 3e-4 | 0.036 | −0.37 (91%) | +0.0014 | **0.162** | −0.99 (97%) | +0.0011 |
| same, 1e-3 | **0.182** | −0.79 (79%) | +0.0179 | **0.371** | −1.08 (100%) | +0.0106 |
| own gradient in the others' top-8 subspace, 1e-3 | 0.087 | −0.07 (55%) | +0.0115 | 0.210 | −0.06 (50%) | +0.0081 |

**What it shows:**
- **The failure is event-specific.** For food, one step on the previous eat event's own error carries the change at
  safe sizes: 0.004 → 0.08 at 3e-4, with collateral of +0.0007 per cell. For drink it doesn't (0.015).
- **The shared direction carries both changes far better than the event's own gradient.** This is the mean over 19
  other episodes, which is what a learned plastic direction would converge to.
  - Drink: 0.18 at 1e-3, the loss falls on 79% of events.
  - Food: 0.37, falling on 100%.
  - At that size the collateral, summed over a frame's 80 other cells, exceeds the event's gain: +1.4 against −0.8
    for drink.
- **So within P1.5's own weights, plasticity doesn't carry the drink rule at a cost the world can afford,** even along
  the best shared direction a learned modulator could pick. Food comes closer.
- **That bound is for steps in P1.5's existing weights.** A new plastic layer adds weights of its own and isn't
  limited to those directions. Its inputs still come from P1.5's features, though: it can only separate the events
  those features separate.

**Natural play has persistent errors a fast learner could use** (CPU, `fast_channel_units.json`, rule A, 2,193 drinks
in 150 episodes):
- P1.5 draws the true +1 on 78% of drinks.
- Consecutive drinks' correctness correlates at 0.25 (null ±0.04).
- After a miss, the next drink is missed:
  - 43% of the time 11-50 steps later, against a 31% base rate;
  - 32% at 51-200 steps, against 21%.
- Episodes differ little overall (intraclass correlation 0.06). The persistence is local in time.

## Limits

- One checkpoint, one rule (a HUD digit), off-policy rule-B episodes, 40 episodes.
- The inner learner is plain Adam on every denoiser weight, with no learned rates.
- Doses were chosen by damage on two smoke episodes, which are part of the 40.
