# The past-glimpse route fine-tuned into P1.5: results (12-03)

**The question ([PLAN.md](PLAN.md)):** given the route, do the world's physical predictions use what the eye saw in
earlier frames? If so, does a look's gain behave like an eye's credit should?

**The headline reading.** After 3,000 updates the route alone changes neither the coarse forecast (B) nor TSP's
drawing (C). At every checkpoint the paired gain is within ±0.2%, with intervals across zero or excluding it by
hundredths of a percent, the same as the untrained route. The world loss matches Codex's chooser arm. Through the
belief, the gain is small and concentrated in a few probes. Readings only; the discussion decides what follows.

## Checks

- **Parity:** the runner with the route off reproduces the chooser arm's update 1, all 18 loss terms bit for bit
  (`run/off/parity_train_log.json`).
- **The readout's zero:** P1.5 with the route off gives a route-alone change of exactly 0 on every reading (coarse,
  drawn, native sampler, habituation). With the route switched on untrained, the differences are nonzero, so the
  route is connected.
- **Training gaze:** the route arm keeps P1.5's chooser. The matched route-off chooser arm, at its update 3,000, puts
  4.0× the uniform share on creature windows by day and 1.7× at night; the HUD gets 1.05×
  (`20261202_eye_finetune/run/eval/readout_chooser_3000.json`). The route arm's own policy wasn't read.
  - **Corrected after Codex's review:** these numbers count opportunities to look at a creature. They don't count looks
    whose fine crop resolves something the periphery and history leave open, so they don't show the route had ample
    useful glimpses.
- **Cost (measured before training):** 2.355 → 2.399 s per update (+1.9%, the size of run-to-run spread). Peak memory
  3.05 GiB either way. The credit's extra no-gradient pass: +0.35 s per microbatch, an upper bound.

## Reading 1: is the route used?

Relative gain of a sharp over a blurred glimpse at t, (blur − sharp) / blur, in %, at k = 1. Paired, 95%
episode-bootstrap intervals over the 48 DEV episodes. **Route alone** holds the belief at the sharp branch's.

| Route alone | Untrained | 500 | 1,000 | 2,000 | 3,000 |
|---|---|---|---|---|---|
| Coarse, night creature cells (141) | −0.04 [−0.31, +0.24] | −0.14 [−0.25, −0.02] | +0.09 [−0.03, +0.19] | −0.05 [−0.24, +0.13] | −0.05 [−0.23, +0.14] |
| Coarse, uniform window (1,440) | +0.02 [−0.07, +0.10] | −0.01 [−0.05, +0.03] | −0.02 [−0.08, +0.03] | +0.02 [−0.03, +0.07] | −0.02 [−0.06, +0.02] |
| Coarse, HUD unchanged (755) | −0.13 [−0.29, +0.02] | −0.05 [−0.15, +0.04] | −0.03 [−0.12, +0.06] | −0.16 [−0.26, −0.05] | −0.13 [−0.24, −0.02] |
| Coarse, whole map (3,774) | +0.01 [−0.01, +0.03] | −0.00 [−0.01, +0.01] | −0.01 [−0.02, +0.00] | +0.00 [−0.01, +0.01] | −0.01 [−0.02, −0.00] |
| Drawn (C), night creature cells | −0.05 [−0.17, +0.07] | −0.04 [−0.12, +0.05] | +0.01 [−0.10, +0.13] | +0.08 [−0.03, +0.19] | −0.06 [−0.15, +0.03] |
| Drawn (C), whole map | −0.05 [−0.07, −0.03] | −0.10 [−0.12, −0.07] | −0.08 [−0.10, −0.06] | −0.07 [−0.09, −0.06] | −0.07 [−0.10, −0.04] |

- k = 2..4 look the same: every route-alone cell is within ±0.45%, with no trend over training
  (`run/eval/readout_*.json`, `coarse.route_used` and `drawn.route_used`).
- **Small effects that do exclude zero go against the look:** the drawn whole map (−0.07%) and the unchanged HUD's
  coarse code at 2,000 and 3,000 (−0.13 to −0.16%). A sharp past glimpse makes these forecasts very slightly *worse*.
  This is already present untrained (−0.05% drawn).
- **The native sampler at t + 1:** the route alone is within ±0.1% on the map and the drawn night window, at every
  checkpoint.

**Through the belief too** (the total: the belief follows the glimpse):

| Total | Untrained | 500 | 1,000 | 2,000 | 3,000 |
|---|---|---|---|---|---|
| Coarse, night creature cells | +0.47 [−0.15, +1.24] | +0.47 [−0.22, +1.30] | +0.50 [−0.13, +1.20] | +0.58 [+0.06, +1.16] | +1.17 [+0.41, +2.05] |
| Drawn (C), night creature cells | +0.13 [−0.04, +0.32] | +0.26 [+0.05, +0.51] | +0.32 [+0.12, +0.55] | +0.25 [+0.02, +0.52] | +0.42 [+0.15, +0.74] |
| Coarse, whole map | +1.25 [+0.01, +3.63] | +1.55 [−0.02, +4.77] | +1.66 [−0.03, +5.13] | +1.24 [−0.01, +3.69] | +1.16 [−0.02, +3.60] |

- **The whole-map total is one probe.** Episode 6, frame 88, the HUD window, by day. The player is asleep, one frame
  before energy reaches 9 and two before waking (`s_sleep`, `s_body`). Blurring the HUD there takes the next frame's
  map error from 0.003 to 0.71 at 3,000 (0.40 untrained). The top 5 probes carry 99–101% of the whole-map total;
  without them it is +0.006% untrained and −0.016% at 3,000.
  - **Codex's review (`20261203_past_glimpse_review`) located it:**
    - The energy digit is in cell 66, outside the crop.
    - Blurring the crop's health/food/drink row alone reproduces the jump through the belief. Blurring the terrain or
      inventory row barely changes it.
    - The sharp crop wins on all 16 fresh noise draws.
    - Which digit, and how the model reads it, stays open.
- **The night-creature total:** untrained, 3 probes carry it (−0.03% without them). At 3,000 they carry about half
  (+0.60% without them).
- **This arm can't attribute the growth from 0.47% to 1.17% to the route.** The route alone is zero, and the
  recipe's own training also moves the belief. Separating the two would take this readout on the chooser arm's
  checkpoints with the route off; it isn't run.

**The drawing's ceiling (C):**
- TSP from the real coarse frame scores 2.084 nats per RGB value. From the forecast coarse frame it scores 3.166 at
  3,000.
- The gap is +1.08 [+1.01, +1.16] at 3,000 against +1.01 [+0.94, +1.08] untrained. The route closes none of it.
- **With the real coarse frame,** the belief adds nothing to the drawing: −0.00005 [−0.00015, +0.00006] nats at 3,000.
  This agrees with Codex's `20261203_predictive_eye`.

## Reading 2: does the credit habituate?

Nothing to read. The t + 1 look's route-alone credit on frames t + 2..t + 5 is about 1e-6 on the coarse codes, after
a sharp or a blurred look at t. On the drawing it is about 1e-4 nats. Both are null with intervals across zero at
every checkpoint (`habituation`). With no credit through the route, there is none to habituate.

## Reading 3: how the route's credit ranks windows

Over all 81 cells and k = 1..4:
- **Coarse:** every window kind, by day and by night, reads within ±0.02%.
- **Drawn:** the HUD by day is the only kind clear of zero, and it is negative: −0.08% [−0.11, −0.05] at 3,000. The HUD
  by night reads +0.02%.

So through the route, B and C give the eye no signal to rank windows by.

## Reading 4: does the world get worse?

G1 on the fixed monitor (2,000 windows), route arm against the chooser arm at the same update:

| | Untrained | 500 | 1,000 | 2,000 | 3,000 |
|---|---|---|---|---|---|
| Route arm | 0.0017561 | 0.0017982 | 0.0017648 | 0.0017691 | 0.0017605 |
| Chooser arm (route off) | 0.0017525 (P1.5) | 0.0017832 | 0.0017693 | 0.0017705 | 0.0017675 |
| Ratio | 1.0021 | 1.0084 | 0.9974 | 0.9992 | 0.9960 |

The periphery's effective rank matches to the third decimal (4.913–4.926 in both arms).

## Reading 5: the untrained route

It reads the same as the trained one (the first columns above). The training changed nothing measurable in the
route's use.

## What would explain the null, and what separates the explanations

1. **Little to learn.** A sharp crop may carry almost nothing about future coarse codes beyond the coarse history and
   the belief.
   - **For:** Codex's direct reader of old crop tokens bounds the fine evidence for the next crop at 0.065% of the
     pixel NLL on night creatures, given the real next coarse view. The belief path is about 1% and rests on a few
     events.
   - **Not yet measured:** the same bound for the coarse target, without the real next coarse view.
2. **Learnable but not learned** in 3,000 updates at the continued optimizer's rates. P1.5's physical queries never
   co-adapted with glimpse keys.
   - **Against:** there is no trend at all from 500 to 3,000; a slow learner would show one.
   - **For:** a fine-tune at 1e-5 may be too weak to rewire attention that starts out unused.
3. **Redundant with the belief.** Route alone holds the sharp belief, so any use of the route for what the belief
   already carries is invisible.
   - **Its bound:** the total, about 1% on night creatures.
   - **Not measured:** the readout has no "sharp glimpse, blurred belief" branch.

**What would separate them:**
- **1 against 2:** Codex's direct reader retargeted to the coarse code at t + k, with sharp against blurred old crop
  tokens. If a dedicated reader finds nothing, the target holds nothing for the route; if it finds a clear gain, the
  denoiser didn't learn to use it.
- **3:** one more branch in this readout, about 7 minutes per checkpoint.

Neither is run here.

**Codex's review ran both (`20261203_past_glimpse_review/RESULTS.md`):**
- **Redundancy (3), closed on this panel:** with the belief blurred, sharpening the past glimpse in the route gives
  +0.030% [−0.206, +0.269] on night creatures.
- **The direct coarse reader:** fine tokens cut its error by +0.92% [0.52, 1.33] and +0.83% [0.42, 1.25] (two seeds) on
  the 1,440 uniform windows. On the night-creature subset sharpening makes it worse, by 24% in both seeds.
  - **So:** fine evidence for the coarse target exists in the corpus.
  - **But it doesn't size the world's possible gain:** the reader's own error is 0.068–0.070, against the world's
    0.0127 on the same windows. It's about 5.5× weaker than the world, so its relative gain isn't a bound on the
    world's.
- **The whole route toggled off at the trained weights** worsens night-creature coarse error by 0.58% [0.17, 1.03]. The
  toggle also changes attention normalisation, so this reads the route as a whole, not the value of acuity.

## Files

- `run/eval/readout_<label>.json`: all readings with intervals. The per-probe `.npz` files stay out of git (46–75 MB
  each).
- `run/eval/monitor_<label>.json`, `run/route/chooser/train_log.json`, and `run/logs/`.
- Checkpoints are in `run/route/chooser/model_{500,1000,2000,3000}.pt`, not in git.
