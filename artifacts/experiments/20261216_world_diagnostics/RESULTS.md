# Results: world diagnostics on AP1 world 1 (12-16)

Readings for Codex to check; no fix is proposed. Raw numbers: `cpu_readings.json`, `creatures_gpu.json`,
`belief_gpu.json`; logs beside them. All on checkpoint 10, DEV. Intervals are 95%, resampling episodes.

## 1. Danger: the one-step outcome forecast on real histories (`cpu_readings.py`)

Generated against real rates over the same 30,000 S1 moments, by the situation at t−1. Negative rewards on both sides
(corrected 12-16 after Codex's check: health drops masked by an achievement are not negative rewards).

| Situation | Moments | Eye history: generated − real | Uniform history: generated − real |
|---|---|---|---|
| All, negative reward | 30,000 | −0.0008 [−0.0021, +0.0005] | −0.0046 [−0.0062, −0.0031] |
| All, death | 30,000 | −0.0004 [−0.0009, +0.0001] | −0.0016 [−0.0022, −0.0011] |
| Zombie adjacent, negative reward | 3,429 | −0.011 [−0.020, −0.003] (0.120 vs 0.131) | −0.041 [−0.051, −0.031] (0.091 vs 0.131) |
| Zombie adjacent, death | 3,429 | −0.003 [−0.007, +0.001] (0.020 vs 0.023) | −0.013 [−0.018, −0.009] (0.010 vs 0.023) |
| Skeleton within 4, negative reward | 5,915 | −0.008 [−0.012, −0.005] (0.018 vs 0.026) | −0.011 [−0.016, −0.007] (0.015 vs 0.026) |
| Arrow within 2, negative reward | 1,945 | −0.014 [−0.023, −0.004] (0.024 vs 0.038) | −0.020 [−0.029, −0.010] (0.019 vs 0.038) |
| Health 3 or less, death | 2,313 | −0.004 [−0.009, +0.001] (0.019 vs 0.024) | −0.015 [−0.021, −0.010] (0.009 vs 0.024) |
| Night, death | 9,905 | −0.0012 [−0.0021, −0.0004] (0.0030 vs 0.0042) | −0.0032 [−0.0045, −0.0022] (0.0010 vs 0.0042) |
| None of these, negative reward | 12,611 | +0.0014 (0.0019 vs 0.0005) | the same |

- With the eye's history, overall negative rewards and deaths are within their intervals; near threats negative rewards
  are short (zombie adjacent −8%, skeletons −32%, arrows −36% of the real rate), and night deaths are short (−29%).
- With uniform looks the same world under-forecasts throughout: negative rewards −24%, deaths −58% overall.
  (12-17, Codex: these are one sampled draw. Integrating the forecast probabilities over the same moments gives
  expected deaths 45.9 uniform, 74.3 with the eye, 84 real, so the uniform shortfall is about 45%. Crossing the last
  look with the earlier look history shows both contribute: the earlier history alone adds 19.6 expected deaths
  [14.6, 25.1], the last look alone 18.1 [12.0, 25.3]. With the eye, night deaths are −0.00059 [−0.00133, +0.00010]
  on that scale, so the night shortfall above is less conclusive.)
- The outcome forecast depends on threat evidence the eye acquires. A dream whose frames lose creatures (section 2)
  removes that evidence.

## 2. Creatures

### One step, final draws (`cpu_readings.py`, S1's saved samples)

A creature seen at t−1 counts as drawn if the reader finds its kind in the 3x3 around its t−1 place in frame t.

| Kind | Real one stayed | Moved | Gone (drawn anyway) | Day | Night |
|---|---|---|---|---|---|
| Zombies (eye) | 0.911 | 0.883 | 0.312 | 0.941 | 0.809 |
| Cows | 0.869 | 0.865 | 0.215 | 0.909 | 0.742 |
| Skeletons | 0.737 | 0.712 | 0.326 | 0.832 | 0.548 |
| Arrows | — | 0.246 | 0.097 | 0.282 | 0.117 |

- Motion is not the cause (stayed and moved within 3 points for every kind); night is (zombies −13, cows −17,
  skeletons −28 points).
- The world is under-confident both ways: present creatures dropped, gone ones still drawn 10–33% of the time.
- Uniform history gives nearly the same rates (zombies 0.863 against 0.883); the loss is not the eye's.

### Inside the sampler (`creatures_gpu.py`)

Up to 300 opportunities per kind (t ≤ 300), uniform look history, the canonical replay with read-only probes: the
predicted clean frame after each of the four passes from noise, and one evaluation from the real frame noised to
signal 0.25, 0.5 and 0.75 at the matching pass's code (same context, memory, place read and position). Controls: 300
frames with no creature in view at t−1 or t.

| Kind | Real | Pass 1 | Pass 2 | Pass 3 | Pass 4 = final | Real at 0.25 | Real at 0.5 | Real at 0.75 |
|---|---|---|---|---|---|---|---|---|
| Zombies | 0.977 | 0.830 | 0.850 | 0.887 | 0.897 | 0.823 | 0.900 | 0.940 |
| Cows | 0.953 | 0.263 | 0.533 | 0.820 | 0.853 | 0.577 | 0.873 | 0.937 |
| Skeletons | 0.920 | 0.170 | 0.337 | 0.657 | 0.723 | 0.367 | 0.707 | 0.837 |
| Arrows | 0.720 | 0.277 | 0.287 | 0.260 | 0.287 | 0.277 | 0.283 | 0.450 |
| Skeletons, night | 0.830 | 0.141 | 0.230 | 0.459 | 0.541 | 0.215 | 0.467 | 0.644 |
| Zombies, night | 0.964 | 0.739 | 0.775 | 0.797 | 0.812 | 0.725 | 0.819 | 0.884 |
| No creature (false) | 0 | 0 | 0 | 0.003 | 0.003 | 0 | 0 | 0 |

(Skeletons night: [0.450, 0.632] at pass 4, [0.561, 0.731] at real 0.75; other intervals in the JSON, ±0.03–0.09.)

- **Correction (Codex, 12-16, `20261216_prospective_choice/DIAGNOSTICS.md`): this table scores the player's own cell.**
  The 3x3 test includes cell 31 when the creature was adjacent; S1's reader was never fitted there (it assigned a
  creature to it on 284 of 300 generated empty frames), and `cpu_readings.py` already excludes it. With it masked the
  rates move by up to 7.97 points (`center_excluded.json` there).
- **The sampler loses few of the slower creatures, but arrows (corrected 12-17; this line first said it drops
  none).** Rising totals hid individual losses. Tracking the same simulator slot, among creatures detected at one of
  the first three passes, the final pass misses zombies 9/265, cows 4/249, skeletons 6/193 and arrows 19/86 (22%).
  For arrows the larger loss is earlier: 142 of 228 never register in the first three passes.
- **From context alone (pass 1, pure noise)** the prediction shows zombies (0.83) but few cows (0.26), skeletons
  (0.17) or arrows (0.28). A posterior mean over uncertain motion blurs a sprite, so this level alone cannot separate
  weak evidence from motion averaging; the CPU split above shows motion does not change the final rate.
- **The sampler's own partial frame is nearly as good as the real frame at the same signal level** (pass 3 against
  real at 0.5: cows 0.820 / 0.873, skeletons 0.657 / 0.707, zombies 0.887 / 0.900). The final frame sits at about
  the half-signal real level.
- **Even from a mostly real frame (0.75) one evaluation loses arrows (0.45 against 0.72) and night skeletons (0.64
  against 0.83).** For those the denoiser's own reading of a near-real input is lossy, before any sampling.
- False creatures in empty views: 1 of 300 (night) in one fixed interior 3x3 patch. Over all 62 eligible cells
  (Codex): 15 of 300 generated frames against 3 of 300 real ones, 14 of the 15 at the screen's edge, where an arrival
  is a plausible future.

## 3. Late-game belief (`belief_gpu.py`)

S1.2's MLP probe (two seeds, train-400 to DEV), uniform look histories, four levels of the same frames.

| Level (width) | Iron pickaxe made, AP: AP1 / P1.5 | Diamond collected, AP | Wood count exact | Food exact | Health exact | Mean achievement AP |
|---|---|---|---|---|---|---|
| Current percept (1,931) | 0.995 / 0.993 | 0.577 / 0.414 | 0.946 / 0.942 | 0.912 / 0.916 | 0.878 / 0.891 | 0.917 / 0.910 |
| Belief input (256) | 0.999 / 1.000 | 0.157 / 0.178 | 0.866 / 0.876 | 0.521 / 0.591 | 0.982 / 0.986 | 0.898 / 0.899 |
| Belief before percept | 0.775 / 0.791 | 0.085 / 0.079 | 0.455 / 0.463 | 0.332 / 0.315 | 0.958 / 0.951 | 0.871 / 0.871 |
| Belief after percept | 0.783 / 0.827 | 0.074 / 0.084 | 0.472 / 0.501 | 0.346 / 0.321 | 0.991 / 0.987 | 0.870 / 0.875 |

- AP1 is not behind at the percept or at Mamba's input.
- The gap appears between the probes before and after the current frame: iron pickaxe +0.008 for AP1 against +0.037
  for P1.5 (before the frame the gap is 0.016, after it 0.044). One seed per world. (Corrected 12-17, Codex: four
  independent finite-capacity probes can't pin this on Mamba's update rule alone. Diamond has 5 positive fitting
  games, 1 calibration and 12 DEV; read only the iron pickaxe.)
- Shared by both worlds: Mamba's state drops most inventory facts its input carries (iron pickaxe 0.999 to about
  0.80; wood count 0.87 to about 0.48), while health stays at 0.99. The 256-wide embedding already loses diamond
  (0.58 to 0.16) and food (0.91 to 0.52).
- A competing explanation, not tested: Classic's inventory bar is in every frame and the denoiser reads earlier frames
  directly, so nothing requires Mamba to carry it; the outcome forecasts read the belief and need health. The probe
  that matters for AW1 is on the representations the motor tokens will read.

## 4. Changed places shown stale (`cpu_readings.py`, Codex's 310 returns)

| New sightings / all sightings | Returns | Intact: drawn new / old | Empty store (prior) | Record zeroed | Held |
|---|---|---|---|---|---|
| under 1/3 | 84 | 0.61 / 0.30 | 0.42 / 0.37 | 0.58 / 0.27 | 0.46 / 0.26 |
| 1/3 to 1/2 | 57 | 0.53 / 0.28 | 0.39 / 0.30 | 0.54 / 0.28 | 0.33 / 0.33 |
| 1/2 to 2/3 | 62 | 0.69 / 0.18 | 0.39 / 0.29 | 0.68 / 0.21 | 0.47 / 0.34 |
| 2/3 or more | 107 | 0.79 / 0.11 | 0.42 / 0.29 | 0.78 / 0.12 | 0.46 / 0.24 |

Logistic fit of drawn-new: log(new/old count) +0.198 (SE 0.082); log gap −0.045 (SE 0.099); exact pose +0.014
(SE 0.244).

- What is drawn follows the count of new against old sightings, not the time since the change or the pose's
  exactness. The record does not matter (zeroed ≈ intact). The empty store draws new about 0.40 at every level.
- This matches the code: each place read is a weighted ridge regression over every write, with no recency term.

## Limits

- One world seed. The readers are S1's frozen readers; generated tokens may sit off their training manifold.
- The per-pass and noised-target evaluations are inference probes at one seed per frame.
- The GPU creature panel caps t at 300 and samples 300 opportunities per kind; its rates differ from the CPU panel's
  by panel (zombies 0.897 against 0.863 with uniform history).
