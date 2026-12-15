# AP1 world 1's S1 against P1.5 and P1.6

What is compared: S1 on AP1 world 1's final checkpoint (`ckpt_10`, 25.6 M frames; evaluation version 4) against
P1.5's and P1.6's (version 3), from the saved results only.
- Every table is printed by [compare.py](compare.py), with output in [compare.txt](compare.txt).
- P1.5 − P1.6 is the run-to-run yardstick where a section exists in all three.
- One world seed each. Differences within that yardstick are not readings.

**Comparability.** Both versions draw the same 30,000 DEV moments: the same rule and seed 0, in `s1.one_step` and
`ap1.replay`. They differ in two ways that matter:
1. **Looks.** Version 3 replays history with seeded uniform looks. Version 4 uses the published eye (v3521), which
   puts 10.8% of its looks on the HUD rows (uniform: 28.6%) and 4.0% on the player window.
2. **The sample.** Version 4 conditions on the sensed displacement and the place memory, and its classifier
   conditions on the sensed displacement instead of the fixation.

Anything that reads the HUD through the glimpse, or scores crops, carries confound 1.

## Sections both versions have

| Reading | AP1 | P1.5 | P1.6 | Status |
|---|---:|---:|---:|---|
| Perception blocker | passed | passed | passed | same |
| Night presence recall, rings 1-2 / 1-4 | 0.962 / 0.854 | 0.965 / 0.865 | 0.963 / 0.858 | same |
| Night arrow recall, rings 1-2 / 1-4 | 0.834 / 0.756 | 0.854 / 0.776 | 0.842 / 0.765 | AP1 −0.01..−0.02, about 1-2 se, unresolved |
| Belief, mean achievement AP | 0.869 | 0.875 | 0.875 | same overall |
| Belief AP, make_iron_pickaxe | 0.777 | 0.827 | 0.820 | **AP1 −0.047** (yardstick 0.007) |
| Belief AP, collect_iron / collect_diamond | 0.941 / 0.073 | 0.948 / 0.084 | 0.950 / 0.082 | AP1 −0.008 / −0.010 (yardstick 0.002) |
| Belief HUD exact: wood / iron_pickaxe | 0.474 / 0.844 | 0.501 / 0.858 | 0.499 / 0.860 | AP1 −0.026 / −0.016 (yardstick 0.002) |
| Belief HUD exact: food / drink | 0.346 / 0.428 | 0.321 / 0.409 | 0.340 / 0.424 | AP1 higher, within the yardstick |
| HUD exact from the current percept (all 16) | 0.921 | 0.930 | 0.925 | AP1 lower: **confound 1** |
| HUD exact from the last 8 steps (all 16) | 0.869 | 0.882 | 0.876 | AP1 lower: confound 1 |
| Departed creatures, belief AP (16 strata) | ≈ | ≈ | ≈ | same; zombies 17-64 steps +0.020 |
| Generated vs real classifier accuracy | 0.913 | 0.920 | 0.874 | yardstick 0.046, so too noisy to read; conditions differ |
| Generated zombies / real (mean visible) | 0.373 / 0.421 (−11%) | 0.391 / 0.421 (−7%) | 0.389 / 0.424 (−8%) | AP1 slightly fewer zombies |
| Generated cows, skeletons, arrows / real | −12%, −16%, −46% | −14%, −18%, −48% | −13%, −22%, −52% | same; all lose half the arrows |
| Reactive reward calibration: nll / ece | 0.0068 / 0.00043 | 0.0064 / 0.00006 | 0.0067 / 0.00008 | ece higher, all tiny |
| Glimpse likelihood, nats/pixel: all / night | 2.041 / 2.798 | 2.011 / 2.716 | 2.012 / 2.716 | **confound 1** (see below) |
| Same crops' copy-previous baseline | 3.784 | 3.680 | 3.680 | AP1's crops are harder |
| Glimpse likelihood ÷ baseline | 0.539 | 0.547 | 0.547 | AP1 slightly better, relative |

## AP1-only sections

**The eye against a paired uniform history** (forecast nll on all 304,898 DEV frames):

| Forecast | Eye | Uniform | Delta (se) |
|---|---:|---:|---:|
| reward | 0.0741 | 0.0829 | −0.0089 (0.0004) |
| changed reward | 0.752 | 0.888 | −0.136 (0.005) |
| termination | 0.758 | 1.499 | −0.741 (0.035) |
| continuation | 0.00087 | 0.00045 | **+0.00042 (0.00003)** |
| joint | 0.0774 | 0.0883 | −0.0109 (0.0005) |

**Place memory** (first 4,096 draws; generated ground accuracy; periphery MSE with the store against an empty store):

| Cohort | Cells | Ground from real | Ground from generated | MSE, store vs empty |
|---|---:|---:|---:|---:|
| Recent places (8 steps or less) | 238,310 | 0.989 | 0.982 | 0.0111 vs 0.0120 |
| Returns, last seen more than 8 steps ago | 4,639 | 0.988 | **0.945** | **0.041 vs 0.199** |
| Returns after 257+ steps | 488 | 0.986 | 0.922 | 0.055 vs 0.182 |
| Returns after a change that was seen | 310 | 0.981 | **0.671** | 0.119 vs 0.262 |
| Never seen before | 5,020 | 0.994 | 0.701 | 0.197 vs 0.198 |

Further readings:
- **Changed on return** (65 cells in 58 games; the new value was not yet observed): the world draws the old ground 43%
  of the time (empty store: 0%) and the new ground 14% (empty store: 14%).
- **Current frame:** zeroing the record raises HUD error from 0.004 to 0.65, so the record carries the HUD. Map error
  while moving is 0.0305 with the store against 0.0405 empty (−25%), and 0.208 with the address held.

**Movement:**
- **Exact camera shift of the generated frame:** 0.977 with the sensed displacement, the same as real frames.
- **Address held at the previous step:** 0.205 in all, 0.004 into open cells.
- **192 simulator forks with the address held:**
  - open 0.013, blocked 1.000, open versus blocked at one state 0.000;
  - supplying the sensed displacement adds +0.98;
  - choosing the command with the best immediate reward 0.938 (regret 0.013, random 0.617).

## Readings (one seed; competing explanations kept open)

1. **Same as P1.5 and P1.6:** perception, departed-creature tracking, most achievements, calibration, and the
   arrow and cow losses in generated frames.
2. **Better:**
   - the place memory redraws returns that the 8-frame window cannot reach: −80% periphery error, ground 0.945;
   - the eye improves outcome forecasts;
   - held-out G1 is −12% against P1.5. On fixed looks (v1021) checkpoint 4 to 5 still improved 7.3%, against P1.5's
     uniform 5% ([20261215_ap1_look_rescoring](../20261215_ap1_look_rescoring/RESULTS.md)). So the lead is mostly a
     better world, with a few points possibly from the training looks resembling uniform.
3. **Worse:**
   - **The belief's late game:** iron pickaxe, iron, diamond, and the wood and iron-pickaxe counts. Not explained.
   - **Continuation under the eye doubles.** Competing explanations: the eye's 10.8% HUD looks read health less often
     than uniform's 28.6%, or something else in the eye's history.
   - **Changed places stay stale** (0.671). The ridge store averages new writes with old ones.
   - **Slightly fewer generated zombies.**
4. **Not P1.5's movement test.** AP1's denoiser follows the address it is given. With the address held it does not
   move. Whether the world can infer movement from the action alone, as P1.5 must, is not measured here. The 12-15
   movement study showed that a separate sampled displacement gives 97.6%.
5. **Confounded by looks:** the HUD-from-percept controls and the glimpse likelihood. AP1 is slightly better
   relative to the copy-previous baseline of the same crops.
