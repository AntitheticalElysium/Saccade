# AP1 world 1's S1 against P1.5 and P1.6

What is compared: S1 on AP1 world 1's final checkpoint (`ckpt_10`, 25.6 M frames; evaluation version 4) against
P1.5's and P1.6's (version 3), from the saved results, plus two runs (12-16):
- P1.5 and P1.6 on AP1's place and movement panels;
- AP1's S1 with the eye held uniform.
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
| HUD exact from the current percept (all 16) | 0.921 | 0.930 | 0.925 | the looks: 0.928 with uniform looks |
| HUD exact from the last 8 steps (all 16) | 0.869 | 0.882 | 0.876 | the looks: 0.883 with uniform looks |
| Departed creatures, belief AP (16 strata) | ≈ | ≈ | ≈ | same; zombies 17-64 steps +0.020 |
| Generated vs real classifier accuracy | 0.913 | 0.920 | 0.874 | yardstick 0.046, so too noisy to read; conditions differ |
| Generated zombies / real (mean visible) | 0.373 / 0.421 (−11%) | 0.391 / 0.421 (−7%) | 0.389 / 0.424 (−8%) | AP1 slightly fewer zombies |
| Generated cows, skeletons, arrows / real | −12%, −16%, −46% | −14%, −18%, −48% | −13%, −22%, −52% | same; all lose half the arrows |
| Reactive reward calibration: nll / ece | 0.0068 / 0.00043 | 0.0064 / 0.00006 | 0.0067 / 0.00008 | ece higher, all tiny |
| Glimpse likelihood, nats/pixel: all / night | 2.041 / 2.798 | 2.011 / 2.716 | 2.012 / 2.716 | on identical crops AP1 is worse: 2.106 (below) |
| Same crops' copy-previous baseline | 3.784 | 3.680 | 3.680 | AP1's crops are harder |
| Glimpse likelihood ÷ baseline | 0.539 | 0.547 | 0.547 | the eye's crops; 0.572 on identical crops (below) |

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

## P1.5 and P1.6 on AP1's place and movement panels ([baseline_panels.py](baseline_panels.py), 12-16)

What it separates: AP1's place memory and sensed displacement against worlds that have neither.
- The same 30,000 moments. The draw rule reproduces AP1's saved (episode, time) pairs one for one.
- Each world uses its own sampler (real 8-frame history, seeded uniform looks) and its own checkpoint-bound reader.
- Place cohorts use the first 4,096 moments, as AP1's panel does. Movement uses all 30,000.
- Output in `run/baseline_panels.json`.
- The first attempt failed after the P1.5 encode, on a shape bug in the script (`run/baseline_panels_failed.log`). The
  periphery error is per cell [n, 63]. It was fixed and rerun.

**Ground accuracy of generated cells.** "Empty store", "held" and "zero record" are AP1's own paired controls on the
same moments. 95% intervals are episode-clustered.

| Cohort | Cells | AP1 | AP1, empty store | AP1, address held | P1.5 | P1.6 |
|---|---:|---:|---:|---:|---:|---:|
| Recent places (8 steps or less) | 238,310 | 0.982 | 0.979 | 0.892 | 0.963 | 0.963 |
| Recent, after a seen change | 16,597 | 0.962 | 0.958 | 0.794 | 0.911 | 0.910 |
| Returns, last seen more than 8 steps ago | 4,639 | **0.945** | 0.679 | 0.723 | **0.681** [0.663, 0.699] | **0.681** [0.665, 0.699] |
| Returns after 257+ steps | 488 | 0.922 | 0.682 | 0.754 | 0.633 | 0.631 |
| Returns after a change that was seen | 310 | 0.671 | 0.406 | 0.439 | 0.387 | 0.397 |
| Never seen before | 5,020 | 0.701 | 0.700 | 0.729 | 0.702 | 0.700 |
| Changed since the last view | 449 | 0.951 | 0.967 | 0.953 | 0.929 | 0.944 |

Periphery MSE on returns after 8+ steps: AP1 0.041; empty store 0.199; P1.5 0.197; P1.6 0.200.

**Movement: exact camera shift of the generated frame, on 13,550 move commands (10,648 into open cells).**

| Source | Exact | Open | Blocked |
|---|---:|---:|---:|
| AP1, real frames (readout ceiling) | 0.977 | 0.975 | 0.986 |
| AP1, sensed displacement | 0.977 | 0.974 | 0.988 |
| AP1, address held (first 4,096) | 0.205 | 0.004 | 0.984 |
| P1.5 / P1.6, real frames (readout ceiling) | 0.974 / 0.974 | 0.972 / 0.971 | 0.982 / 0.983 |
| P1.5 / P1.6, from the action alone | 0.967 / 0.966 | **0.963 / 0.962** | 0.980 / 0.980 |

Readings:
- **Returns are the store.** Without its store, AP1 is P1.5 on returns (0.679 against 0.681). With it, 0.945. Returns
  after a seen change rise in the same way (0.406 to 0.671; P1.5 0.387), so "stale" holds against AP1's own stable
  returns, not against a world without the store.
- **The within-window edge is the displacement, not the store.** AP1 with an empty store is 0.979 on recent places,
  against P1.5's 0.963. With the address held it drops to 0.892.
  - Competing explanation: other differences in AP1's recipe.
  - The separating control would be AP1 with a sampled displacement, which is not measured.
- **P1.5 and P1.6 infer movement from the action**, within about one point of their readout ceiling (0.963 against
  0.972 into open cells). AP1 does not: it follows the displacement it is given.
- **Nobody draws never-seen cells** (0.70 for every world): a floor shared by all.

## The same checkpoint with the eye held uniform ([s1_uniform.py](s1_uniform.py), 12-16)

This separates AP1's world from its look policy.
- History is replayed with version 3's seeded uniform looks. The copy-previous baseline matches P1.5's (3.6795), so the
  scored crops are identical.
- Generation samples looks uniformly over the same 49 positions.
- Two patches: `ap1.validate_eye` returns 0 (Evaluation's own `uniform_no_release` path), and only `saccade/model.py`'s
  digest is taken from the checkpoint (3434edcd's bit-identical route).
- Output in `run/s1_uniform/results.json`. [compare.py](compare.py) prints it as `AP1-u`.

Two checks:
- S1.1 perception equals AP1's to 3 decimals in all 20 rows, because periphery tokens do not depend on the fixation.
- Place memory and movement are unchanged: returns after 8+ steps 0.944 (eye 0.945), after a seen change 0.655
  (0.671), sensed movement 0.977 (0.977).

| Reading | AP1, eye | AP1, uniform | P1.5 | P1.6 | Cause |
|---|---:|---:|---:|---:|---|
| HUD exact from the current percept: all 16 / body 4 | 0.921 / 0.909 | 0.928 / 0.918 | 0.930 / 0.919 | 0.925 / 0.908 | the looks |
| HUD exact from the last 8 steps: all 16 / body 4 | 0.869 / 0.762 | 0.883 / 0.795 | 0.882 / 0.784 | 0.876 / 0.773 | the looks |
| Belief AP, make_iron_pickaxe | 0.777 | 0.783 | 0.827 | 0.820 | the world |
| Belief AP, collect_iron / collect_diamond | 0.941 / 0.073 | 0.941 / 0.074 | 0.948 / 0.084 | 0.950 / 0.082 | the world |
| Belief HUD exact, wood / iron_pickaxe | 0.474 / 0.844 | 0.472 / 0.846 | 0.501 / 0.858 | 0.499 / 0.860 | the world |
| Departed zombies, belief AP, 1-4 / 17-64 steps | 0.235 / 0.387 | 0.205 / 0.351 | 0.227 / 0.363 | 0.240 / 0.372 | the eye adds about 0.03 |
| Generated zombies / real | −11% | −13% | −7% | −8% | the world |
| Reactive reward: nll / ece | 0.00685 / 0.00043 | 0.00754 / 0.00044 | 0.00640 / 0.00006 | 0.00669 / 0.00008 | ece: the world; the eye recovers nll |
| Reactive continuation nll | 4.2e-7 | 1.9e-6 | 1.1e-7 | 6.2e-8 | the world; tiny in absolute terms |
| Generated vs real classifier | 0.913 | 0.886 | 0.920 | 0.874 | too noisy to read |
| Glimpse likelihood: all / day / night | 2.041 / 1.667 / 2.798 | 2.106 / 1.796 / 2.734 | 2.011 / 1.663 / 2.716 | 2.012 / 1.664 / 2.716 | on identical crops AP1 is worse |
| Same crops' copy-previous baseline | 3.784 | 3.680 | 3.680 | 3.680 | identical crops |
| Glimpse likelihood ÷ baseline | 0.539 | 0.572 | 0.547 | 0.547 | the earlier "slightly better" was the looks |

The glimpse result, against P1.5's crops one for one, is +0.095 nats/pixel: +0.133 by day, +0.018 at night.
- Competing explanation: after its release, the eye supplied 80% of AP1's training looks (`training_share` 0.8). Uniform
  crops, with more HUD, are rarer in AP1's training than in P1.5's.
- Separating control, not run: P1.5 scored on AP1's eye crops.

Replay time: 3,826 s, against the original's 3,325 s with the old route. The slowdown is confined to groups 2-9, a
30-minute window. Groups 1 and 10-32 were 10% and 12% faster. That fits other load on the machine, but it is not
established.

## Readings (one seed; competing explanations kept open)

1. **Same as P1.5 and P1.6:** perception, departed-creature tracking, most achievements, calibration, and the
   arrow and cow losses in generated frames.
2. **Better:**
   - the place memory redraws returns that the 8-frame window cannot reach: ground 0.945, against 0.681 for P1.5 and
     P1.6, and 0.679 for AP1's own empty store. Periphery error 0.041 against 0.197;
   - the eye improves outcome forecasts;
   - held-out G1 is −12% against P1.5. On fixed looks (v1021) checkpoint 4 to 5 still improved 7.3%, against P1.5's
     uniform 5% ([20261215_ap1_look_rescoring](../20261215_ap1_look_rescoring/RESULTS.md)). So the lead is mostly a
     better world, with a few points possibly from the training looks resembling uniform.
3. **Worse:**
   - **The belief's late game:** iron pickaxe, iron, diamond, and the wood and iron-pickaxe counts. It persists with
     uniform looks, so it comes from the world. Not explained.
   - **Glimpse prediction on identical crops:** 2.106 against 2.011 nats/pixel, mostly by day. The training-look
     distribution is not separated.
   - **Continuation under the eye doubles.** Competing explanations: the eye's 10.8% HUD looks read health less often
     than uniform's 28.6%, or something else in the eye's history.
   - **Changed places stay stale** (0.671). The ridge store averages new writes with old ones.
   - **Slightly fewer generated zombies, and a higher reward ece.** Both persist with uniform looks.
4. **Movement: P1.5 infers it, AP1 is told.** From the action alone P1.5 and P1.6 move exactly 96.3% / 96.2% of
   the time into open cells (readout ceiling 97.2%). AP1 reaches 97.4% with the sensed displacement and 0.4% with the
   address held. The 12-15 movement study showed that a separate sampled displacement gives 97.6%.
5. **Resolved by the uniform-look run:**
   - the HUD-from-percept gap was the looks (uniform 0.928, against 0.930 / 0.925);
   - the glimpse likelihood's apparent relative edge was the looks too (0.572 on identical crops, against 0.547);
   - the eye adds about 0.03 AP to departed-zombie tracking. With uniform looks, AP1 tracks them slightly below
     P1.5 / P1.6.
