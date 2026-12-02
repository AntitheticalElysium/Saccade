# The learned eye fine-tuned into P1.5: results

Readings only. Choices about the architecture are for discussion (the user, 12-03).

## The paired GPU preflight (12-03 03:5x, `run/preflight.json`)

**The setup:**
- One real training chunk (16 × 64 new frames) with an episode start, the gaze head opened, and P1.5's weights and draws.
- Each optimisation alone and all together, against the native look pass and a native repeat.

| Arm | Fixations | Reward, beliefs, carry, policy | Gaze gradient | Total gradient | Clip norm |
|---|---|---|---:|---:|---:|
| Native repeat | identical | bit-equal | 1.1e-4 | 1.21% | 0.39% |
| World step stops at the last K/V | identical | bit-equal | 1.5e-4 | 1.18% | 0.52% |
| Only the used crops encoded | identical | bit-equal | 1.4e-4 | 1.68% | 0.95% |
| Fixed-layout Mamba | identical | bit-equal | 1.5e-4 | 1.54% | 1.05% |
| All three | identical | bit-equal | 1.7e-4 | 1.64% | 1.15% |

**Applying the declared rule:**
- The rule: identical fixations, and every quantity within max(1e-3, twice the native repeat).
- Tolerances: total gradient 2.43%, clip norm 0.78%.
- **Passed:** the world step. **Failed:** the crops and Mamba arms, both on the clip norm only.
- The training run uses the world step alone (`run/eye/fast.json`).

**Two facts the rule's outcome rests on:**
- All three optimisations leave every look-pass output bit-equal: fixations, both drive branches, carried belief, policy.
- The differences that failed are in the world's gradient after its own backward. That backward is not deterministic:
  the native repeat alone moved the total gradient by 1.21% and the clip norm by 0.39%.
- A single repeat is a thin estimate of that floor. Re-testing the two with several native repeats is the open follow-up;
  they are excluded until then.

**Whole updates, warmed** (look pass, look backward, world forward and backward):
- Native: 6.15 s.
- With the world step: 5.80 s.
- Peak allocation 3.36 GiB.

## Smoke runs

**The eye arm, warm updates 2–3:** 5.6–5.7 s per update.

| Part | Time |
|---|---:|
| Look pass | 2.45–2.54 s |
| … world step and look | 1.34–1.42 s |
| … belief | 0.87 s |
| … crops | 0.12 s |
| … perception and record | 0.05 s |
| … prefix context | 0.07 s |
| Look backward | 0.84–0.88 s |
| World update | 2.25 s |

- Peak 3.53 GiB.
- **At initialisation:** the policy is uniform (entropy 3.892 = log 49); the drive has mean 0.56 and normalised scale
  1.46; the clip rate is 0–0.2%.
- **The gaze gradient into the shared blocks** starts near 1e-4: the head's last layer starts at zero.

**The chooser arm:** 2.26 s per update (world 2.19 s).

**The readout at the start** (uniform policy): lift 1.00 on every category. The drive at the chosen windows is 0.89 on
creature windows against 0.56 entity-free and 0.63 HUD (64-frame smoke, 2 episodes, daytime only). That ordering is the
one `20261123_look_information` measured.

**The habituation smoke:** at the uniform start the policy's mass on w is identical in both branches, as it must be;
the drive difference is computed (7 probes).

**Eye training started at 04:02.**

## The eye arm's training (04:02–08:46, 3,000 updates, `run/eye/train_log.json`)

Means over ±50 updates (`summarise.py`). The drive is the raw L2 belief change at the chosen window, before normalisation.

| Update | Entropy | Max probability | Drive, mean | Drive scale (p95 − p5) | Gaze forecast | Gaze gradient, shared blocks | World gradient | s / update |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3.887 | 0.023 | 0.59 | 1.52 | 3.97 | 0.0201 | 4.52 | 10.0 (warm-up) |
| 500 | 1.260 | 0.803 | 1.56 | 3.30 | 1.34 | 0.0004 | 6.12 | 5.63 |
| 1,000 | 1.255 | 0.804 | 1.45 | 3.20 | 1.30 | 0.0002 | 5.88 | 5.67 |
| 2,000 | 1.254 | 0.804 | 1.37 | 3.02 | 1.28 | 0.0001 | 5.87 | 5.78 |
| 3,000 | 1.254 | 0.804 | 1.20 | 3.08 | 1.27 | 0.0001 | 7.25 | 5.66 |

**What the curve shows:**
- **The learned part of the policy became one-hot between updates 60 and 150**, as the learning-rate warm-up ended (100
  updates). Entropy 3.86 at update 60, 2.05 at 100, 1.31 at 150. With the 0.2 floor, a one-hot softmax gives entropy
  1.2531 and maximum probability 0.8041; from update 1,000 on the policy sits within 0.002 of both.
- **The drive at the chosen windows rose from 0.58 to about 1.6 over the same 100 updates**, then eased to 1.20 by
  3,000. Where the chosen windows are is the readout's question (below).
- **The gaze forecast** (P1.5's head that predicts the gaze, trained on the executed policy) fell from 3.97 to 1.27 nats.
  The executed policy's own entropy, 1.254, is the floor for that loss.
- **The eye's gradient into the shared blocks** fell from 0.02 at update 10 to about 1e-4, against a world gradient of
  6–8 (both before the global clip). The clip rate of the normalised drive was 0 after the first updates.
- **Cost:** 5.6–5.8 s per update throughout; peak 3.55 GiB.

## The readings after training

**12-03 08:46: the first readout ran out of memory** (`run/logs/readout-eye-3000.oom.log`). It ran 16 episodes × 256
frames per pass, four times a training micro-batch's frames; the record scan's states needed another 1.27 GiB. The
smoke (2 episodes × 64 frames) could not catch it.
- **The fix:** 4 episodes per pass (`eval.readout_batch`), the same 1,024 frames as a training micro-batch. Gaze draws
  are seeded per pass, so the start and every checkpoint share one protocol.
- **Two controls added:** the full-panel start readout and start habituation. The smoke's 112 frames were the only
  start readings. The drive part of habituation also depends on how the world absorbs a crop, so it needs the
  untrained eye's value on the same panel.
- **The smoke's outputs** were renamed `run/eval/*_smoke_start.json`, and smoke labels now carry `smoke_`.
- **The queue resumed** from the readout (`run.sh readout-eye-3000`).
- **12-03 09:01, two re-runs before the chooser arm:** the queue was stopped as the chooser arm started, and the
  3,000-update readout and habituation were re-run with two added readings. The queue then resumed with the chooser arm
  (09:06; `run.sh` stages `readout-eye-3000-windows`, `habituation-eye-3000-odds`).
  - **The readout:** per-window policy mass, choice counts and drive.
  - **The habituation:** w's log-odds under the learned softmax. The floored mass can only be 0.8041 or 0.0041 once
    the softmax saturates.
  - **Reproduction:** every reading the first runs had came back bit-identical.

### The fixed P1 monitor (2,000 windows, its own fixations and noise; `run/eval/monitor_*.json`)

| Weights | G1 | vs start |
|---|---:|---:|
| Start (P1.5, update 15,625) | 0.0017525 | |
| Eye arm, 3,000 updates | 0.0017146 | −2.16% |

- **The protocol reproduces:** the start value equals P1.5's own logged monitor at that update (0.0017525, every level
  within 2e-7).
- **What the −2.16% does and doesn't show:** the eye arm also trained the world for 3,000 more updates. The chooser arm
  at 3,000 is the matched comparison (pending).

### Where the gaze goes (48 DEV episodes × 256 frames, frames 8–255; `run/eval/readout_*.json`)

| | Start (uniform), day / night | Eye at 3,000, day / night |
|---|---|---|
| Lift on creature windows | 1.00 / 1.00 | 0.20 / 0.20 |
| Lift on entity-free windows | 1.00 / 1.00 | 0.20 / 0.20 |
| Lift on windows reaching the HUD rows | 1.00 / 1.00 | 3.00 / 3.00 |
| Argmax on a creature window (when one is in view) | — | 0.000 / 0.000 |
| Drive at the chosen window: creature / free / HUD | 1.15 / 0.47 / 0.79 · 0.73 / 0.35 / 0.82 | 1.05 / 0.47 / 1.81 · 0.78 / 0.36 / 1.77 |

- **Window resolution:** at 3,000 the learned 0.8 goes to one window, the bottom-left (7, 1), in every frame by day and
  by night (mean mass 0.804; 81% / 80% of draws). The rest is the floor.
- **What (7, 1) covers** (Craftax-Classic `renderer.py`): frame rows 6–8, columns 0–2. That is the bottom map row's
  three leftmost cells, the **health, food and drink** counters, and the diamond, wood-pickaxe and stone-pickaxe slots.
- **"Windows reaching the HUD rows"** are the 14 centred on rows 6–7. Each also covers one or two map rows.

**The start drive by window** (uniform choices, every window chosen 77–167 times per period):

| Window (centre row, col) | Day | Night |
|---|---:|---:|
| (7, 1): health, food, drink | 2.29 | 2.02 |
| (6, 1): one HUD row, two map rows | 1.87 | 1.86 |
| (4, 4) / (3, 4): around the player | 1.00 / 0.98 | 0.81 / 0.99 |
| Edge map windows | 0.22–0.44 | 0.22–0.37 |

- **The eye's window was already the start world's highest-drive window,** about twice the player's surroundings.
- **At 3,000 the drive there is 1.89 by day and 1.85 by night,** against 2.29 and 2.02 at the start. Over the same
  updates the world trained on (7, 1) glimpses in about 80% of its frames.

### Habituation (1,440 probes; B looked elsewhere at t, A looked at w; `run/eval/habituation_*.json`)

Static = the player didn't move between t and t + 1. Positive B − A = less interest, or less drive, after looking.
Episode-bootstrap 95% intervals.

| Probes | n (start / 3,000) | Drive at w, A: start / 3,000 | Drive B − A, start | Drive B − A, 3,000 |
|---|---|---|---|---|
| Static, all | 852 / 852 | 0.583 / 1.620 | −0.0016 [−0.0059, +0.0024] | +0.0043 [−0.0028, +0.0119] |
| Static, HUD w | 238 / 739 | 0.887 / 1.801 | −0.0003 [−0.0101, +0.0096] | +0.0044 [−0.0035, +0.0130] |
| Static, creature w | 87 / 16 | 0.838 / 0.891 | +0.0073 [−0.0081, +0.0233] | +0.0446 [−0.0159, +0.1214] |
| Static, entity-free w | 527 / 97 | 0.404 / 0.368 | −0.0036 [−0.0073, −0.0000] | −0.0032 [−0.0105, +0.0042] |
| Moved, all | 588 / 588 | 0.608 / 1.690 | +0.0015 [−0.0026, +0.0059] | +0.0093 [+0.0013, +0.0178] |

- **The policy:** at 3,000, w's mass and log-odds at t + 1 are the same in both branches. The argmax never switched in
  any probe.
  - At HUD w, log-odds 7.19 in both branches: B − A = 0.000 [−0.000, +0.001].
  - At creature and entity-free w (floor choices), log-odds −16.6 in both.
  - The logits are bf16; at these magnitudes their resolution is about 0.03–0.06.
- **The drive:** having just looked at w changes the drive at w at t + 1 by less than 1% of its value, before training
  and after. The one interval excluding 0 (moved, 3,000) is +0.5% of A.

### Competing readings, for discussion (no verdict)

**Why one fixed window?**
- The eye found the drive's maximum. (7, 1) leads the start world's drive by about 2×, and the drive doesn't fall after
  looking. So a state-independent fixation there maximises it frame after frame.
- **Still open: what the drive measures at (7, 1).**
  - It could be information the periphery can't give. At 3 × 3 acuity the counters' digits are unreadable, and
    `20261109_p1_hud_change` found the belief carries health.
  - It could be a response to acuity itself, whatever the content. `20261123_look_information` found that unchanged HUD
    content moves the belief.
  - **Separating measurement:** the drive at (7, 1) when a counter changed between t and t + 1 vs when none did. The
    `changed` split above tracks creature content, not the counters.

**Why no habituation, even before training?**
- **Either** the glimpse at t leaves little trace in the belief at t + 1,
- **or** the drive measures each frame's acuity difference rather than what is new.
- **Separating measurement:** the distance between the two branches' beliefs at t + 1 before the look, against the
  drive.

**Remaining in the queue:**
- the chooser arm (3,000 updates, from 09:06), its readout and monitor;
- both arms at 500, 1,000 and 2,000;
- habituation at 1,000.
