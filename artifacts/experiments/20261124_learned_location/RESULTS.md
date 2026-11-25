# Decision 6's learned location, the locked design: results (2026-11-24)

## Stage B on the ninth stage A: readings 1, 4 and 6 pass; reading 3 has no headroom to test repair

**Verdict.**
- The world redraws revisited places from the agent's own location code (reading 1), and draws what the read hands
  it (reading 6).
- Memory helps 16-step dreams: +0.101 at ≤ 16 steps, pooled over motion outcomes (reading 4). Most of the dream's
  remaining loss is its motion: sampled moves are right on 0.372 of steps.
- Reading 3, the central causal chain, fails its bar and cannot test repair here. With tracking, the outages cost
  the drawing almost nothing: the clean-sense reference is +0.0001 over no recognition. So there is nothing for
  repair to recover.

**Stage B ran 2,000 updates** on the recalibrated ninth stage A (`run/denoiser_2000.pt`, `world_train.log`,
`run/train_log.json`).
- Three engineering failures came first, none of them in the design:
  - the calibration's stored sums loaded on the GPU, so the running calibration's flush failed at update 100;
  - the GPU ran out of memory near update 530 with 2 micro-batches of 8 streams. It now runs 4 of 4, the same mean
    gradient over the same 16 streams, at a 3.24 GiB peak;
  - reading 3 kept every episode's captured read features and hit the 10 GB memory cap.
- Stage B is not bitwise reproducible across processes: two runs of identical code differed at update 100.
- 3.88 s per update, 1.24 s of it in the memory. Over training the read's output weight grew from 0 to a norm of
  1.51, and 1,705 corrections were applied.

**Reading 1, revisits with the sense present** (120 panel episodes, `eval_2000.json`), class-matched revisit minus
first sighting:

| Surprising cells, gap | With memory | Empty memory on the drawn cells | Wrong donors | Bar |
|---|---|---|---|---|
| 2-16 steps | **+0.516** [0.495, 0.535] | -0.004 | -0.007 | within 0.10 of +0.570 |
| 17-64 | **+0.494** [0.467, 0.520] | -0.022 | -0.026 | within 0.10 of +0.569 |
| 65-256 | +0.431 | -0.043 | -0.039 | — |
| 257+ | +0.288 | -0.031 | +0.039 | — |

- **Passes.** Emptying the memory removes the whole gain, so the gain comes from what the read retrieves, not from
  more training.
- The guards hold. First sightings are 0.323 (surprising) and 0.836 (predictable), within 0.03 of P1.5's 0.341 and
  0.829.
- The gain sits 0.05-0.08 below stage 1's oracle-address memory. Stage 1 knew each entry's true place; here the
  location is the agent's own code, and retrieval is associative.
- The fine swap changes nothing (+0.516). Swapping in another place's glimpse leaves the drawing as it was.
- **Per read:** the read's best candidate is the right cell on 0.973 of revisit reads. Drawing gains 0.463 when it
  is right, and loses 0.053 when it is wrong (136 cells).

**Reading 6, the identity swap.** With plausible donors from another place injected, the drawn cell takes the donor's
class 0.664 of the time, against 0.288 with empty memory: **+0.376** (bar ≥ +0.30; stage 1 +0.56). The world draws
what the read hands it.

**Reading 3, the causal chain** (1,000 outage-and-return events of 8, 16 or 32 steps, 4,436 target cells first seen
during the outage and revisited after the return, `reading3_2000.json`):

| Arm | Agreement, all target cells | Surprising target cells |
|---|---|---|
| Empty memory | 0.650 | 0.329 |
| No recognition | 0.722 | 0.382 |
| Current code corrected only | 0.724 | 0.383 |
| Current code plus repair | 0.724 | 0.383 |
| Clean sense (never withheld) | 0.722 | 0.400 |

- **Fails its bar.** Repair minus current-only is -0.0001 [-0.0003, +0.0002], against the bar of +0.10.
- **The reading has no headroom.** The clean-sense reference gains +0.0001 over no recognition on all target cells,
  and +0.018 on surprising ones. The PLAN's competing explanation, "the sense's return fixes it", is what happens:
  tracking keeps outage drift near zero (median 0.04 cells; 26% of returns drift beyond WIDTH), so the outages
  barely hurt the drawing.
- What this rules out: repair paying at this scale and in this setting. It does not test repair under drift that
  matters. Memory itself helps on these cells: +0.072 over empty.
- **Not computed by this run:** 3b, wrong corrections accepted on mined lookalikes. The gates report 4 right poses
  spoiled among 165 commits.

**Reading 5, the one-step motion cost** (2,102 revisit cells during outages): drawn at the predicted code 0.882,
at the true code 0.888, a cost of 0.006.

**Reading 4, dreams** (16-step dreams from real starts, motion sampled; `dream_2000.json`):

| Since last seen | Memory, dream motion right | Empty memory, motion right | Memory, motion wrong | Empty, motion wrong |
|---|---|---|---|---|
| ≤ 16 steps | **0.933** (2,942 cells) | 0.662 | 0.685 | 0.659 |
| 17-64 | 0.910 | 0.649 | 0.610 | 0.528 |
| 65+ | 0.873 | 0.514 | 0.647 | 0.521 |

- **Passes its bar as written,** but the bar's comparison is loose. The bar: 0.933 ≥ 0.85 where the dream's motion
  is right, and +0.271 over empty memory (≥ +0.20). The two arms are each filtered by whether their *own* sampled
  motion was right (2,942 against 2,671 cells), so +0.271 does not isolate memory at the same motion (Codex,
  checked).
- **Pooled over motion outcomes, the gain at ≤ 16 steps is +0.101:** 0.761 against 0.660 on the same 9,592
  cells. At 17-64 steps it is +0.137 (0.698 against 0.561), and at 65+ +0.183 (0.703 against 0.520). This is the
  number to lead with.
- The dream's sampled motion is right on 0.372 of steps. Where it is wrong, memory helps far less (+0.03 at ≤ 16
  steps).
- **Paired repair in dreams:**
  - pose wrong, ≤ 16 steps: repaired 0.730 against unrepaired 0.728;
  - pose right, ≤ 16 steps: 0.945 against 0.952 (1,575 cells).
  - pooled at ≤ 16 steps, 0.793 against 0.793 (5,416 cells).
  - The PLAN asks for an interval; this run's reading 4 does not compute one. The effect is nil, as in reading 3.

## The motion model as learned prototypes: Classic parity passes (11-25)

**Verdict: the general model matches the Classic-only categorical head.** On real inputs it is equal or better, and in
the matched dream replay it is within noise. The position after 16 dream steps sits at the bar's edge: the upper bound
of its interval against the categorical is exactly zero. `motion_parity.json`, `motion_parity_real.log`,
`motion_parity_dream.log`; PLAN, "Amended 11-25 (later)".

- Fitted prototypes: Classic's five moves, with offsets and spreads of exactly zero. Each prototype's own residual
  scale is zero, so it carries neither.
- The three restarts agree: the 16-step sampled position is 0.866, 0.854 and 0.809 on TRAIN 170-199. Seed 0 chosen.

| Real inputs, 120 DEV episodes, sampled | Prototypes | Categorical (Codex's recipe) | 11-24 mixture | Bar |
|---|---|---|---|---|
| Movement step right | 97.4% | 97.8% | 72.0% | within 1.0 point |
| Blocked step right | **97.5%** | 94.4% | 69.9% | within 1.0 point |
| Position within tolerance at step 16 | 87.0% | 86.8% | 19.6% | within 2.0 points |

| Matched dream replay (24 DEV episodes, 48 starts, 4 draws) | 11-24 mixture | Categorical | Prototypes | Recorded motion |
|---|---|---|---|---|
| Movement step right | 64.6% | 87.3% | 85.4% | 100% |
| Blocked step right | 51.0% | 72.9% | 74.0% | 100% |
| Position right at step 16 | 8.9% | 58.3% | 56.3% | 100% |
| Short-gap terrain agreement (2,080 cells) | 74.7% | 88.3% | 87.6% | 91.7% |

- Paired 95% intervals, prototypes minus categorical: position at step 16 [-4.7, 0.0] points; short-gap terrain
  [-1.9, +0.3]. Both pass, the first at its edge.
- This replay reproduces Codex's: categorical 59.4% and 88.2%, mixture 10.4% and 75.3%.
- **Two failed runs came first, both diagnosed and fixed in the implementation** (PLAN):
  - the spread, fitted inside the shared network, starved the classifier (movement right 47.6%);
  - unscaled offsets of about 0.045 cells accumulated over 16 steps (position 37.0%).
- **What remains is not the motion model's form.** Blocked moves from dreamed views are still 74% against 97.5% from
  real views. The blocked-move diagnosis is next.

## The blocked-move diagnosis, and the read's view alignment (11-25)

**Blocked moves in dreams: the evidence is lost for sleep and creatures, and misread for terrain**
(`diagnosis_blocked.json`; PLAN, "the blocked-move diagnosis").
- The matched replay, recorded motion, from the second dream step.
- "Shows the evidence": the same S2 reader agrees on the dreamed and the real view before the move.
- Probabilities are the motion model's (prototypes) for the blocked outcome.

| Cause | Blocked steps (episodes) | Dream shows the evidence | From the real view | From the dreamed view | When the dream shows it | When it doesn't |
|---|---|---|---|---|---|---|
| Asleep | 124 (11) | 68.5% | 1.00 | 0.77 | **0.95** | 0.38 |
| A creature in the target cell | 16 (4) | 18.8% | 0.96 | 0.21 | **1.00** | 0.03 |
| Terrain | 136 (15) | **99.3%** | 0.94 | 0.80 | **0.80** | — |

- **Sleep and creatures: the dream loses the evidence.** Where it is drawn, the model reads it almost perfectly.
  This is the world's drawing, the known fade of self-fed dreams, which the world-quality track owns. The creature
  rows are few.
- **Terrain: the dream draws the obstacle, and the model is less sure from generated views** (0.80 against 0.94 on
  the same rows). That is the model's input.
- In the model's own free dreams the split is the same: terrain 0.74, asleep 0.76, creature 0.21.
- Of the shortfall from 1.0 on these rows, terrain carries about 40%, sleep 41% and creatures 19%.
- **Follow-up checks (the user asked, 11-25):**
  - **Sleep:** where the dreamed view lost it, the dream's belief has lost it too: 0.0 asleep, against 0.953 where
    the view shows it. This reads the belief after the dreamed frame, which is the vector S2's reader was trained on.
    The dream has woken the agent, so no extra input would recover it. That is world quality.
  - **Creatures:** the memory holds a sighting of the target cell (1.00), but never the creature (0.00 kind right).
    Creatures move, so memory can't say where one is now.
  - **Terrain:** the memory's best candidate for the target cell holds its real kind 0.985-0.993 of the time. A
    motion model that read memory would have the evidence it misreads in the dreamed view.
- **What is at stake overall is small.** In dreams, short-gap terrain agreement is 87.6% with the prototypes against
  91.7% with the recorded motion, so all of the remaining motion error costs at most 4 points.

**The read's alignment of key-nominated views (AGENT.md decision 6 point 5, agreed 11-25): built, measured null.**
- On 4 panel episodes with return-like outages, 419 drifted frames, the alignment changes 25% of the key cue's
  choices.
- The right place within reach is unchanged:
  - on revisit cells, 0.580 with or without (all cues), and 0.428 for the key alone;
  - counting only views older than 16 frames, 12,800 against 12,797 hits.
- The cause: the key nominates mostly recent views (median age 20 frames, 45% within 16). They share the current
  drift, so code and alignment place them alike.
- Switched off by default (`ALIGN_VIEWS=1` restores it), for the user's call.

## Cost against P1's budget, measured 11-25: about 10.5 h over P1 today, against a 2 h budget

P1 is 12,500 updates of 64 steps and 3,125 of 256: 25,000 64-step equivalents, 13.7 h at P1.5's measured 2.03 s and
7.65 s per update. A 2 h budget allows 0.29 s per 64-step equivalent.

**Stage B's update, measured** (12 updates after 2 warm-up updates, 4 micro-batches, fine-tuning the denoiser only):

| Part | With the read | Without the read | Added |
|---|---|---|---|
| Memory phase: step, read, feature loop | 1.07 s | — | 1.07 s |
| Copying features to the CPU | 0.13 s | — | 0.13 s |
| Denoiser forward and backward | 2.49 s | 2.18 s | 0.31 s |
| Total | 3.74 s | 2.21 s | **1.53 s** |

At P1's scale that is about 37,750 s, **10.5 h on top of P1's 13.7 h**, five times the budget.

**Where the memory step's time goes** (16 lanes, 401 frames, panel episodes with the training outages):
- 13.8 ms per batched step of wall time, of which the GPU is busy only 3.0 ms (2.0 ms without the read);
- about 1,100 kernel launches and 4.8 host syncs per step.

So the step is bound by Python and kernel launches, not arithmetic. With synchronised timing per method: the read
4.5 ms, proposals 3.4, forward evidence 2.8, reverse 1.6, prediction 1.3, tracking 1.1, commits 0.7. Stage B's
feature loop adds about 2.9 ms per step of per-lane Python and syncs (16.7 against 13.8 ms).

**How it grew past the early estimates:**
- 11-24, before anything was built: 0.5-2 ms per batched step, so 25-65 min over P1, an estimate only.
- The first measured GPU-batched step was 5.6 ms (0.35 ms per frame-stream), already 25% over. The CUDA-graph
  capture proposed then was not done.
- Since then: tracking by consecutive views, forward and reverse evidence with the commit gate, the 32-phase code
  state and the three-cue read. The step went from 5.6 to 13.8 ms.
- Not counted in any estimate: the feature loop, the copy to the CPU, and the read inside the denoiser (0.31 s per
  64-step update; guessed at 0.1 s per 256-step update).

## Ninth stage A, the location code as the only state and associative retrieval: all four gates pass, two at the bar

**Verdict: all four gates pass, so stage B started as planned.** Two readings sit exactly at their bars: forward commits
landing (95 of 100) and the dark ≥ 0.1 band (21 of 60). The read reaches the right memory on 0.958 of revisits with
the sense, but on only 0.539 of revisit cells once the pose has drifted (`gates_v9.json`, `stage_a_v9.log`,
`calibrate_v9b.log`; PLAN, "Amended 11-24 (night)" and "Amended 11-25").

**Before the gates** (PLAN, "Amended 11-25"):
- Two code fixes from Codex's review were verified and made: the read's candidate exclusion, and gate 3 with the
  commit policy.
- Stage A left its commit gate uncalibrated: 161 calibration outcomes against the 200 minimum, all of them landed.
- That set alone was collected again over six draws: 308 outcomes, all landed (193 forward, 115 reverse). The Platt
  fit is nearly flat (a 0.023, b 5.54), so every candidate scores about 0.996 and commits.

| | Ninth (code state, associative read) | Eighth, motion fix | Bar |
|---|---|---|---|
| Code checks (loop, order, composition, decode) | pass, max error 1e-6 | — | pass |
| Revisit coverage with the sense (the read itself) | **0.958** (14,041 cells) | — (old lookup) | ≥ 0.95 |
| Forward commits landing | **0.950** (95 of 100) | 0.990 (103) | ≥ 0.95 |
| Reverse verifications landing | **0.954** (62 of 65) | 0.941 (51) | ≥ 0.95 |
| Right poses spoiled by a commit | 1 forward, 3 reverse | 1 | — |
| Recovered, given a trustworthy anchor | 0.512 | 0.514 | ≥ 0.35 |
| Bands with ≥ 30 anchored returns | dark ≥ 0.1 **0.35** (60), day ≥ 0.1 0.67 (52) | dark ≥ 0.1 0.35, day ≥ 0.1 0.70 | ≥ 0.35 each |
| Recovered, all drifted returns | 0.318 | — | — |
| Recovered without recognition | 0.135 | — | — |
| Drift at return without recognition, median | 0.04 cells | 0.04 | — |
| Drifted panel returns | 254 | 250 | ≥ 200 |
| Paired: rescued / spoiled | 198 / 2 | 258 / 3 | — |

**Codex's test: is the right memory reachable when the pose is off?** On the panel's drifted frames (the predicted
code reads back more than WIDTH from the truth), revisit cells, 24 views per drawn cell:

| Cues | Right place among the candidates | Slots filled |
|---|---|---|
| All three (12 code, 8 key, 4 recency) | **0.539** | 23.0 |
| Code only | 0.523 | 22.1 |
| Key only | 0.402 | 23.0 |
| Recency only | 0.333 | 23.0 |

- With the sense, the same read reaches 0.958. Drift costs about 0.42.
- The key cue reaches the right view by appearance, but picks the cell within it by the drifted code (Codex's third
  finding). The design says so (AGENT.md decision 6, point 5). Changing it is a design decision for the user.

**Stage A itself** (23.6 min):
- The motion restarts reproduced the eighth's bit for bit (seed 2 chosen, loss -3.71). Stage A can now reuse them
  (`LOC_MOTION_FROM`).
- The code trained to top-1 1.000 on its InfoNCE (loss 0.016). The camera code's spacing is 0.989 cell, so WIDTH is
  0.495.
- τ = 1.21.
- Round 2's alignment gate: 3,817 rows, 0.107 right. At 0.95 it accepts 245, of which 0.996 are right.
- Commit candidates under the collection policy: 329 fit (238 forward, 91 reverse) and 161 calibration.
- Tracking replaced the predicted step on 0.986 of unsensed steps.
- The gates took 3.2 min.

**What the numbers say.**
- The code-only state works as well as the coordinate state did: recall, drift and band results match the eighth run.
- Both directions now commit. Reverse rose from 0.941 to 0.954, so the commit-gate data fix did what it was for.
- Calibration flatters the commit gate. Every calibration candidate landed, but on the gates' panel 5 of 100 forward
  and 3 of 65 reverse commits missed. The calibration episodes are easier than the gates' regime, as in the seventh
  run (about 3 points).
- Retrieval under drift is the weak point, and it is what the user cares about most: the right memory found when the
  pose is wrong.

## Eighth stage A, commit-gate data and the motion fix: one number short (reverse verifications 0.941)

**Verdict: gate 3 fails only on reverse verifications, 48 of 51 landing against 0.95.** Everything else passes in the
second configuration (`gates_v8a.json`, `gates_v8b.json`, `stage_a_v8a.log`, `stage_a_v8b.log`).

| | Commit-gate fix alone (frozen v7) | Plus the motion fix | Bar |
|---|---|---|---|
| Forward commits landing | 0.931 (87 of 158 candidates) | **0.990** (103 of 227) | ≥ 0.95 |
| Reverse verifications landing | 0.949 (39 of 52) | **0.941** (51 of 68) | ≥ 0.95 |
| Right poses spoiled by a commit | 1 | 1 | — |
| Recovered, given a trustworthy anchor | 0.639 | 0.514 | ≥ 0.35 |
| Bands with ≥ 30 anchored returns | dark ≥ 0.1 0.54, day 0.02-0.1 0.73, day ≥ 0.1 0.66 | dark ≥ 0.1 0.35, day ≥ 0.1 0.70 | ≥ 0.35 each |
| Drift at return without recognition, median | 0.90 cells | **0.04** | — |
| Drifted panel returns | 773 | 250 | ≥ 200 |
| Paired: rescued / spoiled | 88 / 0 | 258 / 3 | — |

**The motion model, from three restarts** (validation TRAIN 170-199). The predeclared rule chose seed 2, with the lowest
likelihood loss (-3.71). It is right on 0.905 of movement commands and puts 0.869 of its mass within half a cell of
the realised displacement. Seed 1 had a worse loss but a better distribution.

| Seed | Loss | Moves right | Mass within half a cell | Mass outside both feasible outcomes | 16-step sampled error |
|---|---|---|---|---|---|
| 0 | -3.14 | 0.733 | 0.827 | 0.136 | 1.77 |
| 1 | -3.35 | 0.807 | 0.900 | **0.019** | **0.94** |
| 2 (chosen) | **-3.71** | **0.905** | 0.869 | 0.131 | 1.37 |

**Why the reverse direction misses: its gate never saw a reverse example in the final round.**
- In round 1, every candidate committed (120 candidates: 98 forward, 22 reverse), but its gate could not be
  calibrated: 58 calibration outcomes, against the 200 minimum.
- An uncalibrated gate changes nothing, so round 2 made no commits. Without commits the current pose never became
  trusted again, so the reverse path never ran: 696 forward candidates and 0 reverse.
- The final gate's reverse decisions are therefore extrapolated from forward data.

**The recognition test has lost power.** With the fixed motion model and tracking, outages barely drift (median 0.04
cells), so only 250 panel returns drift and the per-band counts are small. Good news for the agent, weaker evidence
for recognition.

## Seventh stage A, tracking and the fixed motion model: drift collapses, recovery jumps, but nothing commits

**Verdict: gate 3 fails because the commit gate committed nothing.** Tracking is the largest gain of the day.
Recognition recovers returns through provisional tracking, but never changes the map (`gates_v7.json`,
`gates_v7_no_tracking.json`). Stage A took 19 minutes; each gate run took 3.

| | Tracking on | Tracking off (same checkpoint) | Sixth run | Bar |
|---|---|---|---|---|
| Drift at return without recognition, median (cells) | **0.94** | 6.09 | — | — |
| Drift at first returns, median (cells) | 0.005 | 1.02 | — | — |
| Returns drifted without recognition | 0.62 | 0.95 | — | — |
| Recovered, given a trustworthy anchor | **0.833** | 0.499 | 0.474 | ≥ 0.35 |
| Recovered, all drifted returns | **0.603** | 0.148 | 0.182 | — |
| Recovered without recognition | 0.427 | 0.039 | 0.019 | — |
| Paired: rescued / spoiled | 216 / 4 | 245 / 15 | 293 / 12 | — |
| Anchor availability on drifted returns | 0.56 | 0.26 | 0.38 | — |
| Forward commits | **0** of 1,013 candidates | 0 of 2,631 | 263 | ≥ 0.95 landing |

- With tracking, every band with at least 30 anchored returns recovers: dark ≥ 0.1 0.75, day 0.02-0.1 0.90, day
  ≥ 0.1 0.88.
- Tracking replaced the predicted step on 0.981 of unsensed steps.
- On the panel, 973 of the 1,013 forward candidates (0.96) would have landed.

**Why nothing commits: the commit gate's calibration is starved.**
- With tracking, the training outage schedule leaves few drifted moments. Under round 3 the calibration episodes
  (TRAIN 200-269) gave 27 commit candidates, 0.67 of them right.
- Platt scaling on 27 points mapped every output below 0.95 (parameters 0.27 and -0.96), so the gate never commits.
- Recovery here comes from the leading hypothesis moving the tracked pose. The map is never corrected, and views
  written after an outage stay provisional, so the anchor pool stops growing.

**The motion model's selected motion is fragile.**
- On held-out movement commands, the heaviest component's mean is right 0.565 of the time. The mixture's
  highest-density point is right 0.702, and "the command succeeded" would be 0.782.
- The model's median probability on the true displacement is 0.73.
- Training is unstable across initialisations: the same recipe gave 0.926 in a standalone check.
- With tracking, it matters awake only on the 2% of unsensed steps that tracking declines. It still matters for
  dreams.

## Sixth stage A, the model gates each choice: the best recognition yet; gate 3 fails narrowly; stage B not run

**Verdict: forward commits land 0.913 against 0.95, and two bands miss the recall bar.** Everything else passes
(`gates_v6.json`). Stage A took 19 minutes and its gates 3.

| | Sixth | Fifth (replay, θ 0.64) | Fourth | Bar |
|---|---|---|---|---|
| Forward commits landing within the width | 0.913 (263 of 674 candidates) | 0.944 | — | ≥ 0.95 |
| Reverse verifications landing | 0.966 (89 of 153) | 0.982 | — | ≥ 0.95 |
| Right poses spoiled by a commit | 0 | 0 | — | — |
| Recovered, given a trustworthy anchor | **0.474** | 0.359 | — | ≥ 0.35 |
| Bands, given an anchor (≥ 30 returns) | day 0.55 / 0.47 / **0.31**; dark ≥ 0.1 **0.34** | — | — | ≥ 0.35 each |
| Recovered, all drifted returns | 0.182 | 0.135 | 0.352 | — |
| First returns recovered | **0.826** | 0.505 | 0.807 | — |
| Paired: rescued / spoiled | 293 / 12 | 217 / 16 | 567 / 6 | — |

- The day bands are light change ≥ 0.1, 0.02-0.1 and < 0.02 (32 returns). Recovery without recognition is 0.019.
- **The gates' calibration:**
  - the alignment gate was right 0.940 of the time at a calibrated 0.5;
  - the commit gate landed 0.980 at 0.95, on calibration episodes;
  - Platt parameters (0.66, 0.85) and (0.42, 1.54).

**The commit gate is calibrated on episodes the pipeline trained on.** Under the training outage schedule, its accepted
commits land:
- 0.974 on the calibration episodes (TRAIN 120-239, in the key's and verifier's training);
- 0.943 on held-out TRAIN 270-299, in no training;
- 0.951 on the panel (episodes 0-59).

The gates' return events, with outages placed just before returns, are harder for forward commits: 0.913. So the
calibration is about 3 points optimistic, and the return regime costs a few more.

## Fifth stage A, trust from independent evidence: commits are safe, recall halves; gate 3 fails; stage B not run

**Verdict: the mechanism makes the map safe but slow to recover.** Gate 3 fails in all three runs (`gates_v5_replay.json`,
`gates_v5_replay_strict.json`, `gates_v5.json`). τ was fitted on calibration trajectories at 3.73: the median ratio is
1.32, against 0.67 for a calibrated Gaussian, so the motion variance is overconfident.

| | Replay, θ 0.64 | Replay, θ 0.90 | Full stage A, θ 0.69 | Fourth run | Bar |
|---|---|---|---|---|---|
| Forward commits landing within the width | 0.944 (267) | **0.968** (217) | 0.835 (266) | — | ≥ 0.95 |
| Reverse verifications landing | 0.982 (57) | 1.000 (16) | 0.941 (238) | — | ≥ 0.95 |
| Right poses spoiled by a commit | 0 | 0 | 3 | — | — |
| Recovered, given a trustworthy anchor | **0.359** | 0.312 | 0.342 | — | ≥ 0.35 |
| Dark band, light change ≥ 0.1, given an anchor (≥ 100 returns) | 0.22 | 0.18 | 0.23 | — | ≥ 0.35 |
| Recovered, all drifted returns | 0.135 | 0.111 | 0.121 | 0.352 | — |
| First returns recovered | 0.505 | 0.515 | 0.505 | 0.807 | — |
| Paired: rescued / spoiled | 217 / 16 | 192 / 16 | 199 / 18 | 567 / 6 | — |
| Anchor availability on drifted returns | 0.37 | 0.35 | 0.35 | — | — |

**Where it loses** (`diagnosis_v5.py`; `diagnosis_v5_replay.json`, `diagnosis_v5_full.json`):
- **Recall: my independence rule blocks the second support.** Of the 3,811 forward measurements at the true offset that
  the gate admitted in drifted return windows (replay), only 150 counted as independent support:
  - 2,358 repeated the same viewpoint: the agent had not moved a cell since the last support;
  - 1,186 came from a new viewpoint but matched the same stored view;
  - 14 were rejected by the motion-history check;
  - no hypothesis at the true offset was evicted.

  ORB-SLAM3 counts other current-side views matching the same candidate area as verification, so the stored-side
  condition is stricter than its precedent.
- **Precision: lookalike regions, and in the full run a cascade too.**
  - In the replay, 0.80 of the 15 wrong forward commits had both supports stored right. Two viewpoints matched a
    repetitive region consistently at the same wrong offset.
  - In the full run, 0.57 of the 44 wrong commits are such lookalikes, and 0.43 lean on a wrongly stored support.
  - Its retrained gate admits far more: 235 reverse verifications against 57, at 0.941.
  - Supports rooted in an earlier commit are equally common among right and wrong commits (0.73-0.74 in the replay).
    They are not the signal.
- **Committed poses are exact when right:** the median error after the first commit is 0.0003 cells.

## Fourth stage A, repaired views not anchors: recall passes overall, precision and the dark bands still fail; stage B not run

**Verdict: gate 3 fails, on precision and on recall in the dark.** Gates 1, 2 and 4 pass (`gates_v4.json`). The
operating point was met on calibration episodes: θ = 0.64, with 0.965 right at 0.60.

Replaying the gates with the third stage A's weights and the new rule isolated the change (`gates_v4_replay.json`).
It raised recall to 0.292 and precision to 0.841. But coverage fell to 0.943: with the sense present, wrong big
accepts inflated the uncertainty, so the agent was "lost" on 7.6% of frames. Retraining the gate under the new rule
(this run) restored coverage to 1.000.

| | Fourth | Replay | Third | No recognition | Bar |
|---|---|---|---|---|---|
| Recovered within 16 steps, all drifted returns | 0.352 | 0.292 | 0.218 | 0.019 | ≥ 0.35 |
| Accepted corrections toward the truth, as implemented | 0.835 | 0.841 | 0.735 | — | ≥ 0.95 |
| Coverage with the sense | 1.000 | 0.943 | 1.000 | — | ≥ 0.95 |
| Paired panel: rescued / spoiled | 567 / 6 | 465 / 8 | 366 / 8 | — | — |
| First returns: recovered | 0.807 | 0.798 | 0.771 | 0.024 | — |
| First returns: toward the truth | 0.891 | 0.878 | 0.893 | — | — |
| Recovered by band: day | 0.34-0.51 | — | — | — | ≥ 0.35 each |
| Recovered by band: dark | 0.00-0.24 | — | — | — | ≥ 0.35 each |

**Why precision is short** (`diagnosis_v4.json`: every accepted correction on the panel, 10,868):
- **The bar as implemented counts tiny confirmations.** 9,428 accepted corrections (0.87) are smaller than the read's
  width. 0.735 of them move toward the truth, and 0.858 leave the code within the width.
- **Big corrections (relocalizations, 1,440):**
  - 0.921 move the code toward the truth;
  - 0.824 land within the width;
  - 0.943 align correctly with the view they matched.
  - Both readings of the bar fail.
- **The remaining big errors (253):** 0.32 are lookalikes. 0.71 are matches to anchors stored wrong (the two overlap).
  - The trusted anchors are much cleaner than in the third run: 0.876 stored right, against 0.56.
  - Wrong anchors now come from earlier wrong corrections, after which the position was re-anchored.
- **A right anchor still gives a right correction:** 0.992 of big corrections against correctly stored views recover.
- **The dark is short of anchors.** On drifted returns, a trustworthy anchor exists 0.57 of the time by day and 0.36 in
  the dark. Recovery is 0.43 by day and 0.22 in the dark.

## Third stage A, anchors and relative labels: recognition works on clean returns; gate 3 still fails; stage B not run

**Verdict: recognition now works where the map is exact, and errors spread through wrongly trusted anchors.** Gates 1,
2 and 4 pass; gate 3 fails. The run is in `gates_v3.json` and `stage_a_v2.log` (the chain reuses that name); stage A
took 17.5 minutes and its gates 2.5. The operating point was met on calibration episodes: θ = 0.81, with 0.969 right
at 0.80.

| | Recognition | No recognition | Bar |
|---|---|---|---|
| Recovered within 16 steps, all drifted returns (1,725) | 0.218 | 0.019 | ≥ 0.35 |
| Accepted corrections moving the code toward the truth, all | 0.735 | n/a | ≥ 0.95 |
| First returns (83): recovered | 0.771 | 0.024 | n/a |
| First returns: toward the truth | 0.893 | n/a | n/a |
| Paired panel returns (1,522 drifted in the control) | rescued 366, spoiled 8 | n/a | n/a |
| Dark bands: recovered | 0.00-0.08 | n/a | ≥ 0.35 |

- On first returns the true place is scored on 0.988 of drifted returns and wins on 0.880 (0.928 by the relative
  label). The frozen-token reference wins on 0.855.

**Where the wrong corrections come from** (`diagnosis_v3.py`, `diagnosis_v3.json`: every accepted correction on the
panel, 7,077):
- **The matching is right.** 0.986 of accepted corrections align correctly with the view they matched (the relative
  label). Of the corrections wrong in absolute terms, 0.969 were right alignments to a matched view whose own stored
  position was wrong.
- **A right anchor gives a right correction.** The big corrections against correctly stored views (683) take the error
  from 1.41 cells (median) to 0.07, and recover 0.924 of the time.
  - The gain is 0.97 (median), and the squared error is 1.6 times the motion variance (median): the motion model is
    mildly overconfident, and that is not what limits recovery.
- **Anchors go wrong when repair re-anchors them.**
  - Views re-anchored by an earlier correction's repair are stored right only 0.423 of the time.
  - Views written while anchored are right 0.832 of the time; their errors are inherited from earlier wrong anchors.
- **The bridge variance doesn't rescue repaired views.** A repaired view's variance, V_τ (V_t - V_τ) / V_t (a random
  walk pinned at both ends), orders the errors but leaves even the most certain ones mostly wrong:

  | Repaired provisional views, by bridge variance | Views | Stored right | Median error |
  |---|---|---|---|
  | ≤ σ²_match | 1,146 | 0.41 | 0.68 |
  | σ²_match-0.25 | 521 | 0.19 | 1.33 |
  | 0.25-1 | 4,951 | 0.18 | 1.00 |
  | > 1 | 5,492 | 0.02 | 4.29 |

  Repair spreads the correction by accumulated variance: an interpolation of dead reckoning, not a verification.
- **The dark is where the spread compounds.** There, matched views are stored right only 0.239 of the time, against
  0.997 relative correctness.

## Second stage A, recognition propose then verify (11-24 amendment): recognition fails again; stage B not run

**Verdict: gate 3 fails because no correction was accepted.** Gates 1, 2 and 4 pass: the code tests, coverage 1.000, and
1,522 drifted panel returns. Stage A took 13 minutes and its gates 2.5, both on the GPU (`gates_v2.json`,
`stage_a_v2.log`, `chain.log`).

**Three causes, measured** (`diagnosis_v2.py`; `diagnosis_v2.json` covers all returns, `diagnosis_v2_first.json` each
episode's first return; corrections off, simulator positions scoring only):
1. **My operating-point rule disabled acceptance.**
   - The rule takes the lowest threshold at which large training proposals are right at least 0.97 of the time. On
     the second gate round no threshold reached it, and my fallback set 0.99, which nothing clears.
   - On the panel's first returns, the final gate's large proposals are right 0.945 of the time at 0.79 (346
     accepted frames) and 1.000 at 0.9 (112).
2. **Uncorrected drift accumulates in the map, and my labels ignore it.**
   - With no correction, every outage leaves its drift in every later stored position.
   - In the control arm, first returns drift a median of 1.47 cells. Later returns drift 12.1 cells (1,427 of the
     1,541 panel returns).
   - An alignment with an old view written after an earlier outage places the agent in the map's drifted frame. The
     gate's training label and these diagnostics scored the match by the simulator's position, so they call such
     correct alignments wrong.
   - The teacher knows the right label in hindsight: whether the alignment equals the true displacement between the
     two views.
3. **On first returns, where the map is exact,** the true place is among the alignments scored on 0.977 of drifted
   frames. The winner is:
   - the true place: 0.482;
   - the drifted estimate itself: 0.186. These are views stored during or after the outage (0.997 of these wins),
     which share its drift and agree with it; only older memory can reveal it;
   - a third place, a lookalike: 0.331.

**On all returns (confounded by cause 2):**
- The true place is among the alignments on 0.486 of drifted frames and wins on 0.113 of those. Third places win
  0.818.
- Those winners have higher per-cell evidence than the true alignment (0.34 against 0.03). Overlap size is ruled out
  as the reason.
- The frozen-token reference does no better: it wins on 0.112 of drifted returns, against 0.118 for the learned
  recognition.

**Not touched by this:**
- The data supports views as the unit of comparison. At the true pose, the best single old view shares a median of
  43 of the view's world cells, and all old views together 51.
- Codex's local-radius figures (0.217 within 4 cells, 0.409 within 8) are mostly the accumulated drift of later
  returns.


**Verdict: stage A stops at its recognition gate. Stage B was not run.** Recognition almost never proposes the true
place: a single cell's appearance is shared by many places, and the shortlist is cut per cell before the arrangement
of the view can count. The plan's rule holds: the failure is diagnosed, and nothing changes until it is discussed.

One seed, as the PLAN declares.

## The pilot gates (`gates.json`, `stage_a.log`)

Read on held-out TRAIN episodes and the panel's episodes 0-22, with the evaluation outages.

| Gate | Result | Bar | |
|---|---|---|---|
| 1. The code's smoke tests | closed paths 0.0, order 0.0, offset composition 1e-6, origin change 0.0 | pass | **pass** |
| 2. Coverage with the sense | the right place among the read's candidates on 1.000 of revisits | ≥ 0.95 | **pass** |
| 3. Recognition | recall within 16 steps 0.019 (no recognition: 0.019); precision of accepted corrections 0.494 | recall ≥ 0.35 and precision ≥ 0.95 in every band | **fail** |
| 4. Drifted returns | 1,827 (1,520 on the panel); drift at the return 2.0 / 10.2 / 24.9 cells (10th, 50th, 90th percentile) | ≥ 200 | **pass** |

- **Recognition adds nothing.** Recovery within 16 steps is 35 of 1,827 drifted returns with recognition, 34 of 1,830
  without it.
  - 2,690 corrections were accepted, on 1,409 of the 1,859 events. 1,329 of them (0.494) moved the code toward the
    truth.
  - Recall in every band of light change and day or dark: 0.000 to 0.032.
- **The calibration is exact and stable.** All six refits found the 62 terrain cells and none of the 19 status-row and
  sprite cells, with offsets exact up to a constant. 4 of the 216 links are inconsistent throughout, and the robust
  fit absorbs them.
- **The key's training already said it couldn't do the task as posed.** Its InfoNCE top-1, against 127 negatives
  half of which are the closest raw tokens elsewhere, ended at 0.11-0.14, with a loss of 4.2 (chance: 4.85).

## Why recognition fails (`diagnosis_recognition.py`, `diagnosis_recognition.json`, `diagnosis_key_probe.json`)

Panel episodes 0-11, with the gates' outages. Every proposal made while the code is drifted is scored: 3,178 frames,
simulator positions for scoring only. 1,308 of them revisit, meaning some world cell has an earlier entry at its true
place. On those frames, 46% of the view's world cells have one, on average.

- **The vote almost never picks the true place.**
  - On revisit frames the winner is the true place 0.011 of the time, and the drifted place 0.139 of the time.
  - The winner's support has a median of 49.7 cells; the true place's, 0.
  - Even where at least half the view was seen before (559 frames), the winner is true only 0.027 of the time.
- **The true place's entries rarely reach the candidates.** For a cell with an entry at its true place, that entry is in
  the cell's top 32 by key for 0.17 of cells, and among its kept 8 for 0.13. Over all the view's world cells, those
  shares are 0.078 and 0.059.
- **The cause is aliasing: one cell's appearance is shared by many places.** For such a cell, a median of 114 entries
  at other places are at least as close by raw token (ties count). That is 106 at matching light and 130 after a light
  change of 0.05 or more, out of a median of 4,588 entries.
- **The learned key doesn't resolve it.**
  - By key, a median of 271 entries at other places rank at least as high: 298 at matching light, 255 across a change.
  - Its top 32 holds the true entry for 0.17 of cells, against 0.13 by raw token.
- **What wins instead is a recent frame, matched cell for cell.**
  - 0.976 of the winner's supporting entries were written at the query's own screen cell.
  - Their median age is 35 frames (10th to 90th percentile: 18 to 184).
  - An entry at the same screen cell implies the agent stood where it stood then. So every cell's shortlist points at
    the same few recent frames, and the place they imply collects about 50 cells' support.
- **Why the same screen cell wins among lookalikes.** The trained key keeps some dependence on the screen cell and on
  the lighting.
  - For the same token, another screen cell gives a similarity of 0.81, and another lighting 0.88. Another token gives
    0.56.
  - Among hundreds of equally close tokens, that leftover dependence decides the shortlist.
  - It isn't a shortcut learned from the training pairs: only 0.09 of the key's training positives share the screen
    cell (median age 40 frames).
- **Ruled out:**
  - the calibration, which is exact;
  - the stored entries and their offsets: coverage is 1.000 with the sense;
  - drifted entries outvoting old ones. The true place's support comes 0.98 from entries written before the outage,
    and the drifted place's only 0.05 from entries written during or after it.
- **Drift at these revisits:** 5.0 cells at the median (10th to 90th percentile: 1.7 to 11.0).
- **Paired against no recognition (Codex, 11-24, checked):** on the 1,522 panel returns where the no-recognition arm
  is drifted, recognition rescued 22 that the control missed and spoiled 21 that the control recovered.
- **The view's arrangement already separates many lookalikes (Codex, 11-24, rerun and reproduced).** This is a
  read-only ranking check on 136 drifted revisit frames from these episodes, each with at least 16 cells seen before at
  the true place.
  - Memory: the newest observation at each place from before the outage, at the true positions. Before an outage the
    estimator's positions are exact too.
  - Candidates: every place in the episode's extent with at least 16 observed cells.
  - The frozen raw tokens, compared under one shift by mean L1 over the overlap, rank the true place first on 0.728 of
    frames (0.630 after a light change of 0.05 or more), and in the top five on 0.853.
  - Comparing pooled means instead gives 0.404 (0.167 across a light change).
  - Not tested: a drifted map, and declining a convincing false match.

## What this does and doesn't touch

- **The locked design says "a learned recognition key of the new view"** (AGENT.md decision 6). The PLAN made the key
  per cell, κ(token, context), and built the context from the lighting and the screen cell only, with a shortlist of 8
  per cell. The failure is in that choice: no context from the rest of the view enters before the shortlist.
- **Not touched:** the calibration, the position code, path integration, the entries and their offsets (coverage
  1.000), and repair. The gate can only weigh the candidates it is given. Stage B's read was never run.
- **Next:** a research pass on recognition among lookalikes, then a proposal for the user and Codex. The design is
  amended before any rerun.
