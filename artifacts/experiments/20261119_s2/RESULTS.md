# S2 on P1.5, stage 1: results (2026-11-19)

PLAN.md's protocol, `gates.json` (all numbers below), one world seed. 4,000 terminal-inclusive DEV starts from 257
episodes; the world's 8 futures per start against the simulator's 8 (oracle B), both through the same frozen readers.
"Rejects" = beyond 3 episode-bootstrap SE (the existing rule). Stage 2 (BC, L3's decision test) is not built.

## 1. The instrument passes a correct world

- **Readers on simulator frames:** HUD exact 0.979 (health) to 1.000; asleep 0.988; entity cells recall 0.92-0.97,
  precision >= 0.987; camera position exact after 16 steps in 80% of futures (the shift reader's 3.5% per-step error).
- **Null (oracle A against B, through the readers): nothing rejects.** The label-level null reproduces `oracle_l1.json`.
- **Sanity (the recorded future through the readers against B): nothing rejects.**
- **Power through the readers:** fake consequences, immortal and sudden death are each rejected (the seven
  record-level corruptions were shown on labels on 11-14 and cannot be applied after rendering).
- The prefix beliefs agree with `encode`'s at Mamba-3's bf16 floor (median RMS 0.006, max 0.036; PLAN's correction).

## 2. What passes

- **N5, the belief on its own generated history: holds.** The HUD read from the generated belief matches the
  trajectory's own read HUD as well as the real belief matches the recording, at every depth (differences <= 0.013;
  health 0.98, energy 0.87, inventory 0.97 in both). Food and drink sit at 0.56-0.63 in both: the belief's known
  limit (P1.5 RESULTS 5), not an imagination failure.
- **Internal consistency: holds.** Health read 0 while alive: 0 in both. Reward against the read health change: 0.0036
  inconsistent (simulator 0.0034). Inventory increments and decrements per item at the simulator's rates, except
  sapling collection (0.0016 against 0.0028 per step: a 10% chance event, under-drawn).
- **Energy clock on its own history: exact** in every stratum (overdue starts: 0.454 by step 16, simulator 0.444).
- **Food and drink clocks with no drop yet in the prefix: exact** (food 0.576 / 0.575, drink 0.710 / 0.708 by 16).
- **First-step consequences:** damage, death and unlocks at step 1 match the simulator (damage beside a zombie 0.170 /
  0.169; death 0.0069 / 0.0069; unlock 0.017 / 0.017).
- **Waking:** close, slightly late (awake by step 8 0.570 against 0.628; by 16 0.881 against 0.921).
- **Return per future:** 0.146 against 0.156, within 3 SE.

## 3. What fails

**1. Mobs fade (TEST_SPEC S3's bookkeeping blocker fires for cows, skeletons and arrows).**

| Kind | Count, model / simulator (relative) | 4-step persistence, model / simulator | Blocker |
| :--- | :--- | :--- | :--- |
| Zombies | 0.203 / 0.269 (-25%) | 0.911 / 0.980 | no (both below its bounds) |
| Cows | 0.466 / 0.738 (-37%) | 0.806 / 0.959 | fires |
| Skeletons | 0.049 / 0.082 (-40%) | 0.586 / 0.852 | fires |
| Arrows (count only) | 0.033 / 0.048 (-32%) | 0.129 / 0.346 | fires |

- Partly one-step, mostly compounding: cows read 0.71 at the real start, 0.63 at step 1 (-11%), 0.54 at step 4, 0.36 at
  step 16, while the simulator's stay at 0.71-0.77; zombies 0.224 at step 1 (-7%) to 0.169 (simulator 0.280).
- Two mechanisms in the event gates: mobs vanish in view (cows by day 0.016 per step against 0.001; at night 0.041 /
  0.019) and fewer enter at the edges (cows by day 0.022 / 0.045; zombies 0.006 / 0.011).
- Arrows: drawn after a skeleton in range at 0.127 against 0.204, and without one at 0.017 against 0.006.
- Limit: a reader reads generated frames off its domain (TEST_SPEC); part of a deficit could be generated mobs the
  reader misses. The monotone decline, the in-view vanishing and the step-1 level argue for real loss.

**2. The zombie cooldown is wrong at depth, both ways.** Damage given an adjacent zombie, by steps since the last hit:
3 steps 0.057 against 0.032, 5 steps 0.118 against 0.033 (3.6x false hits while cooling), 6 or more 0.595 against 0.694
(too few when ready). Death beside a zombie by step 16: 0.647 against 0.706; all terminations 0.095 against 0.107.
The same split appears one step from real histories in P1.5's queue, so it starts in P1.

**3. Overdue food and drink drops are under-drawn.** With 20 or more steps since the last drop in the real prefix,
food drops by step 16 in 0.763 of futures against 0.928, drink 0.701 against 0.802; drink also drops early in 0.007
of futures by step 4 within 9 steps of the last drop (simulator 0). Check 15 found the food drop drawn at 0.49 one step
from real histories, so this also starts in P1.

**4. Smaller:** reward-bearing unlocks by step 16 0.233 against 0.255; damage away from zombies 0.107 against 0.157
(fewer mobs, fewer hits).

## 4. What this says for P2 (the user's rule: P2's objective is chosen from where S2 fails)

- Failure 1 is P2's designed target: compounding loss under self-feeding. P2's score (LOSSES G4) is an energy score on
  the latent tokens (patched + global), not on these reader counts (Codex): whether it penalises a disappearing mob
  has to be shown on simulated futures before a run (RESEARCH.md, the objective's power check). The event gates and
  the blocker are the reading after P2.
- Coverage of this reading: every start comes from a pure-random episode (epsilon 1.0; median 1 achievement at the
  start, none holding stone, coal or iron; the simulator's own futures contain no coal or iron increment). The states
  a competent actor visits are not measured here.
- Failures 2 and 3 start one step from real histories (P1). P2's outcome credit (RESEARCH.md 1) could calibrate the
  death probability at depth; it cannot give the world the cooldown or the overdue clock.
- Not yet measured: whether imagined decisions go the right way (L3, stage 2).

## 5. Stage 1b (PLAN.md "Stage 1b"; `gates_1b.json`, scored after Codex's selector fix)

**Where the mob loss comes from (route localisation; stage 1's bank, 1,000 starts x 4 futures, the recording's own
fixation schedule and the world's own outcomes in every arm).** Mobs per frame at steps 1 / 4 / 8 / 16:

| Arm | Mobs | Paired change against free running at 4 / 8 / 16 | Alive at 16 |
| :--- | :--- | :--- | :--- |
| Simulator | 1.03 / 1.04 / 1.07 / 1.14 | | |
| Free running | 0.94 / 0.83 / 0.71 / 0.55 | | 0.897 |
| Context fed the recorded frames | 0.94 / 0.82 / 0.69 / 0.55 | -0.010 / -0.015 / +0.000 (SE <= 0.014) | 0.898 |
| Mamba and the record fed them | 0.94 / 0.94 / 0.94 / 0.99 | +0.11 / +0.23 / +0.44 (SE <= 0.045) | 0.884 |
| Both (teacher) | 0.94 / 0.95 / 0.95 / 1.01 | +0.12 / +0.24 / +0.46 | 0.884 |

The loss comes from Mamba and the record reading the world's own frames: feeding them recorded frames recovers 96% of
the step-16 deficit, while the denoiser's context reading its own frames costs nothing (P1's diffusion-forcing context
corruption already covers it). The remaining step-1 gap (0.94 against 1.03) is one-step error. Mamba and the record were
one arm; which of the two carries it is not separated.

**Competent starts (1,000 random-plan starts; the null passes on every gate).**
- Mobs fade as in random play: count 0.78 against 1.30 (-40%), 4-step persistence 0.75 against 0.88.
  - The blocker fires for cows (0.27 against 0.48; persistence 0.72 against 0.93), skeletons and arrows.
  - Zombies: 0.39 against 0.54, persistence 0.877 against 0.971 (0.094 below, just inside the 0.10 bound).
- By step 16: damage 0.27 against 0.34, death 0.10 against 0.15, food drops 0.41 against 0.47, drink drops 0.45
  against 0.54; energy drops (0.32 / 0.31) and unlocks (0.161 / 0.161) match.
- Bookkeeping: inventory changes at the simulator's rates except sapling collection (0.0004 against 0.0017 per step),
  wood sword crafting (0.0017 / 0.0031) and wood increments (0.0039 / 0.0025, too many).

**The action's effect, DO minus NOOP (764 hold pairs, through the readers; the simulator's label effect in brackets).**

| Faced block | Step 1, world / simulator | Step 16, world / simulator |
| :--- | :--- | :--- |
| Tree (wood) | 0.78 / 0.87 [1.00] | 0.47 / 0.46 [0.53] |
| Stone | 0.77 / 0.92 [1.00] (rejects) | 0.51 / 0.53 [0.57] |
| Coal | 0.34 / 0.88 [1.00] (rejects) | 0.24 / 0.66 [0.79] (rejects) |
| Iron | 0.22 / 0.92 [1.00] (rejects) | 0.20 / 0.63 [0.73] (rejects) |
| Diamond (14 pairs) | 0.00 / 0.36 [1.00] | 0.00 / 0.21 [0.86] |
| Water (drink) | 0.67 / 0.93 [1.02] (rejects) | 0.70 / 1.11 [1.25] (rejects) |

Wood and stone follow the action at depth; coal is drawn about 40% of the time and iron about 25%, from the first step
on: the P1 increment regression, measured where it matters (Codex is on it). Drinking is under-drawn too.

**Spread (randomised PIT of the simulator's futures among the world's 8; null uniform in both banks).** Calibrated for
displacement, health drops, food / drink / energy drops and death step; biased for mobs at the end (53% of the simulator's
futures above every world future on competent starts, 48% on stage 1's bank), and on competent starts for return (33%
below every world future: the world pays more reward there).

**Revisits (TEST_SPEC S2.2, competent starts).** A cell re-entering view agrees with its last clear sighting in 0.68 of
cases within 16 steps and 0.60 at 17-64, against 0.94 / 0.88 for the simulator through the same readers: the world
redraws terrain it has seen. (The camera-shift reader is shared; stage 1's self-motion gates did not reject.)

**Readers on competent simulator frames:** HUD 0.92-0.99 per quantity, entity recall 0.92-0.94 (random play: about 1.0
and 0.95-0.97); the hold table's label column shows the attenuation.

**Mamba against the record (`routes_split.json`; the same starts, seeds and fixation schedule, the first generated
frame identical in every arm).** Paired change in mobs per frame against free running, at steps 4 / 8 / 16:

| Arm | All mobs | Cows | Zombies | Skeletons | Alive at 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| The record reads the recorded frames | +0.11 / +0.23 / +0.43 | +0.29 at 16 | +0.09 | +0.045 | 0.880 |
| Mamba's percept input reads them | +0.003 / +0.014 / +0.010 (SE 0.008) | +0.004 | +0.004 | +0.0005 | 0.893 |
| Both | +0.11 / +0.23 / +0.44 | +0.29 | +0.10 | +0.047 | 0.884 |
| Teacher (all routes) | +0.12 / +0.24 / +0.46 | +0.30 | +0.10 | +0.049 | 0.884 |

The spatial record carries 94% of the self-feeding mob loss; Mamba's own input carries about 2%. In P1 the record and
Mamba are both built from clean recorded tokens, while every frame the denoiser's context holds is noised (diffusion
forcing); of the two clean routes, the record is the one whose read breaks when it integrates the world's own frames.
Its read (`record_read`) is denoiser parameters, so a denoiser-only fine-tune can change it.

**The two readers of the record (`routes_readers.json`; the same starts, seeds and fixation schedule, all four arms from
one process).** Paired change in mobs per frame against free running, at steps 4 / 8 / 16:

| Arm | All mobs | Cows at 16 | Zombies at 16 | Skeletons at 16 | Alive at 16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Both readers read the record of recorded frames (record_real) | +0.108 / +0.227 / +0.432 | +0.285 | +0.094 | +0.044 | 0.880 |
| Only the denoiser's per-cell read does (dread_real) | +0.110 / +0.228 / +0.433 | +0.285 | +0.094 | +0.044 | 0.881 |
| Only Mamba's read does (mread_real) | +0.002 / -0.001 / +0.011 (SE 0.008) | +0.003 | +0.010 | +0.001 | 0.905 |

The denoiser's own read of the record of its generated frames carries the whole self-feeding loss; Mamba's read of the
same record carries none (free running: 0.94 / 0.83 / 0.71 / 0.55 mobs per frame at steps 1 / 4 / 8 / 16). By the rule
fixed in PLAN.md, the switching rerun trains the denoiser alone.

## First-action return audit on the saved hold pairs (11-22)

CPU audit on the 764 DO/NOOP pairs from 355 source episodes. A pair shares the complete start and the 15 random
actions after the first action. The saved simulator draws use independent keys for each start/action row. The model
choice maximizes the mean discounted return of its eight archived futures. The simulator reference chooses from
the first eight draws of each simulator alternative. Both selectors are evaluated on the independent second eight
draws. The discount is the P3 setting, 0.997. Return includes the terminal step reward and zeroes later rewards.
There is no learned value bootstrap. Main selectors split ties evenly, with DO-on-ties reported separately.

| Horizon | Model choice minus always NOOP | Model choice minus always DO | Model choice minus always DO, DO on ties | Simulator A choice minus always DO |
|---|---:|---:|---:|---:|
| 1 | +0.1898 | −0.0196 | 0.0000 | +0.0001 |
| 4 | +0.1824 | −0.0181 | −0.0082 | +0.0020 |
| 8 | +0.1624 | −0.0185 | −0.0117 | +0.0062 |
| 16 | +0.1727 | −0.0113 | −0.0095 | +0.0079 |

At 16 steps, the episode-paired bootstrap interval for the DO-on-ties variant versus always DO is
[−0.0196, −0.0003]. The simulator A selector improves on always DO by +0.0079 [0.0025, 0.0136], providing a
finite-sample reference for the potential benefit of choosing. Excluding the 14 diamond pairs, the model selector's
16-step deficit is −0.0061 [−0.0154, +0.0023]. At one step the model ties on 73.6% of starts. Favoring DO on ties
erases the one-step deficit in this cohort, so a short horizon with an appropriate fallback is worth distinguishing
from deeper model-driven overrides.

Scope: these starts are admitted for collectability, making always DO a strong local default. The score only
changes the first action, keeps the archived random continuation and model gaze controller, and scores the result
on simulator labels. It measures the decision value of these saved rollout scores. P3 policy learning, matched BC
improvement and performance across the full action set remain unmeasured.

Reproduce with `.venv/bin/python -m artifacts.experiments.20261119_s2.first_action_returns --out artifacts/experiments/20261119_s2/first_action_returns.json`.

## Passive gaze and outcome consistency (11-22)

Frozen P1.5 checkpoint 10. Sampled one four-step physical successor per held-out episode after an
eight-frame recorded context, with the recorded previous action and the real belief and record at
the branch. The 72 episodes are disjoint across 24 positive recorded rewards, 24 recorded damage
events near an adjacent zombie, and 24 quiet transitions. Candidate times were capped at 512.
With coarse tokens and lighting fixed, generated 16 crops each at map centre (3, 4) and HUD centre
(7, 4), pairing stage-two noise across looks. The outcome head sees the resulting crop and its
location. Averaged its full reward distribution over crops and integrated termination over both
the crop and reward draws. Values below are absolute within-branch changes after averaging crops.

| Outcome | Mean | 90th percentile | Largest |
|---|---:|---:|---:|
| Expected reward | 0.00130 | 0.00129 | 0.05016 |
| Probability of reward above 0.5 | 0.122 pp | 0.041 pp | 5.016 pp |
| Probability of reward below -0.025 | 0.0066 pp | 0.0236 pp | 0.178 pp |
| Termination probability | <0.000001 pp | <0.000001 pp | 0.0000114 pp |

Episode 546, frame 61, accounts for the largest change, from 71.61% to 76.63% probability of
positive reward. HUD-minus-map changes are +4.94 and +5.09 pp in the two halves of the crop draws.
Changes have both signs across branches. The average total variation distance between the marginal
reward distributions is 0.00201. Only three recorded transitions in the panel terminate.

This isolates an outcome inconsistency for two passive looks on a one-step dream, holding its
physical draw fixed. It tests neither a policy's ability to exploit the difference nor gaze effects
after self-feeding. An outcome head that uses sensory evidence can satisfy the contract if its
crop-marginal prediction agrees between looks. A branch-level outcome draw is another option
provided that the observations remain consistent with the outcome and that calibration holds.

Reproduce with `JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261119_s2.gaze_outcome_check`.
Per-branch draws, cohort summaries and episode-bootstrap intervals are in `gaze_outcome_check.json`.

## Pre-look outcome information and health consistency (11-22)

**Recorded-frame test.** Frozen P1.5 checkpoint 10. Two matched MLP probes with two hidden layers were fitted
on 39,039 transitions from 128 randomly selected train episodes, then scored on 42,955 transitions
from 160 disjoint DEV episodes. Before-crop features are the predicted belief (after the previous
action and before the current observation), the previous action, the current recorded peripheral
and lighting tokens, and the projected record read after those peripheral tokens. The after-crop
probe also sees the current fine tokens and fixation. Both use the same initialization, dimensions,
minibatch order and 16 epochs of unweighted binary cross entropy. The matched feature positions
occupied by the crop are held at zero for the before-crop probe. The two native heads on the
same frames are references, scored with continuation integrated over their reward bins.

| Average precision | Reward > 0.5 (1,564) | Reward < -0.025 (923) | Termination (160) |
|---|---:|---:|---:|
| Native belief forecast, before the current percept | 0.9427 | 0.8212 | 0.8709 |
| Matched probe before the crop | 0.9749 | 0.9665 | 0.9999 |
| Matched probe after the crop | 0.9743 | 0.9609 | 1.0000 |
| Native reactive head, full percept | 0.9959 | 1.0000 | 1.0000 |

Before-/after-crop Brier scores are 0.00457/0.00489, 0.00256/0.00296 and 0.000028/0.000022.
The coarse route carries substantial outcome information in these recorded successor frames.
This pair of fits does not establish crop equivalence, and the native reactive head is stronger
than either probe. Real percepts are the available inputs here. A head fitted on real coarse
tokens still has to be checked on the sampled coarse tokens deployed in dreams.

**Existing consistency gate.** Recomputed from the saved terminal-inclusive bank
(`model.npz`, oracle B in `oracle.npz`), up to and including first termination. The original
metric rounds reward minus 0.1 times the read health change, then tests membership in {0, 1}.
That rounds away a one-heart discrepancy. A tighter check flags residuals more than 0.025 reward
units (one quarter of the reward for one health point) from the nearest integer achievement
increment. The original HUD reader gets only peripheral and lighting tokens.

| Scope | Model, original | Simulator through reader, original | Model, tighter | Simulator through reader, tighter |
|---|---:|---:|---:|---:|
| All live transitions (488,688 / 487,215) | 0.360% | 0.340% | 0.817% | 0.563% |
| First dreamed transition (32,000 / 32,000) | 0.413% | 0.291% | 0.841% | 0.578% |
| Read health drops (10,755 / 13,146) | 0.158% | 0.114% | 17.33% | 8.25% |

Direct simulator health labels have zero residual mismatches under both checks. The simulator
reader has appreciable error in the health-drop stratum, and the stratum is chosen separately in
each arm by the read health change. These are descriptive comparisons of existing rollouts. They
cannot locate signal loss to the outcome head or coarse renderer, and do not test crop agreement
or a new pre-look outcome sampler.

Reproduce with `JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261119_s2.dream_outcome_audit`.
Split episode indices, full probe scores and the consistency counts are in `dream_outcome_audit.json`.

## Archived chooser coverage versus uniform windows (11-23)

Used only the first generated frame of each frozen P1.5 rollout. The chooser sees the sampled
coarse frame before deciding where to look, so its saved fixation can be compared with the exact
chance of covering the same target under all 49 uniformly weighted windows on that frame.
Targets are from the coarse readers. The competent-history panel uses the 1,000 random-plan
starts and excludes the 764 pairs constructed around collection actions.

| Panel and target | Eligible draws | Chooser | Uniform | Difference, pp (episode bootstrap 95%) |
|---|---:|---:|---:|---:|
| Random-play histories, any visible entity | 18,901 | 56.06% | 19.68% | +36.38 [35.16, 37.55] |
| Random-play histories, any adjacent zombie | 3,193 | 29.47% | 18.77% | +10.70 [8.33, 13.09] |
| Random-play histories, health cell on read drops | 765 | 38.43% | 4.08% | +34.35 [28.08, 40.86] |
| Competent histories, any visible entity | 5,031 | 47.82% | 19.35% | +28.47 [26.36, 30.56] |
| Competent histories, any adjacent zombie | 772 | 26.68% | 18.86% | +7.82 [3.40, 12.42] |
| Competent histories, health cell on read drops | 274 | 31.02% | 4.08% | +26.94 [18.51, 36.14] |

Marginal fixation entropy was 5.572 and 5.573 bits over 32,000 and 8,000 draws, near 5.615 bits for
uniform windows. Without selecting frames by read health drops, the health cell was covered
6.63% and 6.53% under the chooser. Equal window probability gives an interior cell up to 9/49
inclusion, compared with 1/49 at a corner and 2/49 for the health cell.

The archived chooser is broad across frames and selectively covers entities and changed health
within these panels. This compares geometry on shared coarse samples. Decision value, evidence
available only in the fine crop, and the effect of uniform gaze on world pretraining require
different tests.

Reproduce with `.venv/bin/python -m artifacts.experiments.20261119_s2.fixation_coverage`.

## Return-order reliability and imitation target coverage (11-23)

Used the archived 764 `DO`/`NOOP` starts. Each first action has eight P1.5 dreams and sixteen
simulator futures. Continuation actions match within a pair. At each depth, restricted the sign
comparison to starts where the two independent eight-future simulator halves agree on a strict
expected discounted return ordering. The discount is 0.997, including reward on the terminal
step. Compared all 8 × 8 one-draw-per-action combinations, then the mean of eight per action.
Percentages are averaged by start. No critic, policy update, or return bootstrap is used.

| Depth | Simulator-consensus starts | Single comparison agrees / opposes / ties | Mean of eight agrees / opposes / ties |
|---:|---:|---:|---:|
| 1 | 161 | 53.72% / 0.08% / 46.21% | 80.75% / 0.00% / 19.25% |
| 4 | 206 | 48.77% / 5.93% / 45.30% | 75.24% / 11.17% / 13.59% |
| 15 | 337 | 45.06% / 19.89% / 35.05% | 64.69% / 27.00% / 8.31% |

The episode-bootstrap 95% interval for the single-comparison opposite-sign rate at depth 15 is
17.19–22.60%. Consensus sets differ by depth. They contain one, 23, and 89 starts that favour
`NOOP`, respectively. This tests pairwise action ordering of archived rollouts, not PMPO's
advantages against a fitted critic or the effect of its KL term. The data use a collection-stratified
cohort with random continuations and P1.5's old outcome head.

The same script censused all 2,558,440 labelled TRAIN transitions. Of these, 1,817,747 (71.05%)
come from the expert branch. Within the 1,790,343 complete eight-action windows starting on
an expert-labelled action, 17.22% of subsequent targets came from the random branch. Only
35.72% of these windows have expert labels for all eight actions, falling to 0.84% at epsilon 0.5.
Filtering whole windows would substantially change the state distribution. Masking each target
uses the recorded intervention history and retains the expert labels that follow it.

Reproduce with `.venv/bin/python -m artifacts.experiments.20261119_s2.decision_learning_audit`.

## Positive replay credit on real simulator forks (11-23)

Used the same 764 logged-history `DO`/`NOOP` forks, each with eight independent simulator
futures in half A and eight in half B per action. At each depth, take the mean return of
the two actions in A as the value estimate of an equal-mixture action policy. Include
starts where both halves agree on strict action ordering and the B action means straddle
the independent A baseline. Test positive-only self-imitation credit `max(return - V, 0)`
on the B outcomes. Returns are discounted at 0.997 through the first terminal reward.

| Depth | Starts | Lower-return action draws getting positive credit | Starts with at least one such draw | Share of clipped positive weight on the lower-return action |
|---:|---:|---:|---:|---:|
| 1 | 160 | 0.0% | 0.0% | 0.0% |
| 4 | 191 | 4.58% | 10.47% | 0.62% |
| 15 | 250 | 14.45% | 28.00% | 3.50% |

The mean B advantage of the lower-return action at 15 steps was −0.314, and the better
action's was +0.315. This is a finite-sample check on lucky returns under random
continuations, with two candidate actions equally weighted for the illustrative baseline.
The result demonstrates positive credit on some lower-return actions. The effect on a
trained agent or on the distribution of real choices requires policy training and evaluation.

Reproduce on CPU with
`.venv/bin/python -m artifacts.experiments.20261123_eye_drives.drive_credit_audit --replay-only --out /tmp/saccade-positive-replay.json`.
