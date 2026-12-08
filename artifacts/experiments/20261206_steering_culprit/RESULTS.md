# Why the Pac-Man world under-uses the key (12-06; for review)

**The question (the user, 12-06):** find the culprit of the weak steering before another overnight run. v2 is the
reference world: v3 regressed, and the frozen eye left steering unchanged (Codex, `20261206_v3_result_audit`).

## Established

**1. The decision is in the data and in the tokens.**
- On 21,398 DEV decision frames (play, Pac-Man moving, the held key perpendicular to his motion, turn rate 54%), the
  game's steering rule (the world test's simulator) predicts the turn from:
  - exact positions and the key: **93.2%**;
  - **positions read from v2's real tokens** by its tracker (median error 0.79 px) and the key: **87.7%**. P(turn)
    is 0.90 when he turned and 0.15 when he went straight.
- A small MLP trained end to end on the tokens of t-1 and t-2 plus the key reaches 76% (0.76 / 0.28). The key and
  motion alone give chance. (`info_probe.py`, run/info_probe.json.)

**2. The world uses the key weakly, through the denoiser's adaLN only.**
- **The probe** (teacher-forced, from real history; `probe_key.py`): the denoiser's x-prediction of the next frame
  from pure noise, projected on the engine's turn-minus-straight frames, on Codex's 96 sealed right-angle roots.
  1 = turn, 0 = straight.
- **v2 final:** turn key 0.64, straight key 0.24, both routes.
  - Through the denoiser's adaLN action alone: 0.63 / 0.24.
  - Through Mamba's action token alone: 0.24 / 0.24 (the key's effect through it is nil).
- **The learning curve, turn-straight gap:** 0.07 (ckpt_02), 0.32 (ckpt_05), 0.40 (ckpt_10). The second half added
  0.08 as the learning rate decayed.
- **v3 final:** 0.52 / 0.28, gap 0.24.
- **Timing is not involved:** every sealed turn starts at the frame boundary, with Pac-Man within 1 px of the
  junction centre at the last real frame. The key alone decides there.

**3. Not the cause (measured):**
- the key's alignment (training gives the denoiser the key that produced the frame);
- sampler steps (K = 1 / 4 / 8 give the same turns);
- self-feeding (after a correct first turn, self-fed and oracle continuations are equal);
- the record contract (Codex: the clean record at inference does not rescue v3; v3's noisy record is worse);
- the eye (Codex: the frozen learned eye leaves both-command success at 13 → 14 / 96).

**4. The decision's training signal:** v2 TRAIN windows, flow rows, `accounting.py`.
- **Pac-Man's two cells (t-1, t):** 20% of G1 on play frames and 23% on decision frames.
- **The decision frames' Pac-Man cells:** 5.8% of all G1.
- **Their gradient into the denoiser:** cosine 0.05–0.10 to the total, norm 5% of the total, at every checkpoint.
- So the share is not tiny, unlike Craftax's single-cell consequences (0.31%, 10-29). But the update barely aims at
  it.

## Matched continuations of v2 (`pilot.py`; probe at tau 0, turn key / straight key)

Every arm resumes v2's ckpt_10 (weights, optimizer moments, streams, carried states) and runs 500 updates of 64-step
chunks at a constant learning rate of 5e-5. All arms use the same copy of the shortcut loss.

| Arm | Turn key | Straight key | Gap |
|---|---|---|---|
| v2 ckpt_10 (start) | 0.639 | 0.243 | 0.396 |
| control: native loss | 0.646 | 0.244 | 0.402 |
| dose: Pac-Man's cells ×4 on play frames (labels; diagnostic) | 0.729 | 0.202 | 0.527 |
| noise: high-noise allocation | 0.666 | 0.227 | 0.439 |
| caer: CAER's action-effect weights (no labels) | 0.702 | 0.200 | 0.502 |
| frames: whole decision frames ×4 (the data-frequency analogue) | 0.681 | 0.272 | 0.409 |

**The arms:**
- **noise:** flow rows' signal level drawn with SD3's shift (s = 3), and the ramp weight 0.9τ + 0.1 replaced by 1
  ("Most of the Way There", 2611.34435 §3.3).
- **caer:** CAER's reweighting (2608.30897 §2.2–2.3), with the model's own zero action embedding as the null.
  - **Correction (12-06 evening):** this arm is softer than the paper.
    - The paper uses ρ itself on samples that keep the action and 1 on dropped samples. Its floor (1 − p)ρ + p is
      only the average over dropout (Eq. 5).
    - The arm applied 0.9ρ + 0.1 on top of the dropout, an effective 0.81ρ + 0.19.
    - The paper-faithful arm is `caer_paper`.
- **frames:** the whole loss (flow and bootstrap) of decision frames ×4, the allocation within a frame unchanged.
  - Decision frames: the key held on the step into frame t perpendicular to Pac-Man's motion at t−1, turn or
    straight outcome. They are 24% of play frames.
  - This gives the key's cells on decision frames about 13.5% of the loss, against 14.5% under the dose.
  - The arm stands in for a turn-rich corpus: the same frames weighted more, but no new histories.

**Paired gap against the control** (same 96 roots and noise; bootstrap 95% interval; roots improved):

| Arm | Gain | Interval | Roots improved |
|---|---|---|---|
| dose | **+0.125** | [+0.109, +0.141] | 94 / 96 |
| caer | **+0.099** | [+0.073, +0.123] | 81 / 96 |
| noise | +0.037 | [+0.024, +0.050] | 73 / 96 |
| frames | +0.007 | [−0.003, +0.017] | 58 / 96 |
| v2 ckpt_10, no further training | −0.006 | [−0.019, +0.006] | 45 / 96 |

**Reading:**
- **More training at a working learning rate does not move the gap.** Weighting the loss toward the cells the action
  changes does, within 4% of a run.
- **The label-free form (CAER) gets 80% of the label dose's gain.**
- **Allocating training toward high noise helps less.**
- **Weighting the decision frames does nothing.** The key's cells there get the same share of the loss as under the
  dose, but the extra weight on the frames' other 79 cells steers the update elsewhere.
  - Both keys drift toward turning (0.646 → 0.681 and 0.244 → 0.272). The world learns the frames' turn rate, not
    the key's effect.
  - So more exposure to the same decisions does not fix steering; allocation within the frame does.
  - New histories (coverage) are a separate question: `familiar.py` compares TRAIN and DEV turns.

**Coverage does not separate them either** (`familiar.py`, run/familiar_ckpt_10.json).
- **The test:** 128 natural decisive turns each from TRAIN (each TRAIN transition visited about 12 times by v2) and
  DEV, drawn by the same rule.
- **The method:** v2 is warmed on the real history, then predicts the turn frame at τ = 0 under the factual key and
  under the straight-on key, with shared noise.
- **The score, g:** how far the factual key moves the prediction toward the true frame, over Pac-Man's 3 × 3 cells.
- **TRAIN 0.365, DEV 0.351:** the difference is +0.014 [−0.059, +0.089].
- **Reading:** the world under-learns the key on the junctions it trained on as much as on held-out ones. That is an
  under-fitted learning signal, not missing coverage. The Craftax audit's familiar test found the same for coal and
  stone on P1.5.

## The culprit

The world under-learns the key's effect because its loss is spread uniformly over the frame. The key's consequence
is a few cells. Their gradient is nearly orthogonal to the total update (cosine 0.1), and plain training stops
sharpening it (the control). Directing the loss at the action-dependent cells sharpens it at once, with or without
labels.

The same failure was diagnosed on Craftax on 10-29 (single-cell consequences under the uniform loss), and E14 found
then that only a selective dose with matching negatives worked. CAER is that dose, made general: the weights come from
the model's own with-action / without-action difference.

## Sampled behaviour and cost (`behaviour.py`, run/behaviour.json)

The sealed panel's first frames are dreamed by each pilot (K = 4, one sample per root, seeds shared). They are read by
v2's tracker and scored by Codex's scorer. The native G1 monitor runs on 400 held-out windows.

| Pilot | Turn arm right | Turn arm straight | Straight arm right | Both right | Monitor G1 |
|---|---|---|---|---|---|
| control | 52 | 16 | 61 | 33 | 0.00204 |
| caer | **59** | 14 | 63 | **42** | 0.00206 |
| dose | 61 | 11 | 66 | 45 | 0.00212 |
| noise | 53 | 13 | 57 | 32 | 0.00208 |

**Reading:**
- **The sharper conditional means show up in sampled turns:** both commands right at the same root, 33 → 42 (CAER) and
  45 (dose), with one sample per root.
- **The rest of the frame costs little:** monitor G1 +1% (CAER), +4% (dose).
- **Noise allocation does not change sampled behaviour.**

**Not measured:**
- the trend beyond 500 updates;
- 256-step chunks (the pilots ran 64);
- CAER combined with noise allocation;
- long rollouts and events.


**Literature (read 12-06):**
- **CAER:** reweights the per-token loss by the norm of the prediction change when the action is removed, at
  τ_S = 0.5, with no gradient (Eq. 2).
  - Weights are normalised to mean 1 per sample (Eq. 4). 10% of samples drop the action and take weight 1, which
    trains the null branch; averaged over dropout, the floor is 0.1 (Eq. 5).
  - On Wan 2.2 it beats uniform MSE on camera control (0.641 → 0.661), LIBERO (57.7 → 61.8), RoboTwin (62.35 →
    63.13) and PoseAnything (0.742 → 0.775).
  - Table 5: dropout 10% and τ_S 0.5 are best of the values tried.
  - **Only fine-tuning is shown** (§3.1: a pretrained Wan 2.2 5B, 1k–20k steps). There is no from-scratch run.
    Uniform MSE leads at the earliest checkpoints, and CAER overtakes later (§3.4, Fig. 4).
  - Robot actions enter through "MLP-based DiT modulation", the adaLN family that Saccade uses.
- **Dreamer 4** (2509.24527):
  - Actions are interleaved tokens, each component embedded and summed (§3.2).
  - The loss is uniform latent MSE with the ramp w(τ) = 0.9τ + 0.1 (Eq. 8), which gives high noise the least
    weight. There is no spatial reweighting.
  - Minecraft is first person, so most actions move the whole frame. It trains on 2,541 h (about 183 M frames,
    against our 12.8 M).
  - It reports the residue: "inventory items are sometimes unclear or change over time" (§4.2).
- **"Most of the Way There":** "action consequences are decided largely at high noise levels". It shifts training
  toward high noise with uniform weighting. With adaLN, high-noise training gave 52.7 → 61.2; separate action tokens
  then added nothing (−0.4).
- Our Dreamer 4 ramp weights full noise at 0.1.
- **Action tokens against adaLN, elsewhere:** mixed. UWM found adaLN better; ACWM-Phys found cross-attention better
  only for high-dimensional actions. Ours is 5 keys.

## Does it generalize? Craftax (12-06 evening; `craftax.py`)

**The test:** matched 500-update continuations of P1.5 (Craftax), with P1.5's chooser, constant learning rate 5e-5
and 64-step chunks.
- Control: the native loss.
- CAER in the paper's form (`caer_paper`: ρ on kept streams, 1 on the 10% dropped).
- **Judge:** the increment audit's own banks and machinery (48 DEV histories per cohort, 8 K = 4 draws, digit readers
  fitted per world). Plus matched negatives: the same faced coal or stone with the tool and a non-DO action, count
  unchanged.
- Intervals resample parent episodes.

| Cohort (exact digit) | Control | CAER | Difference |
|---|---|---|---|
| Coal 1→2 | 0.091 | 0.221 | **+0.130** [+0.096, +0.169] |
| First iron | 0.365 | 0.562 | **+0.198** [+0.148, +0.247] |
| Stone 1→2 | 0.914 | 0.958 | +0.044 [+0.018, +0.081] |
| First coal | 0.740 | 0.776 | +0.036 [−0.005, +0.081] |
| First wood | 0.974 | 0.969 | −0.005 [−0.021, +0.010] |
| Stone 2→3 | 0.544 | 0.370 | **−0.174** [−0.233, −0.117] |
| False stone change, non-DO | 0.052 | 0.133 | **+0.081** [+0.033, +0.143] |
| False coal change, non-DO | 0.000 | 0.005 | +0.005 [0, +0.014] |

**Reading:**
- **The mechanism generalizes.** The rare increments Craftax failed on improve a lot, label-free.
- **Stone 2→3 gets worse.** The first estimate moves further toward the increment (+0.19), but sampled futures copy
  the digit more: 236 vs 173 of 384 draws.
- **False changes rise.** On the negatives the extra false changes are mostly decrements (33 vs 8 of 384), plausibly
  a placed stone that the engine did not place.
- So CAER is not free in this form. E14's lesson holds: a focused dose needs its negatives.
- **The control continuation alone moves P1.5 a lot** (stone 2→3's first estimate 0.64 → 0.33), so only the matched
  difference is meaningful.
- The soft form (+0.099 on Pac-Man) was not run on Craftax.
- The paper form on Pac-Man was cut by the 18:30 reboot.

## CAER's two forms on Pac-Man (12-07 morning)

The paper-faithful arm (`caer_paper`), cut by the 18:30 reboot, rerun on the same matched v2 continuation.

| Arm | Gap vs control | Both commands right (sampled, of 96) | Monitor G1 |
|---|---|---|---|
| control | 0 | 33 | 0.002039 |
| caer (soft: 0.9ρ + 0.1 on kept streams) | +0.099 [+0.074, +0.124] | 42 | 0.002060 |
| caer_paper (ρ on kept streams) | +0.091 [+0.066, +0.116] | 41 | 0.002072 |
| dose (labels) | +0.125 [+0.109, +0.141] | 45 | 0.002120 |

**Paper minus soft:** −0.008 [−0.013, −0.003] on the probe.

**Reading:**
- On Pac-Man the two forms are equivalent in practice.
- On Craftax, the paper form showed false changes (above). The soft form was not run there.
- Codex's guards on the soft form: ghost misses 26.7 → 17.1%; reversal and release not significant.
