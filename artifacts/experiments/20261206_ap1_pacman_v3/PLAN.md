# AP1-P v3: plan (12-06, the user's go on the bundle; for review before launch)

**What it is:** the Pac-Man demo world retrained to fix steering, as an experiment arm. The changes live here and
are installed over `saccade/` for this run only. `saccade/` stays canonical until v3 is judged.

**Why:** the world under-uses the key at the decision frame, even from real history and with the player's own key.
- **At 56 real open junctions** (CPU, native v2): it turns 13 times (23%) with the key and 5 times (9%) with none.
  On the GPU it turns 17–19 times at sampler K = 1 / 4 / 8, and 11 with none (`20261205_remake_display`; memory
  `held-key-decision-step-12-05`).
- **On the held-key panel, which is mostly reversals,** it reverses 7 of 32 times (Codex).
- **What is ruled out:**
  - it is not a late turn (0/24 turn a frame later);
  - not the sampler;
  - not self-feeding (after a correct first turn, self-fed and oracle continuations are equal).
- **Codex's census:** turns are 13% of active TRAIN transitions. What is missing is the same history continued both
  ways depending on the key (`20261205_steering_data`).

**The changes against v2 (`20261204_ap1_pacman_v2/train.py`; `check_recipe` refuses any other difference):**

| Key | v2 | v3 |
|---|---|---|
| `record.noisy_denoiser` | absent | true: the history contract below |
| `data.branches` | absent | exact engine branches at TRAIN junctions (Codex's store): native list ×5, branches ×3 |

No eye: uniform looks as in v2. The user, 12-06: the eye is fitted on the frozen v3 world afterwards.

## 1. The history contract (`noisy_record.py`)

**Training: Diffusion Forcing for the record.**
- Each frame's noisy input, at its independently drawn shortcut level, is both:
  - its own denoising query;
  - the history that later frames attend to and that the denoiser's spatial record is written with.
- **Mamba** keeps the raw record. It reads clean percepts, as before.
- **Sources:**
  - Diffusion Forcing (2407.01392) §3 and Alg. 1: the recurrent latent takes x_t^{k_t} at independent levels.
  - Dreamer 4 §3.2: diffusion forcing in training.
- **Native v2 differs:** its denoiser's record read clean percepts while its attention read the noisy ones. That gave
  the denoiser a clean route to Pac-Man's last position and motion.

**Across chunk boundaries:**
- A chunk's 8 prefix frames are the previous chunk's last 8. They keep exactly the noisy inputs and levels drawn
  there, with no redraw.
- The carry holds:
  - the noisy record's state before them;
  - their noisy inputs (periphery, glimpse, lighting);
  - their four level codes (signal and step, physical and glimpse).
- So the record a frame reads is the same however the stream is chunked (a unit test).

**The bootstrap teachers keep the student's history.**
- One student pass keeps its temporal keys and values. Both teacher passes query them, so only the frame being
  distilled moves (Codex's one-pass proof, `20261205_random_context_audit`).
- This is Dreamer 4 Eq. 7 read per frame. The reference reimplementation instead moves every frame of the chunk in
  its teacher passes (that is v2's teacher).
- With the record shared, a teacher that moved the history would read a record that disagrees with it.

**No noise-level channel into the record.** In a linear S4 record a level input only shifts a write; it cannot weaken a
noisy one as Diffusion Forcing's nonlinear RNN can, so it is not the paper's mechanism.

**Inference (dreams):**
- Each committed frame is drawn once at the context signal level, 7/8 (Dreamer 4's τ_ctx).
- That one draw enters the temporal cache (`context_pass(prepared=)`) and the denoiser's record.
- Mamba's record takes the clean generated frame.
- Already implemented in the demo's `WorldSession`. The world test's dream loop gets the same for v3's evaluation.

**The monitor** (fixed held-out G1): the same contract.
- Every frame of an episode is drawn once at the context signal level, with fixed noise.
- The noisy record scans those draws.
- Each window's 8 history frames are those same draws; the target frame is at each finest-grid level.

## 2. The branch data (`data.branches`; Codex's store, `20261205_pacman_v3_data`, HANDOFF.md and RESULTS.md)

**The store:** `run/train_store`.
- 1,000 junctions from 639 TRAIN games, 5 continuations each: turn, straight, release, early and late keys.
- Each continuation is 64 observations: 48 factual prefix observations (identical across a junction's five) and 16
  from the engine under that key. That gives 80,000 post-prefix observations.
- Factual replay is checked against the archive, and all 32 shards passed integrity checks.

**The mix (Codex's):** the native TRAIN list repeated 5 times, the branch list 3 times.
- Branch episodes make up **15.28%** of processed observations; **3.82%** come after their prefixes.
- `train.py` prints both at launch.
- Streams draw episodes from a shuffled queue as usual. Each branch starts its own belief and record (an episode
  start) and warms up on its 48 prefix observations.
- **Unchanged:** the monitor, DEV and FINAL; the reward support.
- The store's manifest hash joins the run's resume identity.

**The judge's panel:** `run/sealed_dev_panel.json`. 96 exact first-frame right-angle cases from distinct DEV games.
The engine passes all 96 paired direction checks; copying the previous position passes none.

## Budget and launch

**Budget:** v2's: 12.8 M frames, the seed, 64-step then 256-step chunks. Branch observations count toward the budget.
- **Why not extend it (the user left it to me, 12-06):** v2's monitor G1 was flat over its last three checkpoints, at
  a learning rate already decaying to its floor.
- **A longer schedule** would have to be set now (the rate follows the total), and would take about 22 h against
  11. That leaves no room before Tuesday to judge v3 and correct it.
- **If steering is still rising between ckpt_05 and ckpt_10,** a continuation that carries the optimizer forward is
  the extension.
- **The eye fit trains the eye only, on the frozen world,** so it is not more world training.

**Checked before launch:**
- **CPU tests (`test_noisy_record.py`, 6 pass):**
  - the one-pass student is v2's forward exactly;
  - teachers match a causal per-frame reference within 2e-5;
  - with no bootstrap rows, the loss is v2's;
  - two chunks reproduce one whole-sequence scan exactly;
  - the mix's arithmetic;
  - carried finest-step prefix frames give finite teachers.
- **GPU smoke (`smoke.py`):**
  - update 1 equals v2's update 1 exactly without the branches: G1 0.316844, gradient norm 1.69369. The denoiser's
    record read starts at zero, and the fresh draws are v2's.
  - checkpoint, v3 monitor and resume with teachers from update 0 pass;
  - peak memory 2.55 GiB;
  - 3.05 s per 64-step update without teachers, against v2's 2.85 (+7%).
  - The teacher phases were not timed. One 256-step update with teachers took 13.5 s (v2: 11.8).
  - Estimate: about 11–12 h.
- **The full recipe with the branch store** runs through the real entry point.

**Launch:**

```bash
systemd-run --user --unit=saccade-ap1p-v3 --same-dir -p MemoryMax=18G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=5 -p StartLimitIntervalSec=12h bash artifacts/experiments/20261206_ap1_pacman_v3/run.sh
```

## Judging (the user decides)

All against native v2 at the same budget (ckpt_05, ckpt_10), with the display readers refitted on v3:
- **Primary:**
  - the sealed exact right-angle panel (Codex): first-frame direction and displacement;
  - the junction test (key against no key);
  - the held-key panel's first frame (reversals).
- **Then:** open-loop drift, deaths and READY!, energizers, and Pac-Man and ghost persistence in long dreams.
