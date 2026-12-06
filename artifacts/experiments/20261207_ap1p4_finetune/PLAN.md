# AP1-P4 fine-tune: soft CAER and the learned eye (12-07; the user's go, for Codex's review before launch)

**What it is:** v4 (`20261206_ap1_pacman_v4`, ckpt_10) continued for 5,000 updates with two changes, as an experiment
arm installed over `saccade/` (`caer_eye.py`, `train.py`). `saccade/` is untouched.
- **Soft CAER:** the fix for steering.
- **The AP1 learned eye:** the demo's novelty.

**Why:**
- **v4 did not fix steering.** On the sealed v4 DEV panel, both commands are right on 29/24 of 100 against v2's
  25/17, and turning is unchanged at 51%.
- **Reweighting the loss toward the key's cells did.** On matched v2 continuations (`20261206_steering_culprit`),
  the turn-straight gap rose +0.099 with soft CAER and +0.091 in the paper's form, against +0.007 for weighting
  decision frames. Sampled first frames: both commands right 42/96 (soft), 41 (paper), 33 (control).
- **The eye goes in the demo** (the user's decision of 12-02).

## The start

`train.start()` writes `run/world/latest.pt` from v4's ckpt_10 on first launch; restarts resume it.
- **Continued:**
  - the weights;
  - the optimizer: groups, Adam moments and step counts (memory rule: fine-tunes continue the optimizer);
  - the streams, Mamba's carry, the belief cache, both records (clean and capped) and the RNG states.
- **New:**
  - the recipe below and its resume identity (`validate_resume` passes on restarts);
  - a fresh eye controller;
  - checkpoints every 500 updates (512,000 frames). They are numbered 26–35 at that spacing from frame 0. The log
    starts with v4's own (monitors 1–10), plus explicit empty entries for 11–25 so the trainer does not look for them.

## The changes against v4 (`check_recipe` refuses any other difference)

| Key | v4 | Fine-tune |
|---|---|---|
| `fixation` | `{}` (uniform looks) | `predictive_eye.recipe(...)`, unchanged |
| `caer` | absent | `{tau_s: 0.5, dropout: 0.1, floor: 0.1}` |
| `p1.frames` | 12,800,000 | 17,922,048 (+5,000 × 1,024) |
| `p1.checkpoint_every_fraction` | 0.1 | 512,000 frames |

**Kept from v4:** the record law (v4's `capped_record.py`, unchanged), the loss otherwise, the data and the monitor
(v4's, so its G1 compares with v4's 0.001805). Chunks are 64 steps.

**Learning rate:** 0 until the eye's head has fitted (below), then 5e-5 constant (encoder 1.5e-5).
- 5e-5 is the rate of the CAER pilots, whose matched control showed no drift (+0.006).
- v4 ended at its 1e-5 floor. The pilots re-warmed in the same way; this departs from the "final rate" memory rule
  on the strength of the pilots' evidence.

## 1. Soft CAER (`caer_eye.shortcut_loss`, `caer_weights`, `weighted_loss`)

**The weights:** the pilot's `caer` arm exactly (2608.30897 §2.2–2.3).
- Per periphery cell, the norm of the x-prediction change when the action is removed: prev_action −1, the model's
  zero action embedding.
- At τ_S = 0.5, with one shared draw and no gradient.
- Normalised to mean 1 per stream; 0.9ρ + 0.1 on kept streams.
- 10% of streams drop the action: weight 1, and their student pass trains the null branch.
- The weights apply to the flow and bootstrap terms alike.
- The two no-gradient passes read v4's capped record, like the student.

**Why soft, not the paper's form:**
- Equivalent on Pac-Man (−0.008 [−0.013, −0.003] on the probe; 41 vs 42/96 sampled).
- The paper's form drew false changes on Craftax (false stone changes 5.2% → 13.3%).
- The soft form has Codex's Pac-Man guards: ghost misses 26.7 → 17.1%; reversal and release not significantly
  changed.

## 2. The eye: saccade's AP1 predictive eye, on v4's law

**The eye is saccade's own:** `predictive_eye.py`, `gaze_rollout.py`, `gaze_credit.py`.
- Its read: the eight-block current-only read with the 96-unit head (the design chosen with Codex, 12-04).
- Its recipe: `predictive_eye.recipe`, untouched.
  - 16 credited sites every 4,096 frames.
  - A start-up fit after 600 sites, each credited for all 49 looks, in 700 steps.
  - Replay 1,024 sites; 4 head steps per label; head learning rate 2e-4; temperature 0.125.
  - Promotions 0 → 20 → 40 → 60 → 80% learned looks.

**The agreed design, "fit the head on frozen v4 first, then the joint ramp":**
- The controller's start-up fit is that fit: the same method as Codex's frozen-world fit, on 600 sites instead of
  512.
- It runs on the actual run's stream while the world's learning rate is 0, so v4 is frozen while the head fits:
  about 150 updates, roughly 11 minutes.
- Looks stay uniform until held-out evidence publishes the head.
- Then joint training with the guarded ramp: labels resume, the candidate learns online with its start-up cohort
  replayed, and each further rung needs fresh evidence for the current candidate.

**On v4's law** (both tested):
- The eye's eight-block read takes the denoiser's capped record. It is written with the context draw the rollout
  already makes, x + ½(drawn − x), the dream law (`session.py`). Mamba's state takes the clean record.
- The credit's denoiser passes read the training pass's capped reads, not the clean ones.

**The release evaluator (`caer_eye.evaluate`, the trainer's `evaluate_eye`):** written here, because `saccade/` has
none ("No automatic production qualification evaluator is installed", `20261205_ap1_canonical_preflight`).
- **Data:** the monitor's 32 held-out games, read by fixed-seed streams with uniform looks, exactly as training
  reads them. 16 streams × 16 chunks × 64 steps; the same streams and draws at every checkpoint.
- **Labels:** 256 sites (half regular, half inverse reward frequency: `select_sites`), each credited for all 49 looks
  exactly as training credits them: the same rollout, G1 pass on v4's law without CAER, and `Credit`.
- **Score:** the candidate's look distribution against uniform. Expected next-reward and future-visual log-score gains
  per site, with 95% lower bounds by bootstrap over games.
  - `visual_lower`: over all sites;
  - `rare_reward_lower`: over sites whose next reward is outside the zero bin. That is Codex's "changed reward" role
    (`20261206_pacman_eye_cpu/measure.py`). His "uncommon" role, the top reward decile, would leave far fewer sites
    and a wider interval. This is a question for his review.
- **The gate:** `publish` itself, untouched: visual_lower > 0 and rare_reward_lower ≥ 0 (the recipe's margin).
  Results go to `run/world/eye_evaluations.jsonl`.
- **Caveat:** Codex's own release checks often failed the rare-reward bound. If no check passes, looks stay uniform
  for the whole run: the eye is fitted but never steers, and the fine-tune is CAER only. That is the design's
  behaviour, not a failure of the run.

## Checks before launch

**GPU tests (`test_caer_eye.py`, 5 pass, on v4's ckpt_10 and real v4 chunks):**
- With every weight 1, the weighted loss is `M.shortcut_loss` bit for bit, on flow and bootstrap rows.
- With CAER off, every loss term and both carried states equal v4's arm bit for bit.
- CAER's weights: kept streams have mean 1 and minimum ≥ 0.1; dropped streams are exactly 1.
- The eye's credit receives the capped reads; Mamba's carried record stays the clean one.
- The patched rollout at c = 0 gives saccade's looks and probabilities exactly; at c = 1/16 they differ.

**GPU smoke (`smoke.py`, through the real entry point):**
- **start** (the real recipe, 10 updates):
  - the start checkpoint is written and resumed;
  - the eye labels 16 sites per event with all 49 looks;
  - learning rate 0 while the head fits;
  - 4.2 s per update, 5.9–6.0 s on label updates; peak 3.14 GiB.
- **cycle** (a smoke-only fit: 32 sites, 50 steps, a checkpoint every 12 updates):
  - the head fits at update 7819 and the learning rate switches to 5e-5 at 7820;
  - the checkpoint runs the evaluator (256 sites, 140 rare, 25 games);
  - the smoke head's evidence fails the gate, so the smoke forces a publication to exercise the 20% rung;
  - active updates run at 5.1–5.3 s with labels and online fits (head loss 0.94);
  - resuming from the checkpoint works, including the eye's state, trace and log.
  - The checkpoint with the evaluator took 61 s (the smoke's monitor has 6 windows).
- **Memory:** near the limit while active, the allocator logged remapping warnings and recovered without error.
  Peak allocation 3.25 GiB of the 6 GB card.

**Time:**
- About 11 minutes frozen while the head fits.
- Then 4.2–4.3 s per update with the eye in shadow, or about 5.1 s once it is active.
- Plus 10 checkpoints with v4's full monitor and the evaluator.
- Total about 6–7.5 h, depending on whether and when the eye publishes.

**Launch:**

```bash
systemd-run --user --unit=saccade-ap1p4-ft --same-dir -p MemoryMax=22G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=5 -p StartLimitIntervalSec=12h bash artifacts/experiments/20261207_ap1p4_finetune/run.sh
```

## Judging (the user decides)

Against v4 ckpt_10, on the tools already built for v4 (`20261206_ap1_pacman_v4`: `session.py`, `panel_v4.py` with a
refitted tracker, `ghost_guard.py`):
- **Primary:** both commands right on the sealed v4 DEV panel, starting with checkpoint 26 (500 updates) as the
  in-run CAER-transfer check.
- **Guards:**
  - ghosts self-fed;
  - READY! (Codex: v4 draws it on time 2/48, v2 25/48);
  - straight progress;
  - monitor G1 against v4's 0.001805.
- **The eye:** its evaluations, rungs and look distributions from its log and trace.
- **Not covered here:** the demo display with the learned eye. The display's dream session uses uniform looks; it
  needs the eye's controller in the loop.
