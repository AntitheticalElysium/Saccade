# AP1-P4: plan (12-06 evening; the user's call, for review before launch)

**What it is:** the Pac-Man demo world retrained on Codex's fresh corpus, with the denoiser's record trained at the
dream's first-step error scale. It is an experiment arm: the changes live here and are installed over `saccade/` for
this run only. `saccade/` stays canonical until v4 is judged.

**What follows it (tomorrow, separate plan):** a fine-tune of v4 with CAER and the learned eye (the user, 12-06).

## The changes against v2

`20261204_ap1_pacman_v2/train.py` is the base. `check_recipe` refuses any other difference.

| Key | v2 | v4 |
|---|---|---|
| `data.corpus` | `artifacts/pacman_v2` | `artifacts/pacman_support_v4` (section 2) |
| `data.monitor_fraction` | 0.05 | 0: v4 carries its own monitor split |
| `record.denoiser_noise` | absent | 1/16 (section 1) |

Everything else is v2's:
- the seed and the 12.8 M-frame budget;
- 64-step chunks, then 256-step chunks;
- shortcut forcing with its bootstrap start;
- uniform looks;
- the reward support [−0.9, 5,010] (v4's TRAIN rewards are 0 to 5,000).

**Not v3's contract.** v3 changed four things at once:
- its record read the full random noise;
- its bootstrap teachers kept the student's history;
- its prefix frames were carried across chunks;
- its data mix diluted lifecycle events.

v3 regressed, and the cause was never fully separated. v4 keeps v2's validated loss, so the record write is the only
training change besides the data.

## 1. The record law (`capped_record.py`)

**Why:** a world in a dream writes its own generated frames into the record. v2 trained that record only on clean
frames.
- **Codex's measurements** (`20261206_steering_decision`):
  - on 152 native v2 rollouts, the first generated write differs from the factual one by 0.087 RMS;
  - a 1/16 corruption gives 0.085.
- **Probe on v3's tokens:** recent heading stays readable at 92.5% under the 1/16 cap, against 94.4% clean and 1.3%
  under v3's full training corruption.
- **The failure it targets** (`20261206_demo_failure_audit`, v2, 24 starts): later ghost misses rise from 6.3% with
  factual feedback to 31.5% self-fed. The record is the one carried input trained only on clean frames. Which carried
  input causes the rise is not measured.
- **Sources:**
  - Dreamer 4 §3.2: slightly corrupt the past inputs (τ_ctx), which our attention context already does at 7/8.
  - Diffusion Forcing §3: the recurrent latent integrates noisy observations.
  - Neither source gives the 1/16 rule. It comes from Saccade's own measurement.

**Training:**
- The denoiser reads its own record. Each frame is written as x + c(ε − x), with c = 1/16 and ε the noise the
  student drew for that frame (Codex's bounded write of the shared diffusion residual).
- Every signal level is at most 7/8, so 1 − τ ≥ 1/8 > c and the cap always binds.
- Mamba keeps the clean record.
- **The loss otherwise:**
  - `shortcut_loss` draws the levels and noise exactly as `M.shortcut_loss` does, scans the capped record, and calls
    the unchanged loss.
  - So c = 0 is v2 exactly: every term and both carried states (a GPU test).
- **Across chunks:** the capped record's state before the next chunk's prefix is carried, as the clean record's is.

**The monitor:**
- `TR._monitor` with the denoiser reading the capped record over each whole episode.
- Its noise is one fixed draw per episode, from its own seed, independent of the windows' draws.
- So c = 0 is `TR._monitor` exactly (smoke, on v2's ckpt_10).
- v4's monitor is a different split from v2's, so the numbers do not compare across the runs.

**Dreams (`session.py`, for the evaluators and the demo):**
- Each committed frame is drawn once at the context signal level, 7/8. The cache reads that draw.
- The denoiser's record reads x + (c / (1 − 7/8))(drawn − x) = x + ½(drawn − x), from the same draw.
- Mamba reads the clean record.
- saccade's `load_world` refuses v4's corpus, so a v4 checkpoint cannot be dreamed with the clean-record law by
  mistake.

**What it does not cover:**
- By frame 5 of a native rollout the real write error is 0.20 RMS, 2.4× the cap. Around Pac-Man it is 0.70, against
  0.085 for the cap.
- The cap trains robustness to the first step's error, not to accumulated drift (Self Forcing would; that is a
  separate mechanism).

## 2. Corpus v4 (Codex, `20261206_pacman_production`)

- **Size:** 2,000,026 TRAIN observations from 6,081 fresh parent games. Its own monitor (32 episodes), DEV (300) and
  FINAL (360) splits, with disjoint ancestry.
- **12,000 exact same-history forks** at decision frames (6,353 strict perpendicular). Neither of my v2 pilots tested
  examples like these.
- **At v2's budget, against v2:**
  - successful open-junction turns 3.02×;
  - reversals 2.02×;
  - no-key observations during play 3.2×;
  - lifecycle events at least v2's (death-to-READY 28,050 against 27,813).
- **Verified:** packed shards byte-identical to replayed anchors, the pairs' prefixes, loader passes at 64 and 256
  steps (Codex).

## Budget and launch

- **Budget:** v2's, 12.8 M frames, about 6.4 passes over v4's TRAIN.
- **Time:** v2 took 2.86 s per 64-step update and 11.8 s per 256-step update, about 10.1 h plus monitors. The capped
  scan adds one no-gradient record scan per microbatch (measured below).

**Checked before launch:** see "Checks" below.

**Launch:**

```bash
systemd-run --user --unit=saccade-ap1p-v4 --same-dir -p MemoryMax=18G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=5 -p StartLimitIntervalSec=12h bash artifacts/experiments/20261206_ap1_pacman_v4/run.sh
```

## Judging (the user decides)

All against native v2 at the same budget, on Codex's v4 panels (`20261206_demo_failure_audit/panel.py`), with
readers refitted on v4.
- **Primary:** both commands right on the sealed v4 DEV panel.
  - v2 scores 25/100 and 17/100 over two draws.
  - The factual frames score 89/100.
  - FINAL stays sealed until the candidate is chosen.
- **Guards:**
  - named-ghost persistence self-fed against factual feedback (v2: later misses 31.5% against 6.3%), the cap's own
    target;
  - signed straight progress at the first step (v2 0.65× the truth);
  - reversal and release on the held-key panel;
  - READY! after death, death onset, and frightened, each against matched controls;
  - the monitor G1 trend.
- **Attribution:** the run changes the data and the record together.
  - Steering from real history is the corpus's question.
  - Self-fed persistence is the record's.
  - If v4 disappoints, a 500-update continuation at c = 0 is the separating control.

## Checks (12-06, before launch)

**GPU tests (`test_capped_record.py`, 4 pass, on the real recipe and real v4 chunks):**
- At c = 0 every loss term and both carried states equal native `p1_losses` bit for bit, on flow and bootstrap rows.
- At c = 1/16:
  - the denoiser reads exactly the record scanned over x + (ε − x)/16, with ε the student's own draw;
  - Mamba's record and every term but G1 are unchanged;
  - the carried capped state is that scan's state before the next prefix;
  - the write's perturbation is at the measured scale.
- Outside a chunk the loss is `M.shortcut_loss`.

**GPU smoke (`smoke.py`):**
- **Monitor on v2's ckpt_10** (12 windows):
  - at c = 0 the arm's monitor equals `TR._monitor` at every level;
  - at c = 1/16 the clean-trained v2 scores G1 0.00184 against 0.00174, as expected for a world never trained on that
    record.
- **Plain, 4 updates:** finite. Update 1: G1 0.317, gradient norm 1.64.
- **Resume** (teachers from update 0, a 4,096-frame budget): checkpoint, the arm's monitor, and the resumed third
  update pass. The carried dict is {raw, capped}, finite, the two states different. The arm's files are in the run's
  provenance.
- **Timing with teachers:**
  - 3.33–3.50 s per 64-step update;
  - 13.35 s per 256-step update, against v2's 11.8 (+13%, the extra scan; v3's was the same);
  - peak 2.54 GiB.
- **Estimate:** about 11–11.5 h with monitors.

**`session.py` (the dream law), checked on CPU with the smoke checkpoint** (off the training GPU):
- The draw object gives the cache the full draw and gives the denoiser's record the write x + ½(drawn − x).
- At c = 0 the denoiser's record equals the clean record bit for bit, after a 40-frame warm-up and a step.
- At c = 1/16 they differ (RMS 0.0096).
- The patch is removed after each call.

**Launched 12-06 19:40** (`saccade-ap1p-v4`).
