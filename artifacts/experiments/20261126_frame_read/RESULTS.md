# The frame read: results (2026-11-26)

**Verdict: reading 1 fails.** The read itself works when a fetched frame shows the drawn place. But the trained frame
score stopped fetching such frames: they show the place for 0.338 of surprising revisit cells, against 0.989 for the
starting score (check `coverage`). The gain at 17-64 steps is gone. The identity swap, the null, the dreams' bar and
motion use pass.

**Diagnosis (below): the trained score is the culprit.** The same trained world with the score reset to its prior
fetches the place for 0.992 of cells, and beats the fixed stage B at every gap (+0.553 / +0.529). But then the null
takes almost nothing (0.003), and first sightings fall to 0.283, below their guard. The trained score's low level was
what made the null do its job. One addition to the logits carries both the fetch ranking and the read's level against
the null, and training moved both.

The run: `run_stage_b.sh`, one seed, exit 0. Stage B trained 10:52-12:18, reading 1 finished 12:31, reading 4 12:42.
- Readings: `run/eval_2000.json` (reading 1, the identity swap, the read's own account) and `run/dream_2000.json`
  (reading 4).
- Training log: `run/train_log.json`, `run/stage_b.log`.
- "The fixed stage B" is `20261125_place_memory/run_fixed`, the previous read trained on the repaired path.

## Reading 1: revisits with the sense present (120 panel episodes)

Class-matched revisit minus first sighting, surprising cells, episode-bootstrap 95% intervals.

| Variant | 2-16 | 17-64 | 65-256 | First sightings, surprising / predictable |
|---|---|---|---|---|
| **Correct read (4 frames)** | **+0.325** [0.297, 0.351] | **-0.011** [-0.028, 0.006] | -0.041 | 0.334 / 0.840 |
| Read with 8 frames (training's count) | +0.459 [0.436, 0.480] | +0.042 [0.016, 0.066] | -0.040 | 0.331 / 0.846 |
| Empty memory | +0.007 | -0.009 | -0.037 | 0.350 / 0.812 |
| Wrong place (3 rows away) | +0.002 | -0.008 | -0.045 | 0.314 / 0.789 |
| The fixed stage B, correct | +0.535 [0.514, 0.555] | +0.513 [0.488, 0.538] | | 0.313 / 0.814 |

- **The locked bar fails:** +0.325 against +0.470 at 2-16, and -0.011 against +0.469 at 17-64.
- **Against the fixed stage B: worse** (below +0.495 at 2-16 and below +0.467 at 17-64).
- **First sightings pass the guards and improve:** 0.334 / 0.840 against the guards 0.311 / 0.799 and the fixed stage
  B's 0.313 / 0.814. Memory no longer lowers first sightings.
- **Training's 8 frames against drawing's 4:** +0.134 at 2-16 and +0.053 at 17-64. More fetched frames help, because
  the score's top 4 often miss the place.

## Reading 6: the identity swap

The share of entering cells drawn as the donor's class: correct 0.264, empty 0.371, wrong **0.824**. Wrong minus empty
is **+0.453**, against a bar of +0.30, so it **passes** (the fixed stage B: +0.407). The donor is taken from a frame
the wrong read fetched, so this measures the read given a fetched frame that shows the place.

## The read's own account (the correct read, last sampler step, heads averaged)

- **Retrieval, the failure.**
  - A fetched frame shows the place for **0.338** of surprising revisit cells.
  - The gain is **+0.458** when one does and **-0.019** when none does (3,306 cells).
- **Use.** On shown revisits, the most-weighed stored cell is the place in 1.000 of cells.
- **The null does the job, by the declared reading,** but through the score's level, not the cells' match (see the
  diagnosis):

  | Cells | Null share |
  |---|---:|
  | Surprising first sightings | **0.891** (bar at least 0.5) |
  | Revisits whose place is shown | **0.047** (bar at most 0.1) |
  | Revisits whose place isn't shown | 0.888 |
  | Predictable first sightings | 0.892 |

- **The fetch.**
  - Waste: 0.000 of fetched frames are weighed below the null by every drawn world cell. Every fetched frame is used
    by at least some cells.
  - Recall: in the 8-frame read, the score's top 4 carry 0.667 of the weight. The most-weighed frame is among them on
    0.958 of draws.

## Reading 4: dreams (16 steps, 2 starts per episode, 4 draws, matched noise and motion)

| Gap | Memory | Empty | Recorded motion | Memory minus empty | The fixed stage B: memory minus empty |
|---|---:|---:|---:|---|---:|
| ≤ 16 | 0.872 | 0.695 | 0.919 | **+0.176** [0.147, 0.205] | +0.254 |
| 17-64 | 0.740 | 0.576 | 0.773 | +0.164 [0.121, 0.213] | +0.300 |
| 65+ | 0.644 | 0.572 | 0.676 | +0.072 [0.025, 0.130] | +0.270 |

- **The bar passes:** the interval at ≤ 16 lies above zero.
- **Memory helps less than the fixed stage B at every gap, most at the longest.** Dreams with memory are worse (0.872 /
  0.740 / 0.644 against 0.888 / 0.840 / 0.808). Dreams with empty memory are better (0.695 / 0.576 / 0.572 against
  0.634 / 0.540 / 0.539).
- The sampled position is right at step 16 on 0.774 of draws (the fixed stage B 0.770).

**Motion use passes pooled.** On movement commands with the opposite outcome told, the drawn shift follows the told
motion on 0.658 of steps when told it stayed (5,692) and 0.416 when told it moved (1,532). Pooled that is 0.607,
against a bar above 0.5 (the fixed stage B: 0.62 / 0.39, pooled 0.575). Told the recorded motion, the drawing follows
it on 0.88 / 0.90.

## Diagnosis: the culprit is the trained score (`prior_only.py`, `run_prior/`)

This step is beyond the PLAN: it diagnoses reading 1's failure.
- **The claim:** the shortfall is retrieval.
- **The competing explanation:** the read can't use older frames even when they are fetched.
- **The separating control:** the same trained world at update 2000, with the score's learned part zeroed. The score
  is then its prior again (the entering share, weight 1.048). Reading 1 is rerun unchanged.

| Variant (surprising cells) | 2-16 | 17-64 | 65-256 | 257+ | First sightings, surprising / predictable |
|---|---|---|---|---|---|
| **Prior score, correct read** | **+0.553** [0.531, 0.574] | **+0.529** [0.500, 0.558] | +0.495 [0.462, 0.528] | +0.459 | **0.283** / 0.832 |
| Prior score, 8 frames | +0.551 | +0.525 | +0.496 | +0.456 | 0.287 / 0.827 |
| Prior score, empty | +0.023 | -0.007 | -0.039 | -0.057 | 0.333 / 0.814 |
| Trained score, correct (above) | +0.325 | -0.011 | -0.041 | -0.031 | 0.334 / 0.840 |
| The fixed stage B, correct | +0.535 | +0.513 | | | 0.313 / 0.814 |

**Retrieval is the culprit.**
- With the prior score, a fetched frame shows the place for **0.992** of surprising revisit cells (only 39 cells
  aren't shown), against 0.338 with the trained score.
- The read then beats the fixed stage B at every gap. Both its bars pass: the locked bar, and "at least as good" (at
  least +0.514 / +0.488).
- The identity swap passes: +0.476.
- The read was never the problem. The trained score's learned part moved the fetch away from the frames that show the
  place.

**The trained score did a second job: it lowered every fetched frame against the null.**
- With the prior score, the null takes almost nothing: 0.003 on surprising first sightings, 0.000 on shown revisits,
  0.002 on revisits not shown.
- With the trained score, the null took 0.89 wherever nothing helped.
- So the trained score made the null do its job by lowering the fetched frames' logits, not through the cells' match.
- Without that, memory lowers first sightings again: surprising 0.283, below the 0.311 guard and empty's 0.333. That is
  the old read's fault (0.313 against P1.5's 0.341), only larger.

**What this means for the design.** The frame score is added to the logits of the frame's cells, in the same softmax
as the null, so it carries two things at once:
1. **Its ranking** decides which frames are fetched.
2. **Its level** decides how much any fetched frame is read against the null.

The world's loss trained both, and they moved together:
- the level fell, which helps first sightings;
- the ranking moved away from the entering share.

Why the ranking moved isn't measured. A linearised read of the score's weights puts more on the view share (+0.26)
than on the entering share (+0.03). The gradient into a frame's score sums over all drawn cells, and few of those are
entering cells. That fits a ranking pulled toward frames that show most of the view, but it is a hypothesis.

Landmark Attention normalises its block gate across the retrieved blocks, so the gate has no level that competes with
anything. Ours has one. No change is proposed here: the fix is a design decision for review.

## Diagnosis 2: what the trained score prefers, and why

**Scope.** The user asked for this diagnosis (11-26: "measure which frames the trained score prefers and run what
diagnostics you need"). It runs on stage B's own training streams: the first 60 chunks from P1.5's stream state, with
statistics on chunks 21-60.
- `score_diag.py` → `score_diag.json`.
- `fetch_value.py` → `fetch_value.json`.
- Both with `prev_slot` → `score_diag_prev_slot.json`, `fetch_value_prev_slot.json`.

**A drawn world cell is one of three kinds:**
- *previous*: the previous frame shows its place. These are **58.8 of 62 cells per drawn frame (95%)**.
- *memory*: the previous frame doesn't show its place, but an earlier stored frame does. **1.97 cells (3%)**: the place
  memory's job.
- *new*: no stored frame shows its place. **1.26 cells (2%)**.

### What the trained score fetches

| Score | Fetched frames in the last 8 | Previous frame | Memory cells shown: all | 2-16 | 17-64 | 65+ |
|---|---:|---:|---:|---:|---:|---:|
| Prior only | 0.80 | 0.16 | **0.979** | 0.976 | 0.989 | 0.975 |
| Trained, update 1000 | 0.984 | 0.25 | 0.515 | 0.889 | 0.115 | 0.000 |
| Trained, update 2000 | **0.998** | 0.25 | **0.401** | 0.731 | 0.005 | 0.000 |

- **The trained score is a recency score.** Within a drawn frame, its learned part is fitted with R² 0.98. The
  standardised coefficients (update 2000) are:
  - log age −0.19;
  - view share +0.08;
  - glimpse view +0.06;
  - in the window +0.04;
  - view key +0.02;
  - entering share +0.001.
- **The prior never held the ranking.** Within a drawn frame, the learned part's spread is 0.15 logits by update 1000
  and 0.31 by update 2000. The prior's spread is 0.0085: entering shares are 0.01-0.03, because a frame adds a couple of
  cells. "The score starts as its prior" held only while the learned part was exactly zero.
- **The level:** the learned part's mean over candidates is −6.4 at update 1000 and −9.1 at update 2000. This is what
  made the null win (diagnosis 1).

### Which cells pushed it there: the score's training signal

**The measurement.** The world's G1 is differentiated with respect to an offset per (drawn cell, fetched frame), added
to the read's logits beside the score. Each drawn cell's share of the push is read from the gradient's covariance with
the fetched frame's facts, centred within the drawn frame.

**Starting from the right ranking** (the prior fetching, read by the trained read):
- **The push toward recent frames comes from the previous cells.** They carry −1.52e-8 of the −1.54e-8 covariance
  with log age (98.5%). Memory cells carry −0.20e-8, and new cells +0.18e-8 (toward older frames).
- **The level:** new cells (−2.8e-10 per drawn frame) and previous cells (−1.6e-10) push every fetched frame down
  against the null. Memory cells push it neither way (−0.002e-10).
- **At the trained state** the level push is positive for every kind of cell (memory +1.1e-9, new +0.8e-9, previous
  +0.4e-9): it sits near equilibrium.

### Does the world's loss itself prefer the recent frames? Yes, slightly

The same trained world, the same streams and every noise draw shared, with no update. Per-cell flow error:

| Fetch | Previous cells | Memory cells | New cells | G1 against trained |
|---|---:|---:|---:|---|
| Trained score | 0.0330 | 0.1334 | 0.2396 | |
| Prior ranking, trained level | 0.0346 (+5%) | **0.0890 (−33%)** | 0.2413 | **+0.54%** [+0.12, +0.95] |
| Prior only (no level) | 0.0355 | 0.0884 | 0.2740 (+14%) | +3.75% |
| **Prior ranking, trained level, previous frame always read** | **0.0336** | **0.0883** | 0.2407 | **−1.61%** [−1.97, −1.25] |

**So the drift isn't an optimisation artefact: the objective preferred it.**
- The 5% the recent frames give the previous cells is spread over 30 times as many cells, and outweighs the 33% the
  memory cells lose.
- The memory job is too small a share of the loss to be asked for (the request lesson again).
- With the previous frame always in the read, the loss prefers the memory fetch: it gives the previous cells most of
  their help back (0.0336) and keeps the memory cells' gain.

**What the fixed slot does to the training signal** (starting from the right ranking):
- **It reduces the pull from previous cells but doesn't remove it.**
  - Their covariance with log age falls from −1.52e-8 to −0.51e-8 (−66%), and their share of the ranking variance
    falls 74%.
  - They still pull toward recent frames three times harder than memory cells (−0.17e-8), and their ranking variance
    is about the same as the memory cells' (1.6e-14 against 1.2e-14).
- **New cells then pull toward older frames** (+0.46e-8).

## Diagnosis 3: why does the denoiser gain from recent frames? It doesn't; it came to depend on them

**The user's direction (11-26).** The proposed fix below is withdrawn as reactive. First understand why the denoiser
benefits from recent frames, and change nothing until then. Measured with `context_noise.py` (`context_noise.json`,
`.npz`; the own-route control in `context_noise_own_route.log`).

**The setup.** It is fetch_value.py's setup: the same streams and noise, no update, and each cell's flow error under
five conditions:
- the trained score fetching ("recent");
- the prior's ranking with the trained level ("memory");
- only the null read ("empty");
- **P1.5 itself, with no read installed**;
- the trained fetch with only the previous cells' read nulled ("own route").

**What training does to the context.** In training, every frame carries its own uniformly drawn noise level
(diffusion forcing, `shortcut_levels`), so the denoiser's context frames are noised while the memory holds them clean.
At sampling, the context sits at signal 7/8.

**The cells the previous frame shows** (95% of drawn cells):

| Condition | Camera still | Camera moved | By the previous frame's noise level |
|---|---:|---:|---|
| **P1.5, no read** | **0.0303** | **0.0393** | flat (0.0313-0.0349) |
| Recent fetch | 0.0303 | 0.0386 | flat |
| Memory fetch | 0.0305 | 0.0434 | flat |
| Read emptied | 0.0396 | 0.0507 | flat |
| **Own route** (only these cells' read nulled) | **0.0396** | **0.0507** | flat |

- **The read adds nothing for these cells.** With the recent fetch, the trained world only matches P1.5, which has no
  read at all.
- **The clean-copy explanation is ruled out.** The error is flat in the previous frame's noise level and in the
  cleanest of the 8 frames before it, for every condition. P1.5's spatial record is built from clean tokens and
  already carries a clean per-cell history.
- **The difference is all in frames where the camera moved.** When it is still, every condition with a read matches
  P1.5.
- **The fine-tuned denoiser has handed this work to the read.** With these cells' read nulled and everything else read
  as usual, their error is 31% (still) and 29% (moved) above P1.5's. That is the same as emptying the whole read, so
  it isn't an artefact of a fully empty memory. Stage B fine-tuned the whole denoiser, and its own route for this
  content no longer works as well as P1.5's.
- **So the loss's preference for recent frames is a dependency, not a gain.** A world that relies on the read for the
  previous frame's content needs frames that show that content, newest first and most of all after a move. The trained
  score learned exactly that: frame age, then view share.
- **Memory cells**, for comparison: P1.5 0.207, recent fetch 0.133, memory fetch 0.089, read emptied 0.231. The place
  memory's gain is real, and the recent fetch gives up a third of it.
- **The HUD** is 0.0077 under P1.5 and 0.0087-0.0089 under every fine-tuned condition: stage B made it 13% worse. Not
  examined.

**The two routes carry the same content.** The denoiser's own context (the window and the spatial record) and the
read give the same thing for the previous frame's cells, equally well. Fine-tuning moved the work from the first to
the second.
- **Why the work moved isn't measured.** Weight decay can't explain it: 0.01 at 1e-4 over 2,000 updates shrinks
  weights by 0.2%.
- **It is the route competition our history already knows, in reverse.** SWAX (Cabannes et al. 2025) and Po et al.
  (2025): a local attention window starves the long-memory route of supervision. Here the new route took over the old
  one's work.
  The memory job, 3% of cells, then lost the competition for the 4 fetched frames.

**For the unified-memory question** (the user's idea: replace the window and record with one memory):
- **Recent content is most of what is drawn.** It is 95% of cells, and the read serves it as well as the
  screen-keyed window and record, after a move included. A single place-aligned store could carry it.
- **Two routes to the same content compete.** The budget of fetched frames is then spent re-serving what the window
  already holds. A unified memory makes that split explicit: how much goes to the latest frames, and how much to places
  beyond.
- **The loss's own answer** to the split, with the previous frame always read: the memory fetch, −1.61% G1.
- **What this doesn't cover**, which the window and record do today:
  - motion over consecutive frames;
  - the record's recency, which is where P1.5 drew its pixel clocks;
  - the fact that the read's values are content only, with no time.

  A unified memory would have to carry these. Nothing here measures them.

## Diagnosis 4: what the cache, the record and the read each carry, and why the work moved

**Scope.** The user called this cardinal (11-26): understand what the context window (the cache) and the memory each
contribute, and why the denoiser gave up a route that worked.

**The setup.** `routes.py` → `routes_<world>.json`. Each route is switched off with nothing else changed, on the same
streams and noise, with no update:
- **window:** each frame its own episode id, so it attends only to itself;
- **record:** another stream's real record. This keeps the input in distribution: zeroing the record's read wrecks
  P1.5, HUD error 1.5, which measures the departure from training, not the route;
- **read:** the all-null input.

Memory cells are split by whether the window holds a frame showing the place (within the last 8) or not. There are
2.40 M previous cells, 33 k memory cells within the window, 47 k beyond, and 60 k new cells.

| World, routes on | Previous, still | Previous, moved | Memory within window | Memory beyond | New | HUD |
|---|---:|---:|---:|---:|---:|---:|
| **P1.5**, window + record | 0.0303 | 0.0393 | 0.156 | 0.244 | 0.236 | 0.0077 |
| P1.5, record only (window off) | 0.0341 | 0.0434 | 0.162 | 0.249 | 0.239 | 0.0085 |
| P1.5, window only (another stream's record) | 1.833 | 1.601 | 1.118 | 1.080 | 1.099 | 2.416 |
| **Stage B 2000**, all three | 0.0303 | 0.0386 | **0.063** | 0.184 | 0.240 | 0.0087 |
| Stage B 2000, window + record (no read) | 0.0396 | 0.0507 | 0.180 | 0.267 | 0.247 | 0.0089 |
| Stage B 2000, record + read (window off) | 0.0350 | 0.0421 | 0.067 | 0.188 | 0.243 | 0.0093 |
| Stage B 2000, window + read (another stream's record) | 0.496 | 0.400 | 0.357 | 0.590 | 0.786 | 2.263 |
| Stage B 1000, all three | 0.0325 | 0.0420 | 0.076 | 0.186 | 0.244 | 0.0126 |
| Stage B 1000, window + record (no read) | 0.0355 | 0.0445 | 0.174 | 0.257 | 0.246 | 0.0127 |
| Stage B 1000, window + read (another stream's record) | 0.979 | 0.839 | 0.590 | 0.754 | 0.936 | 2.412 |

**What this shows:**
- **In P1.5 the content route is the spatial record, not the window (the cache).**
  - Given another stream's record, P1.5 draws that stream's content: error 0.03 → 1.8, HUD 0.008 → 2.4.
  - Without the window it loses 10-12% on previous cells, 4% on memory cells within the window, and 10% on the HUD.
- **The work moved from the record to the read, and the window's share didn't change.**
  - Over stage B the damage from another stream's record falls: 1.83 (P1.5) → 0.98 (update 1000) → 0.50 (update
    2000). With the read on, that damage mixes two things: reliance on the record, and the read overriding a wrong
    record.
  - The cleaner measure is with the read off too ('window', `routes_*.json`): 1.83 → 1.52 → 1.23 (still). The
    denoiser's own reliance on the record falls by a third.
  - Over the same span, the cost of removing the read on previous cells grows: +17% → +31% against P1.5.
  - Removing the window costs about the same in every world (+10% to +16% on previous cells).
  - The record's read is also among stage B's most-moved weights: 10% relative change, against 5-7.5% for the blocks.
- **The read is the only route that recalls places.** Memory cells whose place a frame in the window shows: the window
  and record give 0.156 (P1.5), the read 0.063. Removing the window from the stage B world barely changes them
  (0.067).
  - So the window holds those frames but can't use them for places the previous frame doesn't show.
  - **A memory barred from frames newer than t−8 would lose most of the recall at lags 2-8.**
- **The redundancy is between the record and the read.** Both carry clean per-cell content of what the previous frame
  showed. The record holds it per screen cell, the read per place.

**A hypothesis for why the work moved (not measured).**
- The two routes are summed into the same token. Wherever both carry the same content, the loss can't tell how the
  work is split between them: the fine-tuned world with both matches P1.5 on previous cells (0.0303 = 0.0303).
- The read also has a job only it can do, on memory cells. As it grows for that job, the split drifts onto it.
- Gradient starvation (Pezeshki et al. 2021) is the known form of the second half: once one feature carries a
  prediction, "the gradient contribution of examples containing that feature is diminished".
- **The separating control** is `control_no_read.py`: stage B's recipe with the read never used. If the record route
  holds up without the read, the read caused the move. If it degrades anyway, stage B's learning rate drifts the
  denoiser whatever is added.

### The separating control: stage B's recipe without the read (`control_no_read.py`, `routes_noread_*.json`)

| World, routes on | Previous, still | Previous, moved | Memory within window | Memory beyond | New | HUD |
|---|---:|---:|---:|---:|---:|---:|
| **Control 2000**, window + record | 0.0349 | 0.0410 | 0.162 | 0.250 | 0.239 | 0.0119 |
| Control 2000, record only (window off) | 0.0399 | 0.0460 | 0.169 | 0.256 | 0.244 | 0.0129 |
| Control 2000, window only (another stream's record) | **1.569** | **1.510** | 1.051 | 1.007 | 1.036 | 2.207 |
| Control 1000, window + record | 0.0336 | 0.0434 | 0.168 | 0.260 | 0.248 | 0.0143 |
| Control 1000, window only (another stream's record) | 1.730 | 1.593 | 1.078 | 1.055 | 1.049 | 2.108 |

The read's switch changes nothing in the control: its output weights stay at zero, so it is inert, as intended.

- **Under this recipe, the read caused the move.** Without the read, the record stays the content route.
  - Another stream's record costs 1.57 / 1.51 (still / moved) at update 2000.
  - P1.5's cost is 1.83 / 1.60. Stage B's is 1.23 / 1.21 with its read also off, and 0.50 / 0.40 with it on.
- **The recipe also drifts the denoiser by itself, by less, and part of that may be run-to-run spread.**
  - Against P1.5, the control is +15% / +4% on previous cells and +55% on the HUD. Its record reliance falls 14%.
  - The two fine-tunes' HUD errors differ by 37% at update 2000 (stage B 0.0087, the control 0.0119), and the read
    plays no part in the HUD (stage B with and without it: 0.0087 / 0.0089).
  - So differences of 15-40% between these single runs aren't separable from their trajectory spread. The threefold
    difference in record reliance is.
- **The recipe breaks the 11-19 rule (fine-tunes continue the checkpoint's optimizer).** Stage B, and so this control,
  starts a fresh AdamW at 1e-4: P1.5's peak rate, ten times its final one. Stage B inherited this from 20261125's stage
  B without the check.
  - Whether the hand-over also happens without that shock is the next section.
- **The window's share is the same here too** (+14% / +12% on previous cells when it is switched off).

### Without the shock: stage B continuing P1.5's optimizer (`continued_stage_b.py`, `routes_continued_*.json`)

The user asked for this test (11-26). The recipe is stage B's, read included, with one change:
- the denoiser's own weights continue P1.5 checkpoint 10's AdamW: its groups, decay on linear and conv weights only,
  its final rate 1e-5, and its moments;
- the read's new weights keep stage B's treatment: 1e-4, warmed over 100 updates.

The clean measures, previous cells, still / moved:

| World | All routes | Read off (own route) | Read off, another stream's record | Read on, another stream's record |
|---|---|---|---|---|
| P1.5 | 0.0303 / 0.0393 | | 1.83 / 1.60 | |
| Stage B 1000 (shock) | 0.0325 / 0.0420 | 0.0355 / 0.0445 | 1.52 / 1.42 | 0.98 / 0.84 |
| Stage B 2000 (shock) | 0.0303 / 0.0386 | 0.0396 / 0.0507 (+31% / +29%) | 1.23 / 1.21 | 0.50 / 0.40 |
| No-read control 2000 (shock) | 0.0349 / 0.0410 | | 1.57 / 1.51 | |
| **Continued 1000** | 0.0294 / 0.0386 | 0.0315 / 0.0410 (+4% / +4%) | 1.81 / 1.58 | 1.37 / 1.15 |
| **Continued 2000** | **0.0292 / 0.0382** | 0.0323 / 0.0421 (+7% / +7%) | **1.79 / 1.56** | 1.14 / 0.93 |

Other cells at update 2000, all routes on (read off):

| | Memory within window | Memory beyond | New | HUD |
|---|---:|---:|---:|---:|
| P1.5 | 0.156 | 0.244 | 0.236 | 0.0077 |
| Stage B | 0.063 (0.180) | 0.184 (0.267) | 0.240 | 0.0087 |
| **Continued** | **0.069** (0.160) | **0.180** (0.250) | 0.239 | **0.0076** |

- **Most of the hand-over needed the shock.**
  - Without it, the denoiser keeps the record as its content route: a wrong record with the read off costs 1.79 / 1.56,
    P1.5's 1.83 / 1.60.
  - Its own route is only 7% worse with the read nulled, against 31% / 29% in stage B.
  - The read still corrects a wrong record (1.79 → 1.14) because it carries the same content.
- **A small dependency still forms and grows:** +4% at update 1000, +7% at 2000. Whether it keeps growing over a P1's
  length isn't measured.
- **The read learned its job just as well.** Memory cells within the window reach 0.069 (stage B 0.063, P1.5 0.156),
  and beyond it 0.180 (stage B 0.184).
- **This is the best world so far on every kind of cell.**
  - It beats P1.5 on previous cells: 0.0292 / 0.0382 against 0.0303 / 0.0393. That is the first time the read helps
    them.
  - The HUD is back to P1.5's level (0.0076). So the shock caused the HUD damage in stage B and in the control.
  - Training G1 is 4-9% below stage B's throughout.

**Does the score still learn recency without the shock? Yes** (`SCORE_RUN=run_continued score_diag.py`,
`score_diag_run_continued.json`; the user asked for it):

| Trained score's top 4 | Prior | Stage B 1000 | Continued 1000 | Stage B 2000 | Continued 2000 |
|---|---:|---:|---:|---:|---:|
| Fetched frames from the last 8 | 0.80 | 0.984 | 0.962 | 0.998 | **0.989** |
| Memory cells shown, all | 0.979 | 0.515 | 0.637 | 0.401 | **0.487** |
| at 2-16 steps | 0.976 | 0.889 | 0.941 | 0.731 | 0.855 |
| at 17-64 steps | 0.989 | 0.115 | 0.463 | 0.005 | **0.082** |
| at 65+ steps | 0.975 | 0.000 | 0.044 | 0.000 | 0.000 |
| Learned part's level | | −6.4 | −0.8 | −9.1 | −8.2 |
| Learned part's standardised weight on log age | | −0.088 | −0.054 | −0.193 | −0.116 |

- **Reading 1's failure doesn't need the shock.** The continued world's score becomes a recency score too, only more
  slowly. Its learned part is still mostly frame age (R² 0.98), and memory beyond 16 steps is lost by update 2000.
- **The pull toward recent frames still comes from the previous cells**, measured starting from the right ranking
  (the prior fetching, the trained read):
  - their covariance with log age is −0.56e-8, a third of stage B's −1.52e-8;
  - memory cells pull −0.14e-8 and new cells +0.18e-8.
  - So the previous cells pull about four times harder than memory cells, and they are the whole of the net pull
    (−0.51e-8).
- **What that means for the chain.**
  - In this world the denoiser's dependence on the read is small (+7%), and the read helps previous cells genuinely:
    0.0292 against P1.5's 0.0303.
  - So the recency pull doesn't require a hand-over. A small, real gain on the previous cells, which the newest frames
    give best, is enough to pull the gradient, because those cells are 30 times as many as memory cells.
  - **But in this world the loss summed over all cells doesn't want the drift** (corrected 11-27, from this world's
    memory job below). With the memory ranking and the trained level, the read's cells total -1.6% error. So this is not
    the request problem: the drift goes against the loss. What lets it happen is that the fetch has no gradient (the
    score split's RESULTS.md, section 4).
  - The shock made the pull three times stronger and turned it into a dependency. It isn't the cause.

### What a score trained only through memory cells would give up (`memory_job.py`, `memory_job.json`)

The user asked (11-26) about coverage of cells already on screen ("averages could conceal important failures") and
about terrain never seen. The setup:
- The continued world at update 2000, no update; streams and noise shared across the settings.
- "Memory-ranked" is the prior's ranking with the trained level: what a score trained through memory cells aims for.
- Previous cells on frames whose camera was still for 8 steps are split by their real token's change:
  - unchanged;
  - changed but back to what the place showed 2-8 frames ago ("reappearing": something moved off it);
  - changed to something new.

| Cells | Count | Share of world-cell error | Recency score (trained) | Memory-ranked | Prior only (untrained level) | Read off |
|---|---:|---:|---:|---:|---:|---:|
| Previous, still, unchanged | 516 k | 9.6% | 0.0189 | 0.0189 | 0.0190 | 0.0208 (+9%) |
| Previous, still, reappearing | 1.6 k | 0.5% | **0.322** | 0.317 (**−3.7%**) | 0.319 | 0.317 |
| Previous, still, changed to new | 21 k | 1.9% | 0.0918 | 0.0915 | 0.0910 | 0.0934 |
| Previous, camera moved in the last 8 | 1.86 M | 63.5% | 0.0348 | 0.0354 (**+1.8%**) | 0.0355 | 0.0386 (+11%) |
| Memory within the window | 33 k | 2.2% | 0.0686 | 0.0698 | 0.0695 | 0.160 |
| Memory beyond the window | 47 k | 8.2% | 0.180 | **0.117 (−35%)** | 0.116 | 0.250 |
| New (never seen) | 60 k | 14.0% | 0.2385 | 0.2387 | **0.2495 (+4.6%)** | 0.2404 |
| HUD | | | 0.0076 | 0.0076 | 0.0076 | 0.0076 |

Bold differences have 95% intervals over chunks that exclude zero. The memory-ranked fetch's +1.8% on moved frames does
too: [+0.0005, +0.0008].

- **What memory ranking costs on cells already shown is small and confined to moved frames.**
  - +1.8% where the camera moved recently, the largest share of the error (63.5%); nothing on still frames.
  - Weighted by share, that is about +1.1% of world-cell error, against −2.9% from memory beyond the window.
- **The failure the average hides is real, but neither fetch serves it.**
  - Reappearing cells are rare (0.07% of shown cells) and the worst-drawn kind of all: 0.32, worse than first
    sightings (0.24).
  - The read doesn't help them under any fetch (read off: 0.317), and memory ranking is slightly better (−3.7%).
  - Why they fail isn't measured. One reading, not tested: the uncertain part is whether the thing covering the place
    has moved, not what lies under it.
- **For never-seen terrain, the danger is the gate, not the ranking.**
  - The read barely matters for new cells (off: +0.8%), and memory ranking with the trained level is neutral.
  - With the level untrained, new cells are 4.6% worse: the read copies stored content into places it never saw.
  - A score trained only through memory cells would set its level only from cells that want the read open.
  - So the ranking (which frames) and the gate (whether to read at all) are two jobs. The measurements point to
    training the ranking through memory cells and the gate through all cells.

### What the window carries: changed against unchanged cells (`ROUTES_DYNAMIC=1`, `routes_*_dynamic.json`)

The setup:
- Cells the previous frame shows, on still-camera frames.
- They are split by whether their real token changed from the previous frame: the chunk's top tenth of change, which
  covers creatures moving and things changing. That gives 63 k changed cells and 1.56 M unchanged.

| World | Changed, window on | Changed, window off | Unchanged, on | Unchanged, off |
|---|---:|---:|---:|---:|
| P1.5 | 0.169 | 0.188 (+11%) | 0.0247 | 0.0279 (+13%) |
| Stage B 2000 (with the read) | 0.160 | 0.196 (+22%) | 0.0251 | 0.0285 (+14%) |

- **The window's share isn't about change.** In P1.5 it is the same relative gain on changed and unchanged cells, and
  10% on the HUD.
- **Most of what it adds is on unchanged cells:** about 80% of its summed gain in P1.5.
- **What it is remains unmeasured.** It is a uniform gain of about 12% that neither the record nor the read supplies.

**The failure's chain, each link measured.**
1. For the cells the previous frame shows (95%), the read duplicates the record: P1.5 without a read equals stage B's
   recent read (diagnosis 3).
2. With the read present, stage B's fine-tune moved that job from the record onto it (the control). Most of that move
   needed stage B's optimizer shock: continuing P1.5's optimizer, the record stays the content route and the
   denoiser's own route is only 7% worse without the read (the section above).
3. A denoiser that depends on the read for those cells needs the newest frames, so the world's loss prefers the
   recency fetch. 98.5% of the pull comes from those cells (diagnosis 2).
4. The score learned exactly that: frame age (R² 0.98).
5. Memory cells, 3% of cells, lose the four fetched frames: 0.40 of them are shown.

The score is faithful to what the loss asks. The read's form isn't biased toward recency either: its keys are place only
and its values carry no time. What fails is the division of labour between the record and the read. The loss is
indifferent to it (both give 0.0303), so the learning dynamics decide it, here mostly the shock recipe's.

**Revised after the continued-optimizer world.** Links 3-5 don't need link 2's large hand-over. Without the shock, the
read helps the previous cells a little, the denoiser depends on it only a little (+7%), and the score still learns age
(0.49 of memory cells shown at update 2000). The pull is the previous cells' small gain from the newest frames, times
their 30-to-1 majority.

**Corrected 11-27: it isn't the objective.** In this world the loss summed over the read's cells prefers the memory
ranking with the trained level (-1.6%, the memory job), so link 3 holds only for stage B. Gradient descent can move
against the loss here because `FrameMemory.fetch` chooses frames with no gradient. The score learns only to weigh the
frames already fetched, and evicting one costs nothing in its gradient. The score split (`20261126_score_split`), with
only memory cells training the ranking, halves the drift and doesn't stop it. The memory cells' own pull points to
recent frames, and following it raises their error.

## Proposed fix (withdrawn 11-26 by the user as reactive: understand first; kept for the record)

Each change answers one measured cause:
1. **Separate the level from the ranking: Landmark's form.**
   - **The change:** the frame score enters the read normalised over the fetched frames (a log-softmax). It shares
     weight between frames and can't set how much memory is read against the null. The null then competes with the
     cells' own match only, as decision 6 intended: content-only values leave the null as the only way to read nothing.
   - **The cause it answers:** the score's level drifted to −9 and did the null's job. Without that level the null takes
     0.003, and new cells' error rises 14%.
2. **The previous frame is always read, as a fixed slot beside the scored frames.**
   - **The cause it answers:** with the slot, the world's loss prefers the memory fetch (−1.61%). Without it, the loss
     prefers recency (+0.54%).
   - **The previous cells keep the read's help.**
3. **The score is trained only by the cells it exists for: memory cells.** These are the drawn cells whose place a
   stored frame shows and the previous frame doesn't.
   - **The change:** the frame term is added to those cells' logits. Every other cell weighs frames by its match alone.
   - **The cause it answers:** even with the slot, previous cells pull the ranking toward recent frames three times
     harder than memory cells, and new cells pull it toward older ones.
   - **Its definition:** it is the prior's own (the share a frame shows that the previous frame doesn't). It comes
     from the learned location code, with no Craftax fact.
4. **The prior in cells, not shares:** the number of the drawn frame's cells a frame shows that the previous frame
   doesn't.
   - **The cause it answers:** the share's spread (0.0085) was 18 times smaller than the learned part's after 1,000
     updates.

**What would test it.** Bars fixed before results:
- Stage B retrained with the fix: PLAN.md's bars, and the null's declared reading.
- The trained top 4 show the place of at least 0.95 of memory cells at updates 1000 and 2000 (the score diagnosis's
  measure).

**The cost:** one more frame in the read (5 when drawing, 9 in training), about +0.35 h over P1 on step 2's figure of
1.41 h for the read.

## Cost

2.56 s per update in training, 0.157 s of it the memory phase; peak 1.97 GiB allocated. The matched P1 figure is step
2's: about 2.45 h over P1.
