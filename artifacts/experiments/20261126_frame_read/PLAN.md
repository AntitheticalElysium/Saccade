# The frame read: plan (2026-11-26)

The design is AGENT.md decision 6 point 5, revised 11-26. The user agreed to it ("Good job, agreed; write it, build it and
launch it"), to keeping the motion input, and to deferring selective writes. This plan tests that design. It doesn't
redefine it.

## What changes, and what stays

- **Changes: the read.**
  - Whole stored frames are fetched by one learned frame score: the top 4, and in training 4 more sampled from the rest
    by score.
  - Each drawn cell attends over the fetched frames' world cells plus a null. The logit is the sum of a content part, a
    rotary place part, and the frame's score.
  - This replaces the three cues, their budgets (12, 8, 4; 512 and 48) and the per-cell candidates of
    `20261125_place_memory`.
  - Files: `frames.py` (the memory side), `world.py` (the denoiser side and the readings), `config.yaml` (every size,
    with its source).
- **Stays.**
  - Stage A's parts: `20261125_place_memory/run/place.pt` (the code, calibration, motion model and view key, gates
    passed).
  - The store and every-frame writes.
  - The committed motion input.
  - P1.5's 8-frame window.
  - Stage B's recipe: P1.5's denoiser fine-tuned, 2,000 updates, 4 micro-batches of 4 streams, lr 1e-4, the rest of the
    world frozen.

## Step 1: engineering checks (`checks.py`, `checks.json`; done before this plan was committed)

| Check | What it guards | Result |
|---|---|---|
| masks | The facts' view, entering and glimpse shares from the codes equal true positions | 62,689 frame pairs, all equal |
| coverage | Gate: the starting score's top 4 frames show the place of at least 0.95 of revisit cells | **0.989** (0.998 / 0.985 / 0.977 at 2-16 / 17-64 / 65+; 20261125's read: 0.957 with 25 slots per cell); top 8: 0.993 |
| rotary | The read depends on the codes only through their differences | Common offset: 2e-7 against an output scale of 0.06; moving the drawn view: 0.05 |
| fused | Training's fused attention equals the explicit one | fp32: outputs 8e-8, gradients 3e-4 relative; bf16: 4e-4 and 1.5% |
| belief | The frame score's belief equals the memory tokens the world is given | 0.047 at most against 4.8 (bf16), mean 0.003 |
| paths | Training's ChunkMemory fetches what the readings' path fetches, on stage B's own first 40 chunks | 1,906 frames on 8 lanes: 0 fetched sets differ, 0 orders differ, facts within 4e-7 |

## Step 2: the matched P1 benchmark (`bench_p1.py`, `bench_p1.json`)

- **What it measures.** A full P1 update on P1.5's checkpoints, at both shapes, against the native update run back to
  back. Over P1's 12,500 short and 3,125 long updates.
- **Measured before training: about 2.45 h over P1.**
  - The read inside the world update: 1.41 h.
  - The memory phase: 0.53 h.
  - The belief pre-pass: 0.39 h.
  - Perception: 0.12 h.
  - For comparison, 20261125's read cost 5.4 h. The budget is +2 h.
- **Shareable in integration: 0.51 h.** The perception and the belief pre-pass repeat what P1's own update computes.
  Sharing them gives about 1.94 h.
- **What is left.** At 256 steps, the world update costs +1.06 s against the read's own 0.55 s measured alone
  (`prof_read_2x264.json`). That gap is not yet explained.

## Step 3: stage B (`run_stage_b.sh`: `world.py train`, then `reading1 2000`, then `reading4 2000`)

### The bars

The bars are fixed before results. "The fixed stage B" is `20261125_place_memory/run_fixed`, the current design's read
trained on the repaired path (commit 80e7940d).

**Reading 1: revisits with the sense present.** 120 panel episodes. The measure is the class-matched revisit minus first
sighting, on surprising cells.
- **The locked design's bar:**
  - at least +0.470 at 2-16 and +0.469 at 17-64 (within 0.10 of stage 1's +0.570 / +0.569);
  - first sightings within 0.03 of P1.5: surprising at least 0.311, predictable at least 0.799.
- **Against the fixed stage B (+0.535 [0.514, 0.555] / +0.513 [0.488, 0.538]):**
  - *at least as good:* 2-16 at least +0.514 and 17-64 at least +0.488 (its lower bounds);
  - *worse:* 2-16 below +0.495 or 17-64 below +0.467 (the 11-24 code's lower bounds);
  - *otherwise:* unresolved.
  - First sightings are reported against its 0.313 / 0.814.

**Reading 6: the identity swap.**
- Entering cells read as if 3 rows away. The donor class is the shifted place's class in the newest frame that the
  wrong read fetched.
- **Bar:** the share of cells drawn as the donor's class is at least the empty-memory share plus 0.30. It is reported
  against the fixed stage B's +0.407.

**Reading 4: dreams.**
- 16 steps, 2 starts per episode, 4 draws, matched noise and motion.
- **Bar:** the paired interval of memory minus empty at 16 steps or fewer lies above zero. It is reported against the
  fixed stage B's +0.254.
- **Motion use.** On movement commands with the opposite outcome told, the drawn shift follows the told motion on more
  than half the steps, pooled. Each direction is reported (the fixed stage B: 0.62 told it stayed, 0.39 told it moved).

**The read's own account** (reading 1, the correct read, at the drawn frame's last sampler step, heads averaged). Each is
reported.
- **Retrieval.**
  - The share of surprising revisit cells whose place a fetched frame shows.
  - The gain when it is shown and when it isn't.
- **Use.** On shown revisits, the share where the most-weighed stored cell is the place, and the gain when it is and when
  it isn't.
- **The null: the sparsity question (AGENT.md: the null and the fetch count are separate decisions).**
  - Measured on surprising first sightings, shown revisits, revisits not shown, and predictable first sightings.
  - Declared reading:
    - *the null does the job:* at least 0.5 on surprising first sightings and at most 0.1 on shown revisits;
    - *it doesn't:* at most 0.1 on surprising first sightings (20261125's null took about 0.02 even where nothing
      helped);
    - otherwise partly.
- **The fetch.**
  - The share of fetched frames that every drawn world cell weighs below the null: the waste a fetch price would remove.
  - In the 8-frame read, the share of weight on the score's top 4, and how often its most-weighed frame is among them:
    the score's recall.
- **Training against drawing.** Reading 1 with 8 frames (training's count, the top 8) against 4 (the `wide` variant).
  The difference is reported.

**Cost.** The training run's seconds per update and the memory share are reported. The matched P1 figure is step 2's.

## Limits

- One seed. A denoiser fine-tune, not P1. Encoders and Mamba are frozen. Glimpses are uniform.
- The score's provenance and uncertainty inputs never vary in Classic's training, so they stay at zero weight. Dreamed
  frames are therefore scored like real ones.
- The fetch price is deferred (AGENT.md). The waste reading measures what it would remove.
- Readings use the same fused read as training. The weights the read gave are captured by the explicit form, which
  equals it to bf16 rounding (check `fused`).
