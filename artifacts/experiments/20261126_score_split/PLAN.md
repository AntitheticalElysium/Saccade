# The score's two jobs learn from different cells: plan (2026-11-26)

**The design under test** is AGENT.md decision 6, "The score's two jobs learn from different cells", agreed by the
user on 11-26.
- The frame score's **level** is its mean over the fetched frames. It is the gate against the null, and every cell
  trains it.
- Its **ranking** is each frame's score minus the level. Only memory cells train it: places the learned code says are
  stored but the previous frame doesn't show.
- The forward is unchanged.

**Why** (`20261126_frame_read` RESULTS, diagnoses 2-4):
- Trained by every cell, the ranking became frame age, even continuing P1.5's optimizer: 0.49 of memory cells shown
  at update 2000.
- The previous frame's cells outnumber memory cells 30 to 1.

## Step 1: engineering checks (`checks.py`, `checks.json`; done before this plan was committed)

They were run on the continued world's training path: two chunks, 2,192 fetches, three of the read's real inputs.

| Check | Result |
|---|---|
| The fetch's memory-cell mask equals score_diag's 'memory' kind | 1.0 of fetches, every cell |
| Forward with the split equals forward without it | Exactly (max difference 0.0), fused and explicit forms |
| A loss on cells that aren't memory's job moves the score only through its level | Gradient spread across a drawn frame's fetched frames 0.0, with a nonzero gradient (0.049) |
| A loss on memory cells moves the ranking | Spread 1.5 |

- **The implementation.** The score enters the read with no gradient. The level's gradient (every cell) and the
  ranking's (memory cells only) enter through straight-through terms that are exactly zero in the forward:
  `world.py`, `den.score_split`.
- A first version that split the score into two bf16 key components changed the fused forward by up to 0.008 against
  an output scale of 0.1, so it was replaced.

## Step 2: the fine-tune (`train.py`)

It is `20261126_frame_read/continued_stage_b.py`, the comparison world, with the split as the only change:
- the denoiser's own weights continue P1.5 checkpoint 10's AdamW (its groups, its final rate 1e-5, its moments);
- the read's new weights at stage B's 1e-4, warmed over 100 updates;
- the same streams, seeds and 2,000 updates; saves at 1000 and 2000.

## Step 3: the readings and their bars (fixed before results)

**1. Coverage, the failure itself.** `score_diag.py` with `SCORE_RUN` set to this run.
- Bar: the trained score's top 4 show the place of at least 0.95 of memory cells, at updates 1000 and 2000.
- For reference:

| | Prior | Continued 1000 | Continued 2000 |
|---|---:|---:|---:|
| Memory cells shown | 0.979 | 0.637 | 0.487 |

- Reported by age band (2-16, 17-64, 65+) and with the learned part's fit on log age.

**2. Reading 1**, at 2000, as `20261126_frame_read/PLAN.md` fixes it. This is class-matched revisit minus first sighting,
surprising cells, 120 panel episodes.
- **The locked bar:**
  - at least +0.470 at 2-16 and +0.469 at 17-64;
  - first sightings at least 0.311 surprising and 0.799 predictable.
- **Against the fixed stage B:**
  - *at least as good:* at least +0.514 / +0.488;
  - *worse:* below +0.495 / +0.467;
  - otherwise unresolved.
- The identity swap, the 8-frame read and the null's declared reading are reported as that plan says.

**3. Guards.** `memory_job.py` with `MJ_RUN` set to this run, at 2000, against the continued world (`memory_job.json`
there). The "trained" setting is compared:
- **cells the previous frame shows:**
  - still and unchanged, and on recently moved frames: each at most +2% (the memory-ranked proxy cost +1.8% on moved
    frames);
- **new cells:** at most +1%. This checks that the gate the level learns from every cell still protects never-seen
  places. With the level untrained, new cells were +4.6%.
- **Memory cells beyond the window:** reported against the proxy's 0.117 and the continued world's 0.180.
- **Reappearing cells:** reported (0.32 in the continued world, served by no fetch).

## Limits

- One run, one seed.
- The training streams are stage B's, and the readings use P1.5's panel episodes.
- The memory-cell mask uses the learned location code, and the code's errors become the mask's.
- Cells whose place the previous frame shows but whose content is older (reappearing cells) don't train the ranking.
- Reading 4 (dreams) isn't run.

## Cost

About 1.5 h of fine-tuning, then about 40 min of readings, one GPU job at a time (`run.sh`).
