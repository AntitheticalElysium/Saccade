# AP1-P, the Pac-Man demo world: plan (12-03, for review; launch tonight)

**What it is (the user, 12-03):** the demo run. It includes everything built for AP1. The eye stays as it is, because
which eye we'll use is still open. No Pac-Man-specific additions: "it's just a demo".

## The recipe (`train.py`; `check_recipe` refuses anything undeclared)

**P1.5's recipe, unchanged** (`20261116_p15/train.py`, equal to its checkpoint's configuration): F6.1 plus the spatial
history (record), route by role, the harmoniser at its fixed point, the gaze forecast and Mamba-3.

**AP1's built parts, as m0.yaml has them:**
- **The past-glimpse route** (AGENT.md decision 1, the user 12-03).
- **The place memory** (decision 6, current form 12-03): four stores, the learned correspondence, the support rule,
  ties route.

**The eye:** P1.5's chooser, 0.8 softmax + 0.2 / 49 floor (the user: keep it the same).

**For Pac-Man:**

| Key | Value | Why |
|---|---|---|
| `data.corpus` | `artifacts/pacman_v1` | 12-03 corpus; repacked tonight (below) |
| `data.actions` | 5 | none, up, left, down, right |
| `perception.cell` | 32 | 288 × 288 = 9 × 9 cells (pacman PLAN 2) |
| `perception.fovea.checkpoint` | 64 frames per piece | the user: checkpoint the fovea rather than a new stem |
| `heads.reward.support` | [−0.9, 5,010] | the corpus: rewards 10 .. 5,000 (key) + 10 (a dot in the same frame) |
| `memory.sensor` | `artifacts/pacman_v1/sensor` | the fixed camera's motion: zero (S0 label format) |
| `fixation.chooser.encoding_batch` | 128 | memory only |
| `data.accumulate_at_64` / `_at_256` | 4 / 16 | memory only: 576 frames per microbatch ran out at 32 px |
| `p1.frames` | 12.8 M (proposed) | Budget below |

## Code changes (no new functions; Craftax paths unchanged)

- **`data.frames_of` reads the packed corpus.** With frames stored as lists of bytes, one shard cost 0.36 GiB of RAM;
  the corpus would have been about 23 GiB of a 31 GiB host.
  - Repacked in place (`generator/build.py repack`): each episode's frames are now one memory-mapped byte tensor plus
    offsets.
  - Every shard was checked byte for byte before it replaced the old one. 15 GB became 9.6 GB.
  - Loading the split now adds 0.00 GiB.
- **`Perception`:** the fovea is recomputed in pieces of frames when `perception.fovea.checkpoint` is set. The tokens
  are identical; the gradients differ only in fp32 addition order (a new test).
- **The monitor and the chooser keep frames on the host** and move them piece by piece. A long Pac-Man game's frames
  are 3.4 GB; a 256-step chunk's are 1.05 GB.
  - The monitor gathers and perceives a game 512 frames at a time, and keeps the record's per-frame read on the host.
  - Its reading on P1.5's checkpoint is bit-equal to the committed monitor's.
- **The fovea's pieces bound memory without gradients too** (the monitor, the context prefix).
- **The recipe's microbatch split:** 4 microbatches at 64 steps, 16 at 256 (memory only; see Benchmarks).

## The corpus (`corpus.py`, `run/corpus.json`)

**Splits:**

| Split | Games | Frames | In play |
|---|---|---|---|
| TRAIN | 331 | 1,089,837 | 788,353 (about 7.3 h at 30 fps) |
| Monitor (held out of TRAIN) | 23 | 88,181 | 64,608 |
| DEV | 51 | 134,540 | 91,925 |
| FINAL | 45 | 156,149 | 113,021 |

- **Passes over TRAIN:** 11.7 at 12.8 M frames, 23.5 at P1's 25.6 M. P1.5 made about 10 over Craftax's 2.56 M.
- **Events in TRAIN:**
  - 101,062 frames with a dot;
  - 1,612 energizers, 1,002 ghosts eaten, 489 fruit;
  - 1,026 deaths, 207 level clears.
  - Every dying and level-clear animation lasts many frames: dying is 11.4% of frames, clears 2.1%.
- **Levels:** 1–12 are seen; 43% of frames are at level 1, where the demo starts.
- **Control in play** (what the player at the keyboard needs):
  - the stick changes on 8.1% of frames;
  - it reverses on 1.9% (about 15,000 reversals);
  - a direction is held for a median of 10 frames (p90 24).
- **One thin spot: "no input" (stick released)** is 1.4% of play frames in TRAIN (about 11,000) and 0.16% in the
  monitor. In the engine it means "keep going straight".
  - For the demo app: mapping "no key" to "hold the last direction" keeps play inside the corpus's common case.
  - That's an app choice, made later.

**Reading:** enough for the demo world.
- One fixed maze and four ghosts are covered by 10 hours of play, seen 11.7 times at the proposed budget.
- Every event is seen hundreds to thousands of times.
- More data costs about 70 minutes per million frames (8 workers), if a later reading asks for it.

## Benchmarks (`bench.sh`, measured 12-03 21:48–22:05; `run/bench/`)

**What the first attempts found (all fixed, memory-only):**
- **576 frames per microbatch didn't fit at 32 px.** The pixel heads' fp32 loss intermediates are about 57 MB each per
  512 frames, 21× Craftax's. The split is now 4 streams × 64 steps and 1 stream × 256 steps, P1-F4's rule for this card.
- **The monitor ran out of GPU memory twice:**
  - the fovea at 512 frames without gradients: it now runs in pieces in both modes;
  - the record's read kept for every frame of a game (331 KB each, 3.7 GB for an 11,180-frame game): it is now kept on
    the host.
- **It then ran out of host memory.** A whole game's frames (3.4 GB) were gathered at once; they're now gathered and
  perceived 512 at a time.
  - The monitor's reading is unchanged: the committed and current monitors give the same G1 on P1.5's checkpoint, bit
    for bit.
  - Storing the read in bf16 changed that reading, so it isn't done.

**Measured** (self-consistency rows on from update 0, as in the run's later phase; seconds per update averaged over
updates 2–25 or 26–50):

| Stage | Seconds per update | Per frame | Peak GPU | Peak host |
|---|---|---|---|---|
| 64 steps, fovea checkpointed (the recipe) | 3.67 | 3.58 ms | 2.82 GiB | 4.3 GB |
| 64 steps, fovea stored | 3.56 | 3.48 ms | 3.93 GiB | 4.2 GB |
| 256 steps, fovea checkpointed | 14.63 | 3.57 ms | 2.78 GiB | 6.0 GB |
| Checkpoint: save (2 × 440 MB), diagnostics, monitor (2,000 windows, 23 games) | about 3 min | | | 8.4 GB |

- **Checkpointing the fovea** costs 3% in time and saves 1.1 GiB of the card's 5.7.
- **Against P1.5:** 25.6 M frames took 15.3 h there (2.15 ms per frame). Here a frame costs 1.67×.

## Budget (proposed; the user decides)

| Frames | Passes over TRAIN | Projected | If launched 23:00 |
|---|---|---|---|
| **12.8 M (proposed, in `train.py`)** | 11.7 | 12.7 h + 0.5 h of monitors ≈ 13.3 h | done Friday about 12:20 |
| 25.6 M (P1's budget) | 23.5 | about 26 h | done Saturday about 01:00 |

**Why 12.8 M:**
- 11.7 passes is about P1.5's 10 over a far richer world.
- It lands tomorrow midday, leaving room for a second run before Tuesday if a reading asks for one.
- The cosine schedule follows the budget, so it can't simply be extended later.
- Every 10% leaves a checkpoint and a monitor reading.

## Design calls for the review

1. **The eye:** P1.5's chooser, unchanged (my reading of "keep things the same there").
   - The look token is not in the run, since its drive is undecided.
   - It can be added later as a fine-tune, as Codex's `20261202_eye_finetune` did on P1.5.
2. **The place memory under a fixed camera:**
   - The sensed motion is zero, so every frame has the same pose.
   - From frame 5 on, each cell reads the stores' regression over all the game's earlier writes at one key: a running,
     write-weighted average of that cell, with no forgetting.
   - It runs as built; its job here is small (the whole maze is always in view).
3. **The memory's learning rate from scratch:** 15× the backbone, World-T3's fine-tuning stage, as in m0.yaml.
   AGENT.md decision 6 item 8 lists the from-scratch rate as open.
4. **The reward support's upper end:** 5,010, from the corpus.
5. **The budget:** above.
6. **"No input" is rare** (1.4%): the demo app's key mapping, later.

## Risks for the night

- **Host memory:**
  - `/tmp` is RAM-backed and holds 13 GB: pytest's kept directories (3.5 GB) and about 150 `tmp.*` git object stores
    of 0.26–0.41 GB, still being created at 21:34. They aren't AP1-P's; they look like another agent's worktree
    snapshots.
  - The run peaks at about 8.4 GB on the host during monitors, with about 11 GB available now.
  - The user's `/tmp` quota filled at 22:06 and failed two tests (EDQUOT). I removed pytest's old directories
    (3.9 GB, regenerated by every run), and `/tmp` went from 13 GB to 8.7 GB.
  - The `tmp.*` stores (7.7 GB) remain; they're not mine to delete.
- **Restarts:** the unit restarts on failure and resumes from the latest checkpoint, losing at most 10% (`run.sh`).
  - A resume checks the sources' hashes, so `saccade/*.py` and `m0.yaml` must not change until the run ends.
- **The GPU:** another job's idle check (under 1,000 MiB) keeps it from starting while this runs.

## Launch (after review)

```bash
systemd-run --user --unit=saccade-ap1p-1203 --same-dir -p MemoryMax=20G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=5 -p StartLimitIntervalSec=12h bash artifacts/experiments/20261203_ap1_pacman/run.sh
```
