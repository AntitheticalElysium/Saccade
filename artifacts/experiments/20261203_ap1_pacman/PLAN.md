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
| `p1.frames` | set after the benchmarks | |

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

## Benchmarks (`bench.sh`, before launch)

1. **The checkpoint path:** 3 updates, then checkpoint 1 with its save, encoder diagnostics and monitor (2,000
   windows), with the optimizer state resident. P1.6's lesson: gate with checkpoints on.
2. **Seconds per update at 64 steps,** self-consistency rows on from update 0 (the run's later phase): 50 updates.
3. **The fovea without checkpointing,** at 64 steps: does it fit, and what does checkpointing cost?
4. **Seconds per update at 256 steps** (the second half): 26 updates.

From these: the projected hours for a frame budget, and the budget for the night.
