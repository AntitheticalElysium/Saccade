# Will a place-keyed associative memory fit AP1? (11-28, the user: run step 1 before any design)

No model trained or changed. Part 1 (`places.py`, CPU) reads the simulator labels of every TRAIN (8,069) and DEV
(1,009) episode. Part 2 (`memory.py`, GPU, `run.sh`) runs Vector-HaSH's memory on 256 DEV episodes:
- built as its code and Methods give it;
- every visible in-bounds cell's true block is written every frame;
- the memory is read at archived revisits, before that frame's write.

Orientation check: consecutive views agree on 99.997% of overlapping cells with position = (row, col), and 66% if
the two are swapped.

## The data (TRAIN; DEV agrees within a few percent)

| Per episode | Median | Mean | p90 | p99 | Max |
|---|---:|---:|---:|---:|---:|
| Length (frames) | 214 | 317 | 625 | 2,266 | 2,500 |
| Distinct world cells seen (patterns for a per-cell memory) | 319 | 444 | 968 | 1,781 | 2,571 |
| Distinct player positions (patterns for a per-view memory) | 50 | 79 | 190 | 412 | 613 |

**Per frame:**
- 62.5 visible in-bounds cells, of which 1.4 are new on average (p90 7). So 98% of per-cell writes repeat a place
  already stored.

**Archived revisits:** cells visible again after more than 8 frames out of the recent window.
- **Rate:** 1.12 per frame.
- **Gap:** median 40 frames, p90 250, p99 1,031.
- **Cells already stored at that moment:** median 490, p90 1,236. 81.7% of revisits happen within 1,024 stored
  cells, and 99.6% within 2,048.

**Content changes:** a re-sighted cell's block differs from its last sighting in 0.18% of re-sightings, and in 0.02%
of archived revisits. The corpus world barely changes. Lighting is not counted; this is block identity.

## The memory on real episodes, and its cost at AP1's shapes

**What is measured:**
- **Recall:** the true block at archived revisits (gap > 8), 88,193 cells, with the memory alone and nothing
  learned. Corrected 11-28 (Codex): the first judge wrote out-of-map cells through clamped indices, which could
  overwrite an edge cell's last-seen record. That counted 90,761 revisits. Fixed by writing valid cells only; recall
  moved by at most 0.2 points.
- **Cost:** write plus read of 63 cells per frame, measured per stream-frame at 32 streams.
- **Projection:** onto P1's 25.6 M frames per pass. P1.5 without memory is a 15.23 h schedule; the user's budget for
  memory is at most +2 h.

| Setting | Place cells | Recall | ms per stream-frame | h per P1 pass | State (32 streams) |
|---|---:|---:|---:|---:|---:|
| Sparse ("spatial", gamma 0.1, theta 2.5), fp32 symmetrised | 342 | 43.8% | 0.072 | 0.51 | 0.02 GiB |
| | 1,024 | 78.8% | 0.265 | 1.89 | 0.14 GiB (+0.27 peak) |
| | 2,048 | 93.4% | 0.897 | 6.38 | 0.52 GiB (+1.03 peak) |
| | 4,096 | 97.8% | 3.45 | 24.6 | 2.0 GiB (16 streams only) |
| Dense ("item", gamma 0.6, theta 0.5), fp64 | 1,024 | 96.0% | 1.95 | 13.9 | 0.27 GiB |
| Dense, fp32 symmetrised | 1,024 / 2,048 | 33% / 38% (diverged: weight norm inf) | — | — | — |
| Learned per-write weight (World-T3's w) trained through the update, fp32 | 1,024 | — | 0.58 (forward + backward, 16 streams, 32-step chunk) | 4.1 | 0.50 GiB peak |

**Precision:**
- Plain fp32 covariance-form least squares breaks down over long episodes: a singular solve at 1,024 and an infinite
  weight norm at 2,048 (`logs/first_attempt`). The lab's code runs this update in float64 by default.
- Symmetrising the inverse-correlation state after each update (same math) matched fp64 exactly on the 32 longest DEV
  episodes, with recall 0.6907 in both, and runs 7x faster. It rescues the sparse setting, not the dense one.

**Changed content:**
- **Read before the change is seen:** 14 changed cells among the revisits, all recalled with the old block, as an
  unweighted least-squares write must.
- **Read after a change was already observed and written** (Codex's test; 5,576 revisits of cells whose writes have
  differed): recall of the latest block is 29 / 52 / 61 / 68% at 342 / 1,024 / 2,048 / 4,096 place cells (dense,
  1,024: 62%), against 44-98% overall. Unweighted least squares averages old and new; a learned write weight would act
  exactly here.

**Smoke-test fix:** the RL repo's W-norm clip at 100 was dropped; it fired on 978 of 2,912 lane-steps and corrupts
recall. The Nature Methods use the exact pseudoinverse.

## What it says about AP1

- **The memory needed:** a per-cell memory needs about 2,048 place cells to keep 99.6% of revisits within its
  capacity. In our measurements that costs 6.4 h per P1 pass for 94% recall: three times the 2 h budget. At 1,024 it
  fits (1.9 h), but recalls 79%.
- **The dense setting** recalls more per cell (96% at 1,024) but needs fp64: 13.9 h.
- **World-T3's learned write weight** adds the backward through the update: 4.1 h at 1,024.
- **A per-view memory** (World-T3 as published) holds at most 613 patterns and makes one rank-1 write per frame
  instead of 63. Neither its cost nor its recall for a sliding view was measured.
- **Caveat:** AP1's own episodes may run longer than the corpus cap of 2,500 frames and change the world more than
  the corpus policy does (0.18% of re-sightings here).

Logs: `logs/` (final runs), `logs/first_attempt/` (fp32 failures and the cost-mode OOM). JSON: `places.json`,
`recall_*.json`, `cost.json`.

## World-T3's memory at its own granularity (11-28 night, the user: "do the same for T3, be faithful")

**Adaptation:** World-T3 writes one pose-keyed pair per block leaving the recent window and reads at the target pose.
Here the block is one frame (our generation unit) and the pose is the player position, encoded by our trained location
code. World-T3's learned encoders, expansion W1, sample weight and base readout are untrained (W1 at nn.Linear's
initialisation, w = 1, base 0). The value is the view's true blocks (63 x 16). Blocks are the granularity test's nine
view-aligned blocks, keyed by placement and shape.

**The data** (`views.py`; TRAIN, window 8; DEV within 1 point):
- **Frames needing memory:** 453,755 have some archived cell.
- **What a pose-keyed read can return as-is:** the target's exact pose was already written on 37.6% of those frames,
  covering 44.0% of archived cells. The gap since that pose was written: median 48, p99 1,218.
- **What a view memory holds:** one stored view covers all the frame's archived cells on 97.1% of frames (99.2% of
  cells). The nearest stored pose is 2 cells away at the median and 5 at p99, so the rest needs a shifted view read.
- **Keys at need:** median 77, p99 427, max 612; 99.8% of need frames have at most 512.
- **Blocks:** the cell's own block placement is stored for 69.3% of archived cells. Keys at need: median 435, p99
  2,162; 98.5% of need frames have at most 2,048.

**Recall of true blocks at archived revisits whose exact key is stored** (`t3_memory.py`, 256 DEV episodes, window 8):

| Unit | D 256 | D 512 | D 1,024 | D 2,048 | After a written change (D 1,024) |
|---|---:|---:|---:|---:|---:|
| View (exact pose; 44.0% of archived cells) | 97.3% | 98.0% | 98.0% (fp64 97.9%) | 98.1% | 72.9% |
| Block (own block stored; 69.5% of archived cells) | 86.7% | 93.5% | 96.8% (fp64 96.8%) | 97.6% | 65.5% |

**Cost at AP1's 32 streams, one memory per denoiser layer (8), as World-T3 places them:**
- **Forward** (`t3_cost_batched.py`): the memory is bandwidth-bound, since every write streams each layer's D x D
  state. Batching the eight layers changed only D 256.

  | Unit | D 256 | D 512 | D 1,024 |
  |---|---:|---:|---:|
  | View, value width 256 | 0.87 h | 2.71 h | 10.3 h |
  | View, value width 1,024 | 1.79 h | 4.55 h | 14.0 h |
  | Block, value width 256 | 1.13 h | 3.52 h | 12.9 h |

  All per P1 pass of 25.6 M frames.
- **Learned parts trained through the update** (`t3_learned_256.py`, D 256, views):
  - the write weight alone: 0.29 ms per stream-frame, 2.1 h per pass (64-step chunk; the first, cold run read
    1.40 ms);
  - keys and weight: about 2.2 h, but the per-write states push the peak to 2.2 GiB for a 32-step chunk and
    4.2 GiB for 64 steps at 16 streams, beyond what fits beside the world model;
  - at D 512: weight alone 8.6 h; keys and weight 9.0 h at an 8-step chunk; D 1,024 does not fit.
- **Not included:** the clean hidden state each layer's value needs, an extra clean pass of every evicted frame.

**What it says:**
- **The pose-keyed view memory fits the budget** at D 256 (0.9 h forward; about 2.1 h with World-T3's learned
  weight).
- **It holds what is needed** (one view covers 99.2% of archived cells).
- **Read as-is it serves 44% of them** (at 97% recall). The other 56% depend on the world learning to read a view
  stored 2 to 5 cells away, which is untested.
- **The per-cell memory** serves every archived cell, at 79% for 1.9 h.
- **After a change has been written, every form recalls the latest block** only 52-73% of the time.
