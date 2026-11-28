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
- **Recall:** the true block at archived revisits (gap > 8), about 90,800 cells, with the memory alone and nothing
  learned.
- **Cost:** write plus read of 63 cells per frame, measured per stream-frame at 32 streams.
- **Projection:** onto P1's 25.6 M frames per pass. P1.5 without memory is a 15.23 h schedule; the user's budget for
  memory is at most +2 h.

| Setting | Place cells | Recall | ms per stream-frame | h per P1 pass | State (32 streams) |
|---|---:|---:|---:|---:|---:|
| Sparse ("spatial", gamma 0.1, theta 2.5), fp32 symmetrised | 342 | 43.9% | 0.072 | 0.51 | 0.02 GiB |
| | 1,024 | 78.9% | 0.265 | 1.89 | 0.14 GiB (+0.27 peak) |
| | 2,048 | 93.6% | 0.897 | 6.38 | 0.52 GiB (+1.03 peak) |
| | 4,096 | 97.9% | 3.45 | 24.6 | 2.0 GiB (16 streams only) |
| Dense ("item", gamma 0.6, theta 0.5), fp64 | 1,024 | 96.1% | 1.95 | 13.9 | 0.27 GiB |
| Dense, fp32 symmetrised | 1,024 / 2,048 | 33% / 38% (diverged: weight norm inf) | — | — | — |
| Learned per-write weight (World-T3's w) trained through the update, fp32 | 1,024 | — | 0.58 (forward + backward, 16 streams, 32-step chunk) | 4.1 | 0.50 GiB peak |

**Precision:**
- Plain fp32 covariance-form least squares breaks down over long episodes: a singular solve at 1,024 and an infinite
  weight norm at 2,048 (`logs/first_attempt`). The lab's code runs this update in float64 by default.
- Symmetrising the inverse-correlation state after each update (same math) matched fp64 exactly on the 32 longest DEV
  episodes, with recall 0.6907 in both, and runs 7x faster. It rescues the sparse setting, not the dense one.

**Changed content:** 14 changed cells among the revisits, all recalled with the old block, as an unweighted
least-squares write must. Far too few to weigh the write weight's value on this corpus.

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
