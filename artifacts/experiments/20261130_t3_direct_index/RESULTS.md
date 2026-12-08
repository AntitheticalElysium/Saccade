# Direct spatial addressing for aligned T3

The index follows the key/payload separation used in ASH
(https://arxiv.org/abs/2110.00511). For the bounded replay use a dense
address array, with NumPy scatter-min and gathers. Each occupied
address leads to a written pose and a screen slot. Eight native T3
banks keep all learned payloads. Geometry uses the learned pose and
camera code decoded at the motion sensor's declared resolution.

## First-donor result

Frozen T3 update 3,000. Same 2,080 requests in 34 DEV episodes as the
staged phase scorer, across 10,240 newly observed stream-frames.
2,769 ground-truth archived cells, all served by physically matching
donors. The direct reader injects 2,806 cells versus 35,812 with the
staged scorer. All of this count difference is outside the archived
slice. The direct index defers recently covered cells to local context;
the staged scorer compares floating-point phase scores there.

| Path | Index build | Route | Bank gather | Archive loss vs staged | Full loss vs staged |
|---|---:|---:|---:|---:|---:|
| Staged | — | 136.30 µs | 26.21 µs | — | — |
| Direct first-donor | 5.20 µs | 32.82 µs | 24.22 µs | +5.15% [2.34, 7.41] | +0.543% [0.307, 0.753] |

Timing is per new stream-frame, with the separate phase log excluded
from both. At 25.6M frames, the first-donor index and route project to
16.2 minutes, versus 58.2 minutes for the staged route. A dense table
needs at most 2,226 entries per stream in this sample. Better coverage
alone cannot fix the loss. First donor, source-slot affinity and
recent-cell suppression differ from the staged arm. The follow-up
keeps more source slots and restores phase-based ranking among them.

[First-donor results](results.json)

## Rank eligible slots inside each address

The table stores the first occurrence time per source slot, with
the slots ranked by their learned phase similarity to the query
slot at the matching address. A stable integer sort finds the prior
observation at every address to price recent-context availability.
This also avoids creating the previous eight-frame-by-cell footprint
comparison tensor at query time.

Building takes 8.33 µs and routing 4.74 µs per stream-frame, about
90% less time than staged scoring. Bank gathering adds 24.81 µs.
As in the first-donor run, all 2,769 archive requests have the right
physical donor address. Exact-pose loss recovers to −0.05%
[−0.11, +0.01] versus staged. Unwritten-pose archive loss remains
+2.63% [+1.31, +3.89], all archive loss +1.56% [+0.76, +2.31], and
full loss +0.318% [+0.184, +0.456]. The cost target improves before
the frozen dynamic route reaches the staged reader's quality.

[Phase-ranked address results](ranked.json)

## Compile the exact training route

For recorded motion and frozen geometry, reuse the existing
staged scorer offline. Store its donor time and screen slot by
episode, target time and target slot, and retain the exact donor
phase. Compared SciPy compressed sparse rows with dense arrays.
Both reproduce all **173,300** routes across **10,240** stream-frames
exactly, including the phase bytes and both screen slots. The timing
includes building a GPU packet from the resident table. It excludes
disk I/O and the downstream bank read, which remains live.

| Layout | Runtime routing per stream-frame | Resident plan on this replay | P1 routing projection |
|---|---:|---:|---:|
| Live staged phase score | 141.22 µs | — | 60.3 min |
| Compiled CSR | 5.93 µs | 2.61 MB | 2.53 min |
| Compiled dense | 5.19 µs | 4.41 MB | 2.22 min |

The one-time compile costs 160.55 µs per stream-frame including
packing. At 2.56M distinct frames this is about 6.85 minutes, with
about 0.65 GB of CSR plans at the example density. CSR gives up about
19 seconds over a P1 pass compared with dense and uses 41% less
space. At the measured 26.21 µs per frame, bank reads and gathering
project to another 11.18 minutes. This validates the exact routing
plan on the sample. End-to-end training attachment and disk-backed
performance are still open. Changing location parameters, motion,
admitted writes or episode start changes route availability.

[Exact plan replay and timing](precomputed.json)
