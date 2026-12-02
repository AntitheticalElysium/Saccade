# Geometric prefilters for aligned T3 retrieval

Compared on the same frozen T3 weights, past observations and noise.
Quality uses 2,080 requests from 34 DEV episodes. Timings below use
all 10,240 newly observed stream-frames, including index build and
transfers. Add 0.00273 ms/frame for the separately timed pose log.

| Routing | Search ms/frame | Bank read and gather ms/frame | Full vs staged | Unwritten-pose archives vs staged |
|---|---:|---:|---:|---:|
| Staged exhaustive phase score | 0.1384 | 0.0266 | Reference | Reference |
| Decoded view-centre tree and same phase score | 0.1327 | 0.0265 | −0.006% [−0.034, +0.008] | −0.001% [−0.003, 0.000] |
| Decoded cell-address tree and same phase score | 0.2788 | 0.0257 | +0.104% [+0.011, +0.219] | +0.195% [−0.014, +0.507] |

The view tree removes only about 4% of search time, or 2.5 minutes
when projected to 25.6M frames. It retains correct donors for all
2,769 labelled archive cells, with 35,717 total replacements versus
35,812 for staged alignment. The cell tree reduces each query to
13.7 phase candidates on average, yet CPU tree construction, neighbor
lists and rescoring cost more than the batched exhaustive path. It
also supplies all 2,769 archive cells, but reduces total replacements
to 17,701. The raw output includes a duplicate `only_memo` arm from
the parent class. It reuses the warmed staged cache and is excluded
from all method and timing comparisons. That duplicate is removed
from the runner for future runs.

The indexed routes use the learned camera footprint and the learned
phase similarity. Simulator labels only score returned donors. A
decoded-space range query can omit phase aliases and change ties.
This panel uses recorded motion. It does not establish behavior
under inferred motion or drift. The staged score remains the verified
reference and the tree's current savings are small.

[Paired losses and timing](results.json)
