# S1 replay speed (12-16)

**Question (the user, 12-16).** S1 on AP1 world 1 took 4,553 s, 3,317 s of it in the replay. Why so long, and can
it be optimized as AP1's training was? Profile once S1 finishes, then optimize.

## Profile ([profile_replay.py](profile_replay.py), `run/`)

Setup: the canonical replay on the first 128 DEV episodes of `ckpt_10`, at the full run's density of tests per frame,
with tests and fork roots restricted to t < 300.

**More lanes alone barely help:**

| Lanes | Steps | Wall | s/step | s/test | Peak GPU |
|---:|---:|---:|---:|---:|---:|
| 32 (canonical) | 909 | 306 s | 0.337 | 0.118 | 1.6 GB |
| 64 | 512 | 264 s | 0.515 | 0.102 | 2.9 GB |
| 128 | | out of memory (5.68 GB GPU) | | | |

**cProfile of one 32-lane group** (300 steps, 970 tests, 17 forks; 214 s):

| Function | Seconds |
|---|---:|
| `draw` (sampler plus controls) | 106 |
| `branch`, the six-command forks (2.4 s each) | 40 |
| `PlaceStream.read` | 43 |
| of which `route` (15 s of it its own Python) | 38 |
| `context_pass` | 14 |

`linear` is called 526 k times at 37 us each.

**Reading.**
- The replay is bound by dispatch and serialized syncs. One core sat at 99% and the GPU at about 35% during S1.
- `route` loops over lanes in Python. In each lane it masks, calls `nonzero`, `unique`, `len` and `.any()`, each a
  device-to-host sync, so its cost grows with lanes and with the sightings seen so far.
- That is why 64 lanes buy only 14% per test.

## Optimization 1: the streaming route ([fast_route.py](fast_route.py))

What changes, for L = 1 (the replay's `PlaceStream.read`):
- The bookkeeping (unique poses, first sighting, old, recent and supported) runs for all lanes at once, with one
  sync for the per-lane counts.
- Every floating-point score keeps the canonical per-lane expressions, on tensors of the canonical shapes.
- Selection runs on lane-padded tensors, with -inf padding at the end, so `max` and its first-index ties are unchanged.
- Training chunks (L > 1) keep the canonical route.

**Parity** ([parity.py](parity.py), [run/parity.json](run/parity.json)), on the first 64 DEV episodes, 32 lanes and
1,315 tests:
- all 953 route calls give identical support and aligned reads (asserted call by call);
- the replay's outputs are **bit-identical**: generated frames, the three control arms and the forks.

**Speed**, on the same 128 episodes as the profile:

| | Wall | s/test | vs canonical 32 lanes |
|---|---:|---:|---:|
| Canonical, 32 lanes | 306 s | 0.118 | |
| Streaming route, 32 lanes (bit-identical S1) | 238 s | 0.092 | −22% |
| Streaming route, 64 lanes | 190 s | 0.074 | −38% |

Caveats on these numbers:
- With 64 lanes the per-step RNG keys group differently (seeds depend on the group index), so results are
  statistically, not bitwise, equal to today's S1.
- The slice stops at t = 300, which underweights late frames. The canonical route's cost grows with the sightings
  seen, so the full-length saving should be at least this large.

## Not yet done (larger levers, in order)

1. **The sampler's dispatch (`draw`, about half the replay).** Remove the remaining per-step syncs (`scatter`'s
   `.cpu()`, `bool(reset.any())`, small host-to-device tensors), then capture the denoiser passes in CUDA graphs at
   fixed batch buckets.
2. **The forks (14-19%).** Batch each root's six commands into one draw, with each command's noise reproduced by
   drawing at batch size 1 and tiling. All draws in a fork are `randn`, `rand` and one row-wise `multinomial`, so this
   can be made exact in the random numbers. Batched kernels round differently from batch-1 kernels, so the outputs
   would be equal statistically, not bitwise.
3. **Promotion.** The streaming route is a bit-identical change. Moving it into `saccade/model.py` (or `PlaceStream`)
   needs review. Running S1 with 64 lanes changes its draws, which makes it a new evaluation version with a new digest.
