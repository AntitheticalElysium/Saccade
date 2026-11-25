# The place memory, simplified: results (2026-11-25)

Plan: `PLAN.md` (commit 7231a3a7). Code: `place.py`, `world.py`, `config.yaml`.

## Stage A and its gates (commit 2d88ecc1; `stage_a.log`, `gates.json`)

Stage A took 86 s; the gates 9 s. **All three gates pass.**

| Gate | Bar | Result |
|---|---|---|
| 1. The code's consistency (loop, order, composition, decoding) | exact up to float error | max errors 0, 3.8e-6, 4.8e-7, 2.4e-7 |
| 2. Coverage with the sense (14,041 revisit cells) | ≥ 0.95 | **0.957**, 23.6 of 25 slots occupied |
| 3. Motion on the DEV panel's real inputs, sampled: moves / blocked / 16-step position | ≥ 0.964 / 0.965 / 0.85 | **0.976 / 0.978 / 0.864** |

- **The code's spacing is 0.989 cells, so WIDTH is 0.495.** The calibration sees the 62 world cells it expects, with
  offsets exact up to a constant.
- **The motion model.**
  - Every restart learned the five moves as its prototypes, `(±1, 0)`, `(0, ±1)`, `(0, 0)`, with residual scale 0, so
    the codebook size of 16 merged to Classic's five outcomes without the old tightness rule.
  - The 16-step selection chose seed 2.

    | Seed | 16-step position within tolerance | Blocked steps right | Within-tolerance log-likelihood |
    |---|---:|---:|---:|
    | 0 | 0.865 | 0.947 | −0.020 |
    | 1 | 0.793 | 0.880 | −0.041 |
    | 2 | **0.872** | **0.972** | −0.020 |

    It is also the likelihood's best, by 0.0004.
- **The view key with soft targets.** Its top-ranked earlier view shares 54.2 world cells with the query, against 57.3
  for the best available, out of 62.

## Optimisation, part 1: the read as a pure function (`optimise_check.py`, `optimise_check.json`)

- **The setup.** 16 panel episodes of 400 frames with the sense. Features compared at every 25th frame; timings are ms
  per batched step of the whole memory (move, recall, remember).
- **The refactor is exact.** `read_core` is now a module-level pure function taking its tensors, and the frame count
  comes from the host. Against the gated version (2d88ecc1), the maximum feature difference is **0.0** and **100%** of
  candidates are identical.
- **Compilation (`torch.compile`, static shapes per bucket) is not equivalent, so the read stays eager.**
  - It was faster: 3.51 ms against 4.82 eager.
  - But only **83.3%** of candidates matched, with feature differences up to 23.
  - The first pass spent 74 s compiling the buckets.
  - Fused arithmetic changes the near-ties among similar codes, and the read ranks by those.

| ms per batched step (16 lanes) | Gated | Refactored, eager | Compiled |
|---|---:|---:|---:|
| Move, recall, remember | 4.64 | 4.82 | 3.51 |

**Where the time goes** (`prof_memory.py`, `prof_memory.json`; `prof_read_ops.py`):
- Move plus remember costs 0.97 ms wall and 0.24 ms on the GPU (70 kernels).
- With the read added, it is 5.34 ms wall and 3.10 ms on the GPU (335 kernels).
- The read's GPU time is spread thin: the 18 costliest operations total 2.35 ms. The largest:

  | Operation | ms per step |
  |---|---:|
  | sgemm | 0.36 |
  | elementwise add | 0.25 |
  | max-reduce | 0.20 |
  | 14 device-to-device copies | 0.17 |
- **So the read is launch- and latency-bound.** Each step does little arithmetic over 16 lanes.
