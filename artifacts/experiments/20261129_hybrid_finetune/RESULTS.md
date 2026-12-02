# Shared place-addressed memory fine-tune: results at update 2,000

Written on 12-02 by Claude from Codex's saved outputs; the run and its analysis are Codex's.

## What happened

- **The run:** it started at 15:09 on 29 November and saved checkpoints at 500, 1,000 and 2,000.
- **The stop:** training stopped at update 2,300 (the last log entry), on the user's go-ahead. This freed the GPU so
  the 2,000 checkpoint could be scored straight away.
  - The checkpoints hold model weights only, so this exact continuation cannot be resumed.
  - The 3,000-update reading in `PLAN.md` was never made.
- **The scoring:** the update-2,000 checkpoint was scored on the T3 panel (2,080 requests, 34 DEV episodes) against T3's
  own update-2,000 checkpoint and against its own emptied memory.
- **Not committed:** the leftover scratch directory `run/t3-glexo2xu/` (37.8 MB of gaze cache from the interrupted
  run). It is not a result.

## Update 2,000

Every number is the paired change in denoising error, with a 95% episode-bootstrap interval. Negative is better.

| Cells | Hybrid vs T3 at 2,000 | Hybrid vs its own emptied memory |
|---|---:|---:|
| Archived, exact written pose | +44.4% [+34.7, +58.2] | −6.4% |
| Archived, unseen pose | **−6.6%** [−9.9, −3.7] | −5.9% |
| Archived, all | +9.8% [+5.7, +14.7] | −6.1% |
| Archived after a written change | +13.8% | −0.8% |
| Recent returns | +13.3% [+5.8, +24.2] | −5.4% |
| New cells | −2.0% [−4.5, +0.8] | +4.0% [+2.4, +5.7] |
| HUD / lighting | +2.8% / −3.4% | 0.0% / −0.4% |
| **Full loss** | **+1.26%** [+0.74, +1.80] | −0.68% |

Sources: [comparison](run/compare_update_2000.json) · [evaluation](run/eval_update_2000.json).

## What it says

- **What the hybrid gained:** transfer to unseen poses, a few percent better than T3 there.
- **What it lost:** most of T3's recall at written poses. It is 44% worse than T3 there.
- **Overall:** it is worse than T3 (+1.26% full loss).
- **Why:** [`../20261129_hybrid_diagnosis/RESULTS.md`](../20261129_hybrid_diagnosis/RESULTS.md) localizes the gap.
  - Numerics, unit write weights and dropping non-world slots are ruled out as its main source.
  - Turning the read up or down trades recall against first sightings, so it does not recover the gap.
- **Where the line went next:** T3 with an aligned read through the learned place code (`20261129_t3_associative_read`
  onward). That is the direction now chosen.
