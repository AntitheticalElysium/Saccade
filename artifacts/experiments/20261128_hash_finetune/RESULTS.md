# Vector-HaSH, fine-tuned into P1.5: results (11-29)

**The setup:**
- **The memory:** Vector-HaSH, one per stream, fine-tuned into P1.5 for 3,000 updates of the full P1 objective, with
  the optimizer continued.
  - The memory itself is never trained: a fixed scaffold of 2,048 units, online pseudoinverse learning.
  - Its address is the frozen learned location code.
  - It stores each world cell's clean coarse latent (16 channels) and writes every world cell every frame, as HaSH
    does. The budget replay chose this (`PLAN.md`).
  - It reaches the denoiser through the T3 run's per-layer gated injection.
- Plan, adaptations and checks: `PLAN.md`. Training ran 03:19-09:15 at 7.10 s per update, with a 3.66 GiB peak.
- **The readings** use the same panel, requests, levels and noise as the T3 run (`../20261128_t3_finetune/RESULTS.md`):
  34 DEV episodes, 2,080 requests, 2,769 archived cells (1,207 at an exact written pose, 1,562 unseen).
- **Every number** is the paired change in ramp-weighted denoising error, with a 95% bootstrap interval over episodes.
  Negative is better.

## What the memory does at update 3,000

| Cells (count) | Memory vs emptied memory (same weights) | vs foreign memory | vs P1.5 | Supplied evidence vs the memory's read |
|---|---:|---:|---:|---:|
| Archived, exact written pose (1,207) | −4.1% [−5.2, −3.3] | −5.0% [−7.1, −3.2] | −3.3% [−5.4, −1.8] | −0.7% [−1.2, −0.1] |
| Archived, unseen pose (1,562) | **−3.4%** [−4.4, −2.7] | −4.3% [−5.8, −3.1] | −3.1% [−4.7, −1.8] | −1.2% [−1.6, −0.8] |
| Archived, all (2,769) | −3.7% [−4.6, −3.1] | −4.6% [−5.9, −3.5] | −3.1% [−4.7, −2.1] | −1.0% [−1.3, −0.6] |
| Archived after a change, change admitted (191 of 191) | −0.4% [−0.8, +0.0] | −4.2% | −2.5% | −1.3% |
| Recent returns (854) | −3.6% [−4.6, −2.7] | −5.7% | −3.7% | −0.0% |
| Previous view, still / moved | −0.6% / −0.4% | −5.0% / −3.2% | +0.9% / +1.9% | 0.0% |
| New cells (3,742) | **+3.0%** [+1.3, +4.9] | +0.3% [−1.5, +2.2] | +3.3% [+1.1, +5.7] | −0.0% |
| HUD / glimpse / lighting | −0.0% / −0.5% / −0.6% | | −0.4% / −0.6% / −6.4% | |
| **Full loss** | −0.55% [−0.78, −0.32] | −3.9% [−6.5, −2.1] | **+0.54%** [+0.15, +0.94] | −0.09% |

## Across the checkpoints (memory vs emptied memory)

| Update | Archived, exact | Archived, unseen | New cells | Full loss | Full loss vs P1.5 |
|---:|---:|---:|---:|---:|---:|
| 500 | −2.2% | −1.8% | +1.0% | −0.35% | +2.1% |
| 1,000 | −3.0% | −2.5% | +1.7% | −0.40% | +0.47% |
| 2,000 | −3.8% | −3.4% | +2.5% | −0.53% | +0.77% |
| 3,000 | −4.1% | −3.4% | +3.0% | −0.55% | +0.54% |

## What it says

1. **HaSH serves unseen poses as well as written ones, but weakly.**
   - Its read is per world cell, so the archived gain is the same at an exact written pose and at an unseen one
     (−4.1%, −3.4%), and its content is what helps (against the foreign memory, −4.6%).
   - The size is a tenth of World-T3's at written poses (−37%). It was still growing slowly at 3,000.
2. **The limit is uptake, not recall.**
   - Supplying each archived cell's coarse latent from its latest sighting gains only 1% more than HaSH's own read. So
     its recall is close to what was last seen.
   - Yet the denoiser uses that evidence weakly: a few percent, where T3's supplied evidence (hidden-state slots in
     each bank's learned basis) is worth 34% at unseen poses.
   - Several differences could cause this, and this run does not separate them:
     - the value: a fixed coarse latent against T3's learned per-layer projection of hidden states;
     - staleness: a cell's latent at its last sighting also carries that moment's lighting;
     - how hard the read-in is pushed: the injection's gradient norm stayed 0.001-0.01, against T3's 0.01-0.14.
3. **It does not track changes.** After a written change it is no better than empty (−0.4%, not significant), though
   every change was admitted. With unit weights and every cell written, the old content keeps most of the weight (the
   replay's stale-copy effect).
4. **It hurts new cells,** as World-T3's memory does: +3.0% against the emptied memory, and no different from the
   foreign memory. The presence of a read at a never-seen place costs.
5. **The whole model is slightly worse than P1.5:** full loss +0.54% [+0.15, +0.94]. At update 500 it had drifted
   (lighting +31%, HUD +14%) and recovered by 3,000, but less fully than the T3 run.

## Training health

- **Gates:** opened to norms of about 0.32.
- **The injection's gradient norm** stayed 0.001-0.01, against the backbone's 2.7-11.
- **The memory's coarse recall error** during training was 5.4-9.6 per cell, against 13.3 for a zero recall (replay).
- **No failures.**

## Not established here

- **The benefit over ordinary fine-tuning:** no matched no-memory control was run. Here the full loss is worse than
  P1.5 anyway.
- **Generation:** this was teacher-forced only.
- **What limits uptake:** the run does not separate the value, staleness and the read-in's learning.
