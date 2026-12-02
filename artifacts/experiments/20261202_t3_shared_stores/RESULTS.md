# Shared-store experiment

## Matched timing pilot

All arms start from the original P1.5 checkpoint and enable the
same support rule and eight reader sites. Each arm runs six actual
training updates at its native microbatch setting. The table
averages the last five and excludes route compilation. Every
pilot has the expected solve count and finite, nonzero gradients
at all eight readers. The first-update objective is bit-for-bit
equal across all three FP64 store counts at both shapes.

| Configuration | 64 steps | 256 steps | Memory carry |
|---|---:|---:|---:|
| 8 stores, FP64 | 3.023 s | 11.799 s | 296.26 MiB |
| 4 stores, FP64 | 2.786 s | 10.595 s | 148.13 MiB |
| 2 stores, FP64 | 2.654 s | 10.275 s | 74.07 MiB |
| 4 stores, FP32 value solve | 2.759 s | 10.311 s | 148.13 MiB |

At 3,000 short updates, the incremental projected savings are
11.9 min for eight to four stores, 6.6 min for four to two, and
1.35 min for FP32 value solving with four stores. Weighted by
the 12,500 short and 3,125 long updates of P1, these savings
project to 1.87 h, 0.74 h and 0.34 h respectively. Projections
assume measured short-run timing persists. The separate FP32
pilot keeps covariance, innovation factorization and key solve
in FP64. The quality run uses FP64 throughout the solve.

At 64 steps the eight-to-four saving breaks down into about
76 ms in the forward excluding output carry, 114 ms in backward,
and 46 ms in carry copies. At 256 steps those intervals fall by
446, 704, and 46 ms respectively. The bank forward sub-interval
nearly halves at both shapes. The larger long-chunk gain mainly
comes from the forward and backward, while carry has nearly the
same absolute cost at both shapes.

[Measured pilot](pilot.json)

## Four-store launch

The causal smoke evaluated four solves and eight distinct readers.
Changing future observations left earlier predicted outputs and
all reads before the write delay bit-equal. The high-signal and
noisy evaluators each scored 208 requests, and the self-fed smoke
completed six eight-step starts with finite outputs. The capped
service `saccade-t3-four-stores-1202.service` reached update 10
at 18:19 AEDT with 2.81 s for that update and 3.45 GiB peak CUDA
allocation. Full paired evaluations follow the final save.

[Causality check](run/causal.json) · [Live training](run/main/train_log.json)

## Four stores after 3,000 updates

Written on 12-02 by Claude from Codex's saved outputs ([comparison](comparison.json), [dream](dream.json),
[timing](run/main/timing.json)); the run and its evaluators are Codex's.

**Training:**
- 3,000 updates from P1.5 finished at 20:51, about 2 h 33 min including 10 min 51 s of route compilation. The eight-store
  matched run took 2 h 36 min.
- Warm updates averaged 2.83 s, against 2.92 s for eight stores. Peak CUDA allocation was 3.46 GiB, against 3.82 GiB.
- The final gate norms are 0.29–0.69 across the eight readers.

**Evaluation:** the full paired queue completed at 21:05.

**The reference (eight stores):**
- At 3,000 it is the supported-read replay of the matched eight-store checkpoint
  (`../20261201_t3_supported_read/run/eval_clean.npz`).
- At 500, 1,000 and 2,000 it is the matched eight-store checkpoint at the same update, with the support rule applied at
  evaluation.
- That reference never trained with the support rule. The four-store arm trained with it from the start.

Every number is the paired change in denoising error, with a 95% episode-bootstrap interval. Negative is better.

| High-signal writes, update 3,000 | Four vs eight stores | Four vs own empty | Eight vs own empty |
|---|---:|---:|---:|
| Archived, exact written pose | −20.1% [−25.0, −15.3] | −63.0% | −53.7% |
| Archived, unseen pose | −19.2% [−24.3, −13.3] | −57.4% | −47.3% |
| Archived, all | **−19.5%** [−23.1, −15.1] | −59.8% | −50.0% |
| Recent returns | −8.6% [−13.5, −4.5] | −38.5% | −33.5% |
| New cells | +0.24% [−0.75, +1.30] | −0.0% [−0.8, +0.8] | +0.1% |
| Previous view, camera moved | +0.30% [+0.06, +0.54] | −2.1% | −1.8% |
| Glimpse | +0.17% [−0.40, +0.62] | −3.9% | −3.4% |
| HUD | **+1.34%** [+0.20, +2.45] | +0.3% | −0.0% |
| Lighting | **+5.93%** [+4.24, +7.69] | −11.6% | −5.9% |
| **Full loss** | **−0.99%** [−1.43, −0.50] | −8.0% | −6.8% |

| Four vs eight stores, by checkpoint | 500 | 1,000 | 2,000 | 3,000 |
|---|---:|---:|---:|---:|
| Full | −1.90% | −1.42% | −0.85% | −0.99% |
| Archived | −20.8% | −20.7% | −20.6% | −19.5% |
| New | +0.10% | +0.05% | −0.02% | +0.24% |
| HUD | −1.94% | −0.77% | −4.50% | +1.34% |
| Lighting | −7.10% | +5.20% | +10.38% | +5.93% |

**Training-law noisy writes at 3,000:**
- Four vs eight stores: full −1.48% [−1.97, −0.96], archived −22.2%, new +0.18% (not significant), HUD +1.15%
  [+0.08, +2.18], lighting +4.45%.
- Four vs own empty: archived −54.3%, full −7.3%.

**Controlled self-fed replay:** the same 16 archive-enriched starts and eight generated frames as before, with
recorded motion, commands and fixation.
- Against its own empty memory, four stores cut archived loss 80.6% [−91.1, −59.6] and full loss 32.5%
  [−57.2, −14.2].
- Against the eight-store supported reference, the intervals are too wide to conclude anything: full +34.9%
  [−28.3, +192.3], archived −13.8% [−65.7, +89.6], new −1.8% [−16.0, +12.5].

**What this establishes:**
- **Quality at matched training length:** four shared stores with eight readers, trained with the support rule from
  the start, lose nothing against eight stores with support added after training.
  - Archived recall is about 20% better at every checkpoint.
  - The first-sighting penalty stays gone (new cells against own empty: −0.0%).
  - Full loss is 1% better.
- **Cost:** about 1.9 h saved over P1 (the pilot), with less carry and a lower peak.

**What it does not establish:**
- **Why it is better.** The arms differ in two ways: the number of stores, and training with the support rule. The
  separating control named in `PLAN.md` is not yet run: eight stores trained from P1.5 with the support rule.
- **Two regressions with unknown cause:**
  - HUD (+1.3%) and lighting (+5.9%). Lighting moves by 5–10% between checkpoints in both directions.
  - These could come from sharing payloads across consumers, or from checkpoint noise in a small loss group.
- **Dream quality against eight stores.**
