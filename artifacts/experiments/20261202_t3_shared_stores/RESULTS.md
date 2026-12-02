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

## Store-count controls: eight, four and two stores, all trained with the support rule (12-03)

**The runs:**
- All three arms: 3,000 updates from P1.5 under the same recipe, with the support rule from the first update; the same
  DEV panel and controlled dream.
- Eight and two stores ran 22:42–03:50 (`run.sh stores`); four stores is the arm above.
- Every comparison is paired: same requests, noise and episodes (`store_count.json`, `dissection.json`, `dissect.py`).
- Negative is better. Intervals are 95% episode-bootstrap.
- Written by Claude. The user asked for readings only; choices are for discussion.

**High-signal writes, update 3,000:**

| Cells | 4 vs 8 | 2 vs 8 | 2 vs 4 |
|---|---:|---:|---:|
| Full | +0.55% [+0.32, +0.80] | +0.47% [+0.23, +0.73] | −0.08% [−0.21, +0.06] |
| Archived | +3.60% [+2.13, +5.21] | +6.90% [+4.53, +9.62] | +3.18% [+1.74, +4.68] |
| Archived, exact pose | +5.47% [+2.84, +8.86] | +10.21% [+5.46, +15.80] | +4.49% [+1.48, +7.21] |
| Archived, unseen pose | +2.44% [+1.25, +3.71] | +4.84% [+2.83, +7.09] | +2.34% [+1.05, +3.85] |
| Recent returns | +1.62% [+0.10, +4.12] | +2.65% [+0.33, +6.59] | +1.02% [−0.39, +2.77] |
| New cells | −0.18% [−0.85, +0.39] | −0.36% [−0.74, +0.00] | −0.18% [−0.73, +0.43] |
| HUD | +0.72% [−0.75, +2.06] | +0.67% [−0.61, +1.86] | −0.05% [−0.79, +0.73] |
| Lighting | +2.25% [+0.83, +3.64] | −2.10% [−3.82, −0.43] | −4.25% [−5.93, −2.59] |

**Each against its own emptied memory, update 3,000:**

| Stores | Full | Archived | New cells |
|---:|---:|---:|---:|
| 8 | −8.36% | −61.26% | −0.13% (n.s.) |
| 4 | −8.02% | −59.79% | 0.00% (n.s.) |
| 2 | −7.82% | −58.40% | −0.12% (n.s.) |

**Across checkpoints:**

| Comparison | 500 | 1,000 | 2,000 | 3,000 |
|---|---:|---:|---:|---:|
| Archived, 4 vs 8 | +2.29% | +3.36% | +3.79% | +3.60% |
| Archived, 2 vs 8 | +9.46% | +8.30% | +7.22% | +6.90% |
| Full, 4 vs 8 | +0.20% | −0.06% (n.s.) | +0.86% | +0.55% |
| Full, 2 vs 8 | +0.69% | +0.41% | +0.63% | +0.47% |
| Lighting, 4 vs 8 | +7.24% | −0.03% | −5.50% | +2.25% |

**Training-law noisy writes, update 3,000:**
- 4 vs 8: full +0.50% [+0.27, +0.74], archived +2.87% [+1.38, +4.55].
- 2 vs 8: full +0.69% [+0.37, +1.03], archived +9.22% [+5.55, +13.36].

**Controlled dream (16 starts × 8 steps):**
- Against their own emptied memories: archived −79.9% (8), −80.6% (4), −78.0% (2).
- Between store counts the intervals are wide:
  - 4 vs 8: full −6.6% [−24.7, +6.6], archived −9.5% [−41.7, +21.3].
  - 2 vs 8: full +1.8% [−0.5, +7.7], archived +9.7% [+1.7, +39.1].
  - 2 vs 4: full +9.0% [−1.4, +35.2].

**Cost, the 3,000-update runs at 64 steps:**

| Stores | Warm seconds per update | Peak CUDA allocation | Carry per direction | Route compilation |
|---:|---:|---:|---:|---:|
| 8 | 2.891 | 3.83 GiB | 296.3 MiB | 623 s |
| 4 | 2.832 | 3.46 GiB | 148.1 MiB | 651 s |
| 2 | 2.505 | 3.30 GiB | 74.1 MiB | 606 s |

- The 8-to-4 difference here (0.059 s per update) is smaller than the 6-update pilot's (0.237 s at 64 steps).
- The 256-step shape was only measured in the pilot (8 → 4: −1.20 s, 4 → 2: −0.32 s).

**Training curves:**
- **Smoothed final G1:** 0.00133 in all three arms.
- **The memory's gradient norm** rises as stores are shared: 0.040 / 0.048 / 0.054 for 8 / 4 / 2, against a total of
  about 6.
- **Gates:** similar across arms, 0.25–0.78 by layer.
- **Learned write weight:** lower with two stores (mean 1.86 against 2.89 and 3.20).

**What the readings say, and their competing explanations:**
1. **The earlier four-store advantage came from training with the support rule.**
   - Against eight stores *trained* with the rule, four stores are worse on archived cells at every checkpoint (+2.3%
     to +3.8%) and on the full loss at 500, 2,000 and 3,000.
   - The −19.5% archived gain over the post-hoc eight-store reference is therefore the effect of training with
     support, not of sharing.
2. **Archived recall orders 8 < 4 < 2 at every checkpoint and under both write laws.**
   - Full loss puts four and two together, both about 0.5% above eight.
3. **Lighting changes sign across checkpoints** (+7.2%, 0.0%, −5.5%, +2.3% for 4 vs 8).
   - It reads as checkpoint-to-checkpoint variation in a small group, not a stable effect of the store count.
   - HUD differences at 3,000 are not significant.
4. **The first-sighting penalty is absent in all three arms:** new cells are within ±0.4% of their emptied memories.
5. **Not established here:**
   - the wall-time trade at the 256-step shape over a long run;
   - whether the differences survive to AP1's length;
   - dream-level differences between store counts, which the 16-start panel can't resolve.
