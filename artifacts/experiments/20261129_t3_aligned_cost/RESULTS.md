# T3 with a cheaper aligned read

## What the alignment itself costs

Frozen T3 update 3,000, the same 2,080 requests over 34 DEV episodes.
Both alignment arms read the same current fast weights and use the
same clean context. Scores use the learned place code, written-pose
eligibility and local competition. The optimized per-donor read
computes one vector per donor pose and target time, and gathers its
selected slots. It adds no extra denoiser pass per donor.

The first version caches the best slot and score per view pair.
At the scored requests it costs 0.559 ms per request, versus 1.644 ms
for the reference route plus selected-row reads. At all 10,240 new
frames of the measured chunks it costs 0.219 ms per stream-frame,
about 1.56 h if projected over 25.6M frames at this shape.

The pair-wise calculation changes floating-point ties against the local
pool. It selects 17,702 routes, 17,700 of which are identical to
one of the reference's 35,812 selections. The unwritten-pose gain is −31.58%
vs native T3, compared with −31.71% for the reference. Full loss
differs by +0.108% [0.015, 0.221] vs the reference alignment. This arm
demonstrates lower cost and nearly all of the gain. It is not the
decision-preserving result.

Whole-pool memoization preserves all **35,812** selections by keeping
the matrix dimensions and ordering used by the original archive and
local scorers. With the original sparse bank read, **all 24 loss
arrays are bit-identical** to the reference alignment. The stock
memoizer plus grouped bank read takes 0.442 ms per stream-frame
over all new frames. In that arm, full loss differs by −0.002%
and unwritten-pose loss by −0.011% vs the original alignment.

## What training pays even with a cheap reader

Current matched 256-step profile with 16 streams across the native
microbatches, averaged over five warm updates.

| Update path | Seconds per update | Clean context | Bank forward inside clean context |
|---|---:|---:|---:|
| P1.5 with memory off | 8.90 | — | — |
| T3 with old context state released | 12.80 | 2.30 | 0.63 |
| T3 with compact carry and clean tail removed | 12.58 | 2.20 | 0.63 |

The unmodified portion of the extra context forward outside the
bank costs about 1.66 s of the 3.90 s baseline overhead. The compact
path preserves the context-role inputs to the eight value projections.
It saves pending hidden states in BF16, the operand precision of the
autocast value projection, copies new carry into the existing pinned
destination, and drops the final block's unused post-capture work.
The compact 256-step measurement saves 0.22 s/update, or 0.19 h on
that half of the original schedule.

| Update path | 64-step update | 256-step update | Projected overhead over memory-off P1 |
|---|---:|---:|---:|
| Memory off | 2.447 s | 8.896 s | — |
| T3 with released context state | 3.461 s | 12.796 s | +6.90 h |
| T3 with compact carry and clean tail removed | 3.362 s | 12.581 s | +6.37 h |

Total estimated savings are 0.53 h. The compact T3's clean denoiser
context work outside the bank still accounts for 2.87 h of the
projection. The eight banks' forward work is about 1.08 h before
adding the alignment route or the other training overhead.

The same-input frozen check exercises six real context passes with
identical context noise, including four nonzero carried prefixes.
The bank reads, projected writes and carried state are bit-identical
between native and compact context. This tests the computation
reduction directly. The short training profiles measure cost,
rather than serve as a new long-run optimization comparison.

An initial training benchmark tripped the historical import-time
argument parser. After the runner isolated its arguments, the two
initial 64-step T3 attempts hit a CUDA allocation failure during
backward. Releasing the unused original context carry and evaluator
metadata before the noisy pass allowed the matched 256-step profiles
to finish under the cap.

## Staged phase search and grouped bank reads

Memoizing the complete ordered candidate pools and staging their
transfers preserves the 35,812 selections on the paired scoring
panel. Keeping the original bank read gives bit-equal values for all
24 saved loss arrays. Grouping reads by requested pose changes the
full loss by −0.002% [−0.008, +0.002] versus the original aligned
reader. The grouped read retains the effect on shifted revisits.

| Loss slice | Native T3 vs empty | Staged alignment vs empty | Staged vs native |
|---|---:|---:|---:|
| Archived at exact written poses | −37.11% | −37.13% | −0.03% |
| Archived at unwritten poses | +0.36% | −31.51% | −31.76% [−36.22, −28.16] |
| All archived | −15.45% | −33.88% | — |
| New cells | +4.09% | +4.03% | −0.06% [−0.31, +0.18] |
| Full | −2.29% | −4.22% | −1.98% [−2.41, −1.57] |

On 10,240 stream-frames, recording the pose history costs 0.00273
ms/frame, routing 0.16011 ms/frame, and grouped reads and gathering
0.02631 ms/frame. Together this projects to 1.35 h per 25.6M
frames on the measured replay shape. The original bank read with
bit-equal results takes 0.21699 ms/frame instead of 0.02631 ms/frame.
These replay times exclude training through the aligned read.

[Paired replay](paired_staged_replay.json) · [History timing](history_timing.json)
