# Checks before world 1

**Scope.** The 25 December weights supply stress and speed controls only. The actual world initializes afresh. There are no policy parameters, expert calls, fixed action labels to imitate, motor credit or counterfactual demonstrations in the new trainer. The AP1 action input and movement prediction remain. The gaze schedule and thresholds are the original ones.

## Order of events

The new write leaves the incoming command with the sensed movement. At t+1 the command that was actually given after the observation at t is available as the incoming action. Bind that to row t with its effect. All three outgoing fields are withheld from a consumer at t. Testing 192 rows produced 188 settled rows and four unavailable rows, including a block seam that coincides with the start of a new life and another seam that continues. The whole-sequence reference and split writer agreed exactly on availability and every legal field. A pending statistics update affected none of the incoming buffers and changed the expected mean only when published.

To challenge the implementation with nonzero gates, load the compatible parameters of the trained pilot into a diagnostic copy. The expanded moment input and its new field’s statistics and projection have no such weights. Perturb commands, rewards and pixels in the later part of real streams. Both earlier beliefs and earlier model outputs have **maximum change zero** at 64 and 256. The future outputs change by relative norms of 0.745 and 0.861. The fused arithmetic versus direct implementation differs in the full output by 0.137% and 0.191%, in gradient norm of the difference relative to the reference by 0.117% and 1.285%, and by 0.0000095 and 0.000053 absolute loss. Both conditions use the same 64-step access interval. The first direct test accidentally used an uncheckpointed graph and failed the larger memory case. Enabling the trainer’s actual activation checkpointing fixed it. [Program](check.py) · [Results](checks.json)

## Rehearsal

The short real-trainer fixture reaches two saves through four 64-step updates and one long update. The gate is bypassed **only inside this fixture** to force the more costly acquisition path. The reference and restored configurations all include the new fields, deferred statistics, long credit and 64-step admission. The monitor uses 16 windows per corpus for this rehearsal. In a separate process after reloading, all ten groups of state match exactly. After the next update the largest relative difference in the tracked losses or gradient norm versus an independently started training was 0.000363%. Those are distinct checks. The separately trained eye probability traces were not bit-identical. [Raw comparisons](resume_refresh.json)

## Timing and footprint

The stress run deliberately kept the expensive activation conditions on, including one 16-site packet **every** update, active looks after an accelerated initial fit, all memory fields and shortcut bootstrapping. The short and long timings are 1.745 s per 1,024 observations and 8.116 s per 4,096 respectively. Maximum allocation 3.71 GiB. Multiplying these by the actual counts of 12,500 short and 3,125 long updates gives 13.10 h before releases, cold starts and monitoring. The real schedule skips many early packets, starts with uniform looks and waits until update 5,000 for the shortcut teacher. It is essential to monitor throughput with longer histories. This estimate is not a guarantee.

[Short pressure test](price_64_refresh.json) · [Long pressure test](price_256_refresh.json) · [Disk envelope](storage.json). Full restart state at latest plus evaluation-only snapshots and a final shared file put the estimated simultaneous peak at 2,883,490,792 bytes against 3,762,376,704 bytes free when checked.

## Numerical changes versus ordinary training drift

The optimized operators were also tested by training from the same 5,000-update historical parent, twice on the unchanged implementation and once on the faster implementation. No motor or expert in any update. Ordinary training inputs retained, all three continued the eye at its natural 80% mixture, and independent learned trajectories could result in different looks. This test isolates the numerical implementation before changing field semantics. It does not test the corrected world from scratch. The stage-specific field and causality checks above do that on short streams.

There were 32 complete updates per branch. After the first eight, the nominal rates were 2.078 and 2.085 seconds on the reference and 1.694 seconds on the candidate, 18.4% faster by elapsed time against the first. Peak allocation moved from 3.89 to 3.67 GiB. The action and random tapes matched. On 24 held-out worlds the common reader gave the following squared color errors.

| Cases | Reference | Repeat reference | Optimized |
|---|---:|---:|---:|
| Visible | 0.0007441 | 0.0007851 | 0.0007655 |
| Same-life hidden | 0.0009335 | 0.0009800 | 0.0009601 |
| Previous life | 0.0030342 | 0.0030743 | 0.0030364 |
| Revised | 0.0025559 | 0.0025883 | 0.0025667 |
| All returns | 0.0020230 | 0.0020652 | 0.0020373 |

The one percent engineering warning fired on visible and same-life hidden cases (+2.88%, +2.85% relative to the first replay), including on an unchanged repeat (+5.51%, +4.98%). Pooled return error changed by +0.71% and the repeat by +2.09%. The optimized result lies between the two unchanged runs on all these panels. This is not a one percent equivalence result. Across these cases, differences against the two-reference average were under 0.6%. The actual old-memory choice counts of the external motor probe were unchanged against the first replay and within half a point overall. The latter is an external transfer test, never a training input.

The pretraining comparison shows no consistent disadvantage large enough here to justify keeping the slower path. Measure the whole trained agent before adopting the recipe. [Updates](../20261226_query_speed/learning_craftax.json) · [Evaluation](../20261226_query_speed/learning_craftax_quality.json)

I repeated the restart test recording the gaze fields separately and exercised the original six-draw qualification routine on a small test panel. On 8,192 observations the episode, timestamp and chosen fixation were identical. The probability of that fixation differed on 4,049 entries by at most 0.00000417. Exact state restoration does not imply deterministic floating-point training. [Trace comparison](resume_trace.json) · [Qualification fixture, not evidence for serving a real eye](qualification_fixture.json)
