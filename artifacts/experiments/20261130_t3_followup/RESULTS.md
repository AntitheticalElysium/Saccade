# Fine-tune decision, bank sharing and carry checks

## The unseen-cell penalty and the next training comparison

The 128-update observation is a checkpoint-level diagnosis. On the
same integrated weights, swapping the compiled reader for the native
pose read moves new-cell loss by +0.007% [−0.343, +0.351]. Against the
equal-update continuation, the penalty grows +5.37% [3.92, 6.87] with
the memory enabled, while the corresponding empty controls differ by
−0.28% [−0.96, +0.29]. This diagnoses an active-memory cost at this
checkpoint. Its eventual size and cause across learning remain open.

| Checkpoint update | T3 new cells, own memory vs empty | HaSH new cells, own memory vs empty |
|---:|---:|---:|
| 500 | +4.42% | +1.03% |
| 1,000 | +4.96% | +1.69% |
| 2,000 | +5.67% | +2.50% |
| 3,000 | +4.09% | +2.95% |

The 2,000-update hybrid is +4.01% on the same comparison. All
values above use the raw paired 2,080-request files. The hybrid
planned 3,000 updates but stopped after the 2,000 evaluation (last
training log update 2,300). The longer native runs show that the
problem can persist. They cannot establish the integrated model's
training curve. For a matched comparison run the integrated model
from P1.5, with the original 3,000-update LR schedule and independent
eight-bank initialization, and read checkpoints at 500/1,000/2,000/3,000.
The current integrated runner loads an already-trained checkpoint and
holds all prepared route tuples before packing. A matched full run
needs the cold memory start and bounded compilation of CSR shards.
The observed 31 MB per 128 updates projects to roughly 0.73 GB of
packed traffic at 3,000 updates, before transient builder overhead.

[Integrated controls](../20261130_t3_integrated/RESULTS.md#high-signal-paired-dev) ·
[Original hybrid schedule](../20261129_hybrid_finetune/PLAN.md)

## What covariance sharing changes

Within a layer the carried inverse covariance is the inverse of
lambda I plus the sum of w times k k^T for the writes visible at
that point. Identical weighted key histories, reset rules and ridge
regularization admit one factorization for any number of separate
value outputs. Similar keys need not have the same scale relative
to the ridge, the same observation weights or the same read
coefficients after the solve. The common learned location code is
already shared; T3 learns a further key map and write weight per
layer. Tying geometry leaves the value and read-in at every layer,
while removing an entire bank removes that layer's contribution.

The hybrid kept eight value/read-in branches and used one shared
geometry with unit weights. It also changed the addressing from views
to direct world cells and learned the interface jointly from P1.5.
The matching numerical test established equivalence to that hybrid's
recurrence. Its recall deficit does not isolate covariance sharing
within aligned T3. The screen below is for that narrower question.

[World-T3 update](https://arxiv.org/html/2610.17434) ·
[Hybrid analysis](../20261129_hybrid_diagnosis/RESULTS.md)

### Effective coefficient screen

At both trained checkpoints, 126 requests from 33 DEV episodes
provide recorded pose histories and realized scalar write weights.
Compute the usual weighted ridge coefficients for native queries
and for a previously written view that supplied a target archive
cell. That donor is selected from labelled geometry for screening
only. It is not necessarily the live aligned reader's choice.
This calculates coefficients on historical payload residuals and
excludes the effect of changing the value and output projections.

The median centred Gram alignment across layer pairs is 0.694 at
original T3 and 0.693 at the integrated checkpoint. At the latter,
the means of the actual write weights range from 1.29 to 5.97 by
layer, although correlations between the eight streams of weights
are 0.78–0.98. Replacing another layer's keys alone moves the median
relative coefficient vector 3.8%, weights alone 6.2%, and both
12.2% before fitting groups. Large deviations concentrate in native
query poses outside the written support.

Select balanced groups and representative layers on even episode
IDs. The table scores the changed layers on 15 odd episodes. Rates
are median relative L2 changes in the historical write coefficients,
not percentages of denoising loss.

| Shared groups, integrated checkpoint | Native written pose | Historical donor | Native unwritten pose |
|---:|---:|---:|---:|
| 1 | 6.6% | 6.6% | 121.8% |
| 2 | 5.8% | 6.1% | 125.0% |
| 4 | 5.2% | 5.8% | 125.5% |

At four groups the absolute median L2 change is 1.61 at unwritten
poses and 0.032 at historical donors, so the unwritten test is not
driven by a tiny relative denominator. Its archive donor p90 is
21.7% relative L2. Original T3 shows the same pattern. A trained
grouped model could adapt. This frozen screen cannot justify a
quality-preserving replacement or establish the best group count.
All eight layer-specific value projections and output heads should
remain in the matched quality run.

[Native T3 screen](kernels_original.json) · [Integrated screen](kernels_integrated.json)

## Why resident carry did not help

Same-process host/device/host comparison, native 256-step integrated
shape, six updates per arm with five warm updates. Same initial
checkpoint and geometry schedule. The table shows CUDA-event wall
intervals for the phases. The host columns are averaged across the
two host repetitions, which took 11.286 and 11.365 s/update.

| Time per update | Pinned host | GPU-resident | GPU minus host |
|---|---:|---:|---:|
| Carry input and output copies | 96.5 ms | 5.0 ms | −91.5 ms |
| Loss forward excluding output copy | 3,976.6 ms | 4,086.1 ms | +109.5 ms |
| Backward | 6,903.0 ms | 6,981.7 ms | +78.7 ms |
| Route interval | 3.9 ms | 23.0 ms | +19.1 ms |
| Data and chooser | 312.0 ms | 312.7 ms | +0.7 ms |
| Bookkeeping, gradient checks and optimizer | 31.7 ms | 32.1 ms | +0.4 ms |
| Whole update | 11,325.1 ms | 11,442.1 ms | +117.0 ms |

GPU residency adds 296.26 MiB of peak allocation. Across five warm
updates it generates 13 allocation retries, 13 allocator-wide
stream syncs, 1,019 device allocations and 159 frees. The two host
arms generate zero retries or allocator-wide syncs, 35/34 device
allocations and zero device frees. The added live state pushes
this GPU into allocator pressure. Forward and backward absorb
most of the measured offset. The event clocks include exposed
host scheduling gaps. In particular, time spent on the host in
route lookup falls from about 49 ms to 24 ms when the carry
upload no longer precedes it, while the CUDA route interval rises.
The table does not imply that the route algorithm got slower or
that every additional compute millisecond was caused by retries.

Each carry direction moves about 296.25 MiB across all 16 streams.
The main pieces are 164 MiB in FP32 carried feature-to-value
weights, 68.25 MiB in BF16 pending hidden states and 64 MiB in
FP64 covariance. These are actual per-update byte counts derived
from the instrumented shapes, excluding small identifiers and
metadata. Accordingly four geometry groups would save 32 MiB per
direction in covariance, leaving the two larger payloads and
their transfer intact. Keep the pinned route on this GPU. Moving
the existing pinned output copy to its own CUDA stream after the
forward, with explicit lifetime and read-after-copy ordering,
has a 48 ms/update overlap ceiling. It is unmeasured.

[Host A](host_a.json) · [Device](device.json) · [Host B](host_b.json) ·
[CUDA pinned memory and overlap](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
