# One-pass T3 with compiled aligned reads

The exact staged search prepares a CSR plan for the recorded stream.
The bank still computes each payload with its current weights. Lookup
is keyed by stream occurrence and observation time. Each microbatch
checks that its episode, time and validity records match the compiled
schedule. For cold mid-episode starts the first available donor is the
first observation actually processed by T3. Prefix frames in later
chunks may use previously compiled routes. The solve and all causal
write weights remain within their original eight separate banks.

Both native update shapes completed their four-update smoke tests,
at 3.016 s/64 steps and 11.240 s/256 steps, with 3.80/3.79 GiB maximum
CUDA allocation. The 128-update integrated adaptation used 256 compiled
microbatches, 2,155,946 donor entries and a 31.20 MB resident plan.
Preparing the schedule took 22.91 s, outside training timing. The
integrated arm averaged 3.084 s/warm update and 3.80 GiB peak CUDA
allocation. There were CUDA allocator retry warnings during training.
The process continued and saved the requested final checkpoint.

The high-signal DEV replay uses the staged or compiled target read
on the same clean historical writer and native context prefix, as in
the previous benchmark. Compiled and live staged modes give bit-equal
loss arrays on all 2,080 matched requests. The self-fed probe exercises
the compiled read at every real-prefix and dream step, with separate
results below. This separates output parity of the lookup from the
effect of training with aligned reads on the value-writing hidden state.

[Integrated timing](run/integrated_64_128_host/timing.json) ·
[Integration plan](PLAN.md)

## High-signal paired DEV

The matched native-read training arm averaged 2.998 s/warm update.
Both arms take 128 updates from the same trained one-pass start and
are scored with exactly the same compiled aligned reader. The table
reports paired percent changes in denoising loss.

| Integrated versus | Full | All archived | Exact archived | Shifted archived | New cells |
|---|---:|---:|---:|---:|---:|
| Equal-update native-read training | −0.48% [−0.79, −0.14] | −9.53% [−11.66, −7.60] | −11.27% | −8.36% | +5.37% [+3.92, +6.87] |
| Its frozen one-pass starting point | +0.61% [+0.10, +1.05] | −11.71% | −13.69% | −10.36% | +6.50% |
| Original two-pass T3 with aligned read | +0.87% [+0.30, +1.45] | −16.19% | −17.68% | −15.19% | +9.77% |
| Integrated checkpoint with memories empty | −4.20% | −44.72% | −49.11% | −41.43% | +13.94% |

The new-cell difference survives reverting just the integrated
checkpoint's read to its native pose query. On the same weights,
compiled versus native pose reading changes new-cell loss by +0.007%
[−0.343, +0.351], alongside −44.44% on shifted archives. Relative to
the equal-update control, the empty integrated model's new-cell loss
is −0.28% [−0.96, +0.29]. This localizes the larger new-cell penalty
to active memory use on those weights. The compiled lookup itself
matches staged losses bit-for-bit. The penalty is still visible at
zero scoring signal. Archived recall clears the comparison with the
original aligned model, while full error and novel-cell behavior differ.

[High-signal paired losses](paired.json)

## Noisy-writer paired DEV

Same holds and scorer, with the ordinary shortcut corruption
law and the existing write weight times the physical signal ramp.
Integrated versus equal-update native training is −7.02%
[−9.05, −5.46] on archived cells, −6.19% [−8.48, −4.15] on shifted
archives, −0.72% [−0.97, −0.44] full, and +3.34% [+2.02, +4.69] on
new cells. Against its own empty memory, the integrated checkpoint
reduces archived loss 33.13% and full loss 3.60%. The new-cell
penalty is 7.17% [4.55, 9.80]. The observed archive/full benefit
against the matched training control holds under both write laws.

[Noisy-writer paired losses](paired_noisy.json)

## Controlled self-fed dreams

Sixteen starts with archived cells, 96 observed prefix frames and
eight generated frames per start. The same recorded commands,
camera pose and fixation sequence drive all checkpoints. Each
branch samples its own outcomes and advances Mamba, record, temporal
cache and T3 from its generated observation. Both arms share an
aligned real prefix. Empty memory disables the bank's episodic
read during the dream while retaining its learned prior. Losses
are conditional latent squared errors. Motion is held fixed and
the start sample is enriched for revisits. There are 302 archived
cells, including 135 at shifted poses, and 213 new cells.

| Comparison | Full | All archived | Shifted archived | New cells |
|---|---:|---:|---:|---:|
| Integrated vs its empty reads | −29.02% [−50.37, −7.55] | −69.60% [−82.04, −52.18] | −57.90% [−77.58, −34.49] | +10.99% [−54.06, +112.00] |
| Integrated vs equal-update native-read training | −2.56% [−10.84, +3.07] | −17.56% [−34.06, −4.15] | −13.56% [−38.38, +1.80] | +1.20% [−25.83, +16.38] |
| Integrated vs original T3 | +50.29% [−8.04, +176.18] | −11.39% [−38.67, +27.10] | +0.62% [−37.77, +55.32] | +38.88% [−14.01, +141.50] |

The same older aligned T3 cuts archived loss 60.13% and full loss
33.25% against empty memory. The integrated checkpoint improves
archived loss over the equal-update control. Its aggregate full
loss relative to the older model has a wide interval and a large
positive tail. The two largest excesses account for more than the
pooled excess. Both remain in the primary comparison. Episode 9
alone goes from 716.7 to 7,989.6 loss, also reaching 7,949.9 in the
equal-update native-read control. With episodic reads empty it goes
from 719.7 to 9,923.0. The outlier is therefore not specific to
compiled retrieval. Median per-episode full difference is −2.4%.

[Self-fed paired readout](dream.json)

Replay of the earlier one-pass starting checkpoint localizes when
the two large losses appeared. On episode 9 with active memory, its
loss is 575.1, below original T3's 716.7. It reaches about 8,000 only
after the additional 128 updates in either arm, and the empty reads
show the same timing. In episode 18, the earlier one-pass checkpoint
already scores 1,377.0 versus original T3's 498.7 with active
memory, and the later models score 1,615.9 and 2,108.1. All four
are close with empty reads (312–347). This shows both a failure
shared by the latest continuations and an earlier failure sensitive
to active memory. It does not identify which training change caused
either failure. The frozen one-pass start's pooled full change
versus original T3 is +7.24% [−1.65, +24.90].

[Earlier-checkpoint outlier audit](dream_audit.json)

## Captured bank systems

At each shape, compare four realized solves from the integrated graph,
with carry, episode changes and repeated learned keys. Compare
the same inputs and read derivative in every arm. All eight banks
and write decisions stay fixed. Tables use the mean of the four
case medians, milliseconds per one bank and one microbatch. CUDA
events measured forward and backward. The operation profiler did
not expose per-kernel device time on this host.

| Shape / method | Forward ms | Backward ms | Sum ms |
|---|---:|---:|---:|
| 64 / separate FP64 solves | 7.17 | 10.50 | 17.67 |
| 64 / packed FP64 RHS | 6.82 | 10.68 | 17.50 |
| 64 / FP32 value RHS | 5.40 | 7.24 | 12.64 |
| 256 / separate FP64 solves | 7.44 | 13.16 | 20.60 |
| 256 / packed FP64 RHS | 7.03 | 12.93 | 19.96 |
| 256 / FP32 value RHS | 4.97 | 8.07 | 13.04 |

Packing the right-hand sides produced identical reads, carry and
tested gradients. Its cost reduction projects to only 0.045 h over
P1 at the isolated event measurements. Casting the value triangular
solve alone to FP32 saves 28.5% and 36.7% of isolated solve time.
It leaves the FP64 Gram, Cholesky, key solve and covariance unchanged.
Max relative error was 2.61e-7 in readouts, 4.32e-7 in carried value
state, 8.27e-6 over key, value, weight, native query and prior
gradients, and zero for covariance. The isolated saving projects
to 0.70 h. The exact solve accounts for about 2.13 h of the P1
projection before counting projections and the aligned payload read.
This is a majority of the integrated memory's incremental time;
denoiser training still dominates total GPU time.

The captured writes use 22–43% as many distinct keys as writes per
microbatch. Exact repeated-key sufficient statistics are worth
investigating for shared geometry products. For causal per-frame
reads, grouping writes across time changes their relative presence
unless every prefix is preserved. It cannot be used as a shortcut
to share key covariance across layers or skip writes.

[64-step systems](bank_64.json) · [256-step systems](bank_256.json) ·
[Murray on Cholesky differentiation](https://arxiv.org/abs/1602.07527) ·
[Mixed-precision SPD solves](https://doi.org/10.1137/19M1298263) ·
[Exact repeated-design statistics](https://arxiv.org/abs/1611.05902)

The full frozen DEV replay keeps the integrated checkpoint and
the compiled read fixed and changes the value solve in the carried
writer. Compared to FP64, full loss changes −0.002% [−0.020, +0.016],
archived −0.007% [−0.049, +0.029], shifted archives +0.005%
[−0.048, +0.050], and new cells +0.017% [−0.018, +0.053]. These
intervals are much smaller than the model-level differences. The
candidate has not yet been used in a long training continuation
or in the self-fed replay. The default solver remains FP64.

[Frozen value-solve comparison](value_paired.json)

### Whole training updates

The FP32 value solve was also exercised in the integrated training
graph, with the same routes, all gradients and pinned carry. Four
updates per run, averaged over the last three. The later FP64 repeats
use the same solver wrapper and benchmark conditions. The first
256-step repeat aborted at startup on a PyTorch non-monotonic clock
assertion. An otherwise identical bounded retry completed.

| Shape | Prior FP64 timing | Refreshed FP64 timing | FP32 value solve | Refreshed bank forward → FP32 |
|---|---:|---:|---:|---:|
| 64 | 3.016 s | 3.093 s | 3.000 s | 158.5 → 122.7 ms |
| 256 | 11.240 s | 11.335 s | 10.919 s | 639.8 → 467.3 ms |

Relative to the refreshed FP64 timings, the whole-update saving is
0.685 h per P1, with about +3.05 h remaining over memory-off P1.
Relative to the earlier FP64 timings, the saving projects to 0.334 h.
The short timing window and run-to-run spread limit the precision
of that projection. It excludes the one-time route compilation.

[Refreshed 64-step control](run/integrated_exact_late_64_4_host/timing.json) ·
[Refreshed 256-step control](run/integrated_exact_late_256_4_host/timing.json) ·
[FP32 integrated timings, 64](run/integrated_value_fp32_64_4_host/timing.json) ·
[FP32 integrated timings, 256](run/integrated_value_fp32_256_4_host/timing.json)

## Carry residency

GPU-resident carry keeps detached snapshots and cloned microbatch
inputs, preserving the same dtype and episode boundaries. It removes
the PCIe round trip but adds about 0.29 GiB of CUDA allocation.

| Shape | Pinned CPU copy time | GPU snapshot copy time | CPU carry update | GPU carry update |
|---|---:|---:|---:|---:|
| 64 | 93.66 ms | 4.24 ms | 3.016 s | 3.038 s |
| 256 | 96.21 ms | 5.19 ms | 11.240 s | 11.365 s |

The four-update timings did not show a wall-clock benefit. The
device arm also encountered CUDA allocator retries. The logged
training quantities differ slightly between independent processes,
so this is not a bitwise end-to-end equivalence claim. Keep pinned
carry on this GPU. If transfers become a bottleneck on a longer
run, pinned asynchronous copies with explicit stream ordering can
overlap the existing transfers without reducing their precision.

[Pinned copy and streams](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
