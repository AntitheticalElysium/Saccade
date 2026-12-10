# Compute audit: Direct/Flow, Saccade and implementation-only candidates

2026-11-05. No production code, dependencies, protected F2.1 source/queue, or
Claude-owned experiments were changed. New tests were CPU-only, with two threads
and niceness 10. The protected GPU queue was occupied throughout qualification.

**Verdict:** there are concrete redundant computations worth removing, but this
audit has not demonstrated a new GPU speedup. Three prototypes preserve the tested
function/gradient/RNG contracts on CPU. A fourth, initially promising mask change,
is rejected as a straightforward optimisation after checking real QKV layouts.
Do not interpret CPU timings as GPU forecasts or one-step numerical parity as a
measurement of unchanged long-run scientific scores.

## 1. The original Direct/Flow comparison

Sources: `artifacts/stage_a/run.log`,
`artifacts/stage_a_olddesign/report_20k_preterminalfix.json`,
`artifacts/STAGE_A_DEV_RUN.md`, historical configuration `204063f8:d4mj/config.py`,
and the executable training/generation paths in `d4mj/transition.py` and
`d4mj/diagnostics.py`. `ACCOUNTING.json` records the calculation and source hashes.

The August 3 run used batch 4, short/long lengths 16/64, one long batch every four
updates, and a long-only final quarter. Thus 20,000 updates contain 8,750 long and
11,250 short batches: 2,960,000 cached frame positions per arm. The encoder was
already trained, frozen and cached. This run used 32 latents packed over two
frames, i.e. **16 spatial latents per frame**; do not substitute the later 64x16
configuration from a different experiment.

| Arm | Actual dynamics phase | Seconds/update, mixed lengths | Cached frame positions/s | Archived generation frames/s, batch 1 |
|---|---:|---:|---:|---:|
| Flow + attention | 49.58 min | 0.14875 | 994.96 | 23.81 |
| Flow + Mamba | 51.43 min | 0.15430 | 959.17 | 24.97 |
| Direct + attention | 73.62 min | 0.22085 | 670.14 | 123.21 |
| Direct + Mamba | 76.42 min | 0.22925 | 645.58 | 126.68 |

Actual dynamics-phase times include the optimiser and periodic saves; they exclude
the preceding encoder training/cache creation and the subsequent agent/actor
phases. Log timestamps have one-second resolution. The report's separate
`forward_backward_per_second` field excludes optimiser/transfer and is NOT used
as an optimiser update rate here. Generation figures exclude the encoder and
come from the archived batch-one diagnostic, not a new common-hardware benchmark.

Direct generated about five times faster than Flow in that diagnostic because
it used one backbone pass plus its direct head; Flow used four refinement passes
and a commit pass. This did **not** make Direct five times faster to train.
Direct's loss trained teacher prediction and two generated states, recomputing a
prefix. Flow trained a denoising pass, with two additional no-grad bootstrap
passes after its bootstrap boundary. Direct's actual training phase was slower.

Current F2 processes 25.6 M counted frames, **8.65 times** the original Direct/Flow
dynamics budget. Its steady training rates are 607--645 counted frames/s while
also learning perception and grounding. Direct-Mamba's archived 646 cached
positions/s is consequently not evidence of an order-of-magnitude current kernel
regression. Neither cached training nor batch-one historical generation is an
apples-to-apples performance comparison to the current end-to-end learner.

## 2. Where Saccade's measured extra time appeared

Medians of the logged intervals after update 100; the long phase uses four
microbatches, still 16 episode streams per optimiser update. These are run-log
comparisons, not newly isolated kernel timings.

| Recipe | 64-step phase, 1,024 counted frames/update | 256-step phase, 4,096 counted frames/update |
|---|---:|---:|
| Original P1 | 1.3650 s | 5.1128 s |
| P1-F, faithful + guided | 1.3528 s | 5.0931 s |
| F1.5, factorised | 1.6186 s | 6.0870 s |
| F1.6, spatial fusion | 1.6125 s | 6.0367 s |
| F2, learned chooser | 1.6876 s | 6.3477 s |

The existing matched GPU full-optimiser benchmark in
`20261101_factorised_denoiser/checks.json` isolates the factorisation change:

- Short: 1.31983 -> 1.59588 s, **+20.92% time**.
- Long: 4.97218 -> 5.88207 s, **+18.30% time**.

F1.6 -> F2 adds 4.66%/5.15% in run logs. Fusion itself has no observed material
time penalty in those logs. Faithful loss does not explain the large time jump.
These figures do not identify a percentage of time in each individual kernel.

The present denoiser processes 95 tokens per frame (81 periphery, 9 glimpse,
1 lighting, 4 memory) through eight width-256 blocks, checkpointed during P1.
Factorisation adds group modulation, gathers, and separate spatial-attention
calls. Those are executable extra operations, not an assertion that any one of
them explains all of the measured 18--21% cost. P1 has one corrupted-sequence
denoiser call and its backward/recomputation; three Euler sampling steps are an
evaluation/imagination expense, not three P1 training passes.

Both the older LeWM wrapper and Saccade use the Triton SSM path. Saccade's
functional Mamba explicitly sets `use_mem_eff_path=False`, and handles carried
state and intra-chunk episode resets itself. Installing `causal_conv1d` does not
change this wrapper into the upstream fused path. No dependency was installed.
Saccade already calls PyTorch SDPA, so merely installing another attention package
is not a verified fix either.

## 3. Bounded implementation tests

Weights: immutable F2 checkpoint 10,
SHA256 `e0f6a24ec51d2bf021ca88ba8080f804595800dc9295aecf0e37c7da7d7e1234`.
Use trained nonzero modulation weights rather than testing only zero-initialised
blocks. See `CPU_CHECKS.json`, `TRAINING_STEP.json`, `check_cpu.py`,
`check_training.py`, and `candidates.py`.

### A. Share the pixel scale computation -- eligible for GPU qualification

TSP and reconstruction currently call the same scale network with identical
lighting and cell inputs. Calculate that scale once, retain both distinct mean
predictions and both loss terms, and keep the same faithful stop-gradients.

- Forward outputs and loss identical in FP32/FP64.
- Maximum parameter-gradient difference 1.67e-6 in the isolated FP32 head test
  and 8.88e-15 in FP64 (different accumulation order).
- Small CPU head-forward timing: 1.539 -> 1.165 ms. **Not whole-model/GPU gain.**
- It is a small cleanup, not a demonstrated solution to hours of training time.

### B. Stop checkpoint RNG stashing in RNG-free blocks -- eligible

Change only the denoiser block's checkpoint call to add
`preserve_rng_state=False`. These blocks have no dropout or internal random draw;
noise is sampled outside them and supplied as data.

- Eight-block forward, all tested gradients, and global RNG state identical.
- Does not remove activation recomputation, change noise, or disable checkpointing.
- Benefit has not been timed on GPU. Under `torch.compile`, official documentation
  says RNG preservation remains enabled, so do not add independent speed estimates
  for this flag and compilation.

### C. Prune unused glimpse queries in physical sampling -- eligible

In the cascade's first stage the physical predictions cannot read current glimpse
tokens; their computed glimpse outputs are discarded. Execute only the 86 physical
queries there. Preserve the entire history cache, the later full pass which caches
physical K/V, all glimpse refinement passes, and all random draws.

- Complete three-step, churn-enabled sampler outputs identical on CPU, both with
  no history and a populated four-frame history cache.
- Generator RNG states identical; maximum tested gradient difference 5.96e-8.
- CPU physical-stage calls: 38.69 -> 30.00 ms (empty history),
  36.64 -> 31.28 ms (populated history). **Not GPU or full sampler speedups.**
- This improves an evaluation/P2/P3 code path; it cannot shorten P1 training.

### D. Group locations into attention heads to avoid mask copies -- reject naive version

The CPU numerical test passes, and the broadcast mask is 95 times smaller.
Checking the *actual* QKV output strides, rather than convenient contiguous test
tensors, exposes the cost: the new reshape copies V, while the original is a view.

| Production microbatch | Removed boolean mask copy | Added BF16 V copy |
|---|---:|---:|
| B16, T72 | 7,879,680 bytes | 56,033,280 bytes |
| B4, T264 | 26,484,480 bytes | 51,363,840 bytes |

Thus a mask-only memory claim would be misleading. Do not adopt this version
without a layout-aware implementation and an actual GPU improvement. A larger
copy does not itself prove it is slower; it removes the proposed simple memory
justification.

### Complete training-step check

Combined A, B and D were tested together through actual training data, the full
objective, backward, global clipping, and AdamW using the checkpoint's trained
moments. CPU reference-Mamba/FP32 on both sides, one stream with four new frames
and an eight-frame prefix; this is not the production CUDA/BF16 execution.

- Every loss and total objective identical.
- Maximum raw gradient difference 2.98e-8.
- Clip norm identical.
- Maximum updated parameter/buffer difference **1.49e-8**.
- Predicted-belief cache identical and RNG state identical.
- 216 parameter tensors received nonzero gradients.

D remains rejected on implementation-cost grounds despite numerical parity.

## 4. Other concrete work identified by code inspection

**Deferred logging, not yet benchmarked:** both `saccade/train.py` and F2's
`trainer.py` convert seven detached losses to Python floats after every
microbatch, although only every 25th update is logged. Four microbatches mean
28 scalar GPU-to-host readbacks per long update; the gradient norm adds another.
Retain only detached scalar tensors, convert the current update's values at log
points, and defer conversion of the clip norm too. To preserve the exact logged
aggregation, copy the individual FP32 values together and keep the existing
NumPy/Python aggregation order rather than replacing it with a GPU FP32 mean.
This changes no objective, sample, optimiser arithmetic or checkpoint state.
It removes unnecessary readbacks, not all synchronisation: outcome indexing,
change-target masking and chooser work still have their own synchronisation.
Do not claim all readbacks cost one full update or that removing them yields a
specific percentage before measuring it.

**The larger GPU qualification target is the repeated denoiser block:** compile
its fixed-shape tensor computation (including RMSNorm, RoPE, modulation, SwiGLU
and factorised attention) as a region, with separate short/long signatures.
Leave data, random draws, controller, Mamba carry/reset wrapper and optimiser
eager initially. This is a precise implementation experiment, not an established
speed gain. Do not copy an old compiled 1C/1B chooser benchmark onto the adopted
8-frame chooser or assume its numerical contract transfers.

Once the protected queue is idle, qualify changes separately at the actual
16x64 and accumulated 4x4x256 shapes: warm up both paths, collect alternating
baseline/candidate timings through full objective+clipped optimiser steps, measure
peak memory, compare outputs/gradients/updated parameters and RNG/carry/cache,
then measure the sampler with cold and populated caches. Report compile startup
separately. This needs a bounded benchmark, not a new overnight training run.
No such GPU job is queued by this audit.

**No large, proven, behaviour-preserving P1 acceleration has been found yet.**
Reducing streams, temporal context, model size, tokens or diffusion steps, freezing
the encoder/cache, and returning to Direct are model/training changes. They are
excluded from the implementation-only recommendation.

## 5. Primary online sources consulted

- [PyTorch checkpoint documentation](https://docs.pytorch.org/docs/main/utils/checkpoint.html):
  RNG stashing, RNG-free checkpoint qualification, and compute/memory tradeoff.
- [PyTorch SDPA documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html):
  automatic backend selection, fused-kernel constraints, and numerical differences.
- [PyTorch compiler tutorial](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html):
  regional tensor-code compilation and graph-break limitations.
- [FlexAttention](https://pytorch.org/blog/flexattention/): supports structured masks;
  not tested or recommended as a measured speedup for this short temporal window.
- [Upstream Mamba2](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py):
  fused versus functional execution; local wrapper remains the authority for carry/reset.

Web documentation is newer than the installed PyTorch in places; local executable
tests and installed source, not a documentation benchmark, determine qualification.
