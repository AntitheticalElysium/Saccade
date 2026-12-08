# One-pass T3 writer

## Computation and parity

The scored shortcut forward produces the layer's ordinary attention
residual, projects the detached hidden state to a historical value,
updates the same weighted least-squares memory and adds the read
before that layer's MLP. The existing write head is multiplied by
the physical input's loss ramp. The chunk carries that multiplier
with the pending write. Bootstrap teachers read the scored pass's
memory and never write. Block checkpoint replay uses the existing
read and runs no new solve or commit.

The split-checkpoint prototype exceeded the GPU allocation limit.
The current graph checkpoints the full block, saving the bank's
independent adjoint tensors and reusing the bank read in recomputation.
Parity on trained T3 checked all-bootstrap rows, the original loss
with gates at zero, carry, source multipliers, and causal prefix
invariance to changed future inputs. Loss and carry are bit-equal.
All 96 memory tensors get gradients. There are exactly eight solves
for the scored forward and backward combined. FP32 gradients differ
by at most 5.59e-9. BF16 gradients differ by 0.181% joint relative L2.
Bank max absolute difference is 7.63e-6, and the biggest per-tensor
relative difference (1.57%) is a small write-head bias gradient.

## Training timing

Four updates per native shape, average of the last three. The
memory-off and two-pass references come from the preceding matched
profiles. The 256-step timing below was repeated after correcting
the all-bootstrap microbatch and passing the parity check. The
initial long timing was 11.08 s/update.

| Training writer | 64-step update | 256-step update | Projected hours over P1 |
|---|---:|---:|---:|
| Memory off | 2.51 s | 9.35 s | — |
| Compact T3 with separate writer pass | 3.43 s | 12.79 s | +6.16 h |
| One-pass writer | 2.94 s | 11.28 s | +3.16 h |

The roughly 3.00 h saving excludes spatial alignment. These short
profiles bound the expected saving, rather than measure an entire
training run at either shape.

[Parity data](parity.json) · [64-step smoke](ramp_64_4.json) · [Corrected 256-step smoke](ramp_checked_256_4.json)

## 160 updates on the one-pass writer

Adapted the existing native T3 update-3,000 weights. The run
averaged 3.030 s per warm 64-step update and peaked at 3.746 GiB
allocated. The original T3 checkpoints were untouched. Paired
evaluation used the same 2,080 requests, 34 episodes, motion and
scoring noise. Both models get the same staged alignment at scoring
time. Training used the native bank pose read.

| Loss after versus before adaptation | Ordinary noise and ramp | 7/8-signal deployment writer |
|---|---:|---:|
| All archived | −4.23% [−6.01, −2.44] | −5.08% [−6.92, −3.13] |
| Exact written pose | −4.32% [−7.07, −2.04] | −4.62% [−7.35, −2.22] |
| Unwritten pose | −4.17% [−6.67, −1.69] | −5.39% [−8.03, −2.75] |
| New cells | +1.66% [+0.37, +3.05] | +3.07% [+1.44, +4.84] |
| Full | +0.063% [−0.288, +0.437] | +0.259% [−0.123, +0.654] |

With memory empty, archived loss moves −0.39% [−1.60, +0.94]
and full loss +0.13% [−0.23, +0.52]. With the adapted checkpoint,
the aligned read cuts archived loss 26.77% with noisy writes or
36.99% with deployment writes versus the same checkpoint emptied.
The within-checkpoint noisy/clean archive gap grows from 15.20%
to 16.23% (+1.03 points [0.15, 1.81]). Thus the test establishes
useful trained one-pass writes and retained clean-writer recall,
with no observed improvement in archive noise tolerance relative
to clean writes. New-cell costs warrant checking in a longer run.

This comparison uses the frozen starting checkpoint as the control.
It does not establish superiority to an equal number of two-pass
training updates, full P1 learning from scratch, or self-fed generation.
The clean and noisy modes are paired teacher-forced replays.

[Paired losses and writer-gap interaction](paired.json) · [Adaptation timing](ramp_64_160.json)

## Cost of combining the changes

Using the short smoke timing or 160-update warm timing gives a
one-pass projection of 3.16–3.47 h over memory-off P1. Adding the
compiled CSR lookup and unchanged aligned bank gather gives
3.39–3.70 h, plus about seven minutes for the one-time plan build.
These are sums of separately measured components. The one-pass
training arm still runs the native pose read.

[Compiled alignment](../20261130_t3_direct_index/RESULTS.md#compile-the-exact-training-route)
