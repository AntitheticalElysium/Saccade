# Writing T3 memory from the training inputs

Frozen World-T3 update 3,000, 2,080 requests from 34 DEV episodes.
The four arms share the probe inputs, denoising noise and loss. Only
the historical writer's inputs and write weights change. The empty
control's full loss agrees within 0.001% across arms. The noisy arms
share a draw of the actual P1.5 training law, including 2,903 of
12,288 physical inputs at zero signal.

| Historical writer | Written-pose archives | Unwritten-pose archives | All archives | New cells | Full |
|---|---:|---:|---:|---:|---:|
| Context role at 7/8 signal | −37.11% | +0.36% | −15.45% | +4.09% | −2.29% |
| Ordinary training noise, existing weight | −25.76% | −1.18% | −11.55% | +1.62% | −1.85% |
| Ordinary noise, weight times physical signal | −27.40% | −1.34% | −12.33% | +2.34% | −1.87% |
| Ordinary noise, weight times loss ramp | −27.42% | −1.39% | −12.37% | +1.79% | −1.97% |

Values above are percent changes in loss versus each arm's empty
memory. The ramp reduces the noisy writer's full loss by 0.116%
[0.050, 0.200] and its exact-pose archived loss by 2.282%
[0.815, 4.500]. Its exact-pose loss is still 15.406%
[12.144, 19.946] higher than the context writer's. Signal weighting
does not separate from unweighted noisy writes on exact-pose loss
(−2.252% [−5.860, +0.408]). At zero physical signal, the ramp arm's
original scalar head averaged 1.14–1.28 by layer, versus 4.38–5.90
at 7/8. Those are conditional means over different inputs and
histories. The head still admits zero-signal writes. Rescaling the
weights also changes their total mass relative to the ridge prior,
so these comparisons do not isolate the benefit of selective
reweighting at equal mass.

This replay uses the native pose read and true observation prefixes.
It establishes a quality cost when substituting noisy historical
values on frozen weights. The extra pass still runs here to construct
those values. A joint one-pass graph, training the existing writer
on ordinary inputs, and streaming writes in self-fed dreams remain
untested.

[Paired data](comparison.json) · [Noise and original head weights](ramp_noise.json)

## Noise and causal writes

P1.5 checkpoint 10 stores a finest step of 1/8, 4 of 16 bootstrap
streams and a context signal index of 7 out of 8. The finest step
samples uniformly from 0 through 7/8. Bootstrap streams sample a
step size uniformly from 1, 1/2 and 1/4, then sample one of that
step's starting levels uniformly. After bootstrap starts, the
marginal counts in units of 1/96 are [23, 9, 11, 9, 15, 9, 11, 9].
The physical and glimpse levels are drawn separately within a
stream's row type. The ramp 0.9τ + 0.1 weights prediction error;
T3's existing positive scalar weight multiplies the observation's
contribution to its regularized least-squares solve. The zero-signal
input has no direct contribution from the corresponding current
percept. Its state can still reflect action, context and the belief.

The normal scored forward can in principle make both the layer's
write payload and the layer's read using earlier eligible write
payloads. Extra bootstrap teacher forwards should consume reads
without committing, and activation checkpoint recomputation must
reuse a frozen chunk-start state and never commit. Training with
this graph changes the activations and their gradient paths, so a
speed and quality check on the integrated graph is needed.

## Matched training cost

Four real updates per arm, averaging the last three. The same P1.5
checkpoint, sixteen streams, native microbatch sizes, optimizer and
compact T3 carry path were used. The detached-bank arm leaves the
read-in trainable and removes the bank value/key/weight adjoint for
the timing comparison. Wall-time totals are differences against
memory off. The stage estimates use CUDA events and may overlap
host work. No aligned route is included in these training updates.

| Training path | 64 steps | 256 steps |
|---|---:|---:|
| Memory off | 2.512 s | 9.350 s |
| Compact eight-bank T3, adjoint off | 3.227 s | 11.872 s |
| Compact eight-bank T3 | 3.428 s | 12.786 s |

| Increment | Projected hours per 25.6M frames |
|---|---:|
| Context-role denoiser work outside bank calls | 2.91 |
| Eight-bank forward | 1.10 |
| Bank backward, estimated with the detach intervention | 1.47 |
| Carry transfers | 0.41 |
| Other work and timing residual | 0.27 |
| Total wall-time increment | 6.16 |

The projection uses 12,500 short and 3,125 long updates. Earlier
measurements gave 6.37 h with compact carry and 6.90 h before it.
The largest component is the extra context-role denoiser work.
The eight banks together account for about 2.57 h including their
adjoint. The staged alignment replay separately projects to about
1.19 h on the concurrent index comparison. Adding that to the
training measurement gives about 7.35 h, an extrapolation rather
than an integrated aligned training measurement.

## Native streaming cost and finished-frame commit

P1.5 spends four full passes on periphery and lighting, one full
pass and three glimpse-only passes generating the glimpse, then
one full pass to commit the completed frame. The native sampler
and commit were timed with fixed belief, record and fixation,
excluding the chooser, outcome, Mamba and any T3 computation.
Median of 32 warmed frame batches on the training laptop GPU.

| Streams in batch | Sample | Full context commit | Commit fraction |
|---:|---:|---:|---:|
| 1 | 76.92 ms | 11.41 ms | 12.9% |
| 16 | 78.00 ms | 11.47 ms | 12.8% |

The generation pass already computes physical keys at 7/8 signal.
Holding that corruption draw for the commit, the glimpse-only
prototype takes 7.11/7.07 ms for 1/16 streams versus 11.33/11.49 ms
for a full commit at identical inputs. Cache tensors differ by up
to 0.046875/0.0625 in BF16 and were bit-equal on none of 24 frames at
either batch size. Sharing the draw also changes its coupling to
the generated glimpse relative to native sampling. The prototype
has no self-fed quality or T3-write parity test. The direct T3
integration would first reuse the existing full commit, with its
own bank read held fixed during the sampling schedule and a write
queued from the completed frame's per-layer activations.

[Native streaming timing](dream_timing.json) ·
[64-step profile](profile_full_64.json) ·
[256-step profile](profile_full_256.json)
