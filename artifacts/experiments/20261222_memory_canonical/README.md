# The experience store in canonical Saccade (22 December 2026)

Moves the design of [EYE_AND_MEMORY.md](../../../saccade/design/EYE_AND_MEMORY.md), as built and tested by Codex in
[Phase 5](../20261221_phase5/RESULTS.md) and the [runtime study](../20261221_memory_runtime/RESULTS.md), into `saccade/`.
It replaces the four World-T3 stores of AP1 world 1, which runs from commit b9046ff5. No training run was launched.

## Parity with Codex's code
`reference.py` runs his implementation on his trained one-pass weights (two persistent worlds, 768 steps, three deaths);
`parity.py` runs the canonical code on the same weights and inputs. Results in `parity.json`:

| Quantity | Difference |
|---|---|
| Addresses, match scores, keys, noise levels | none |
| Stored values | 0.29% |
| The four reads, per chunk | 0.02–0.32% |
| Denoiser outputs, per chunk | 0.19–0.25% |
| Gradient, all denoiser and memory weights together | 0.47% |
| Gradient, worst memory weight (`miss.bias`, norm 0.06) | 5.8% |
| Belief, per chunk | 0–0.38% |

The differences are the size of bf16 rounding: one model's native bf16 gradients sit up to 1% from full precision on
ordinary weights and 2% on `miss.bias` (`test_fused.py`'s fixture). The belief is bit-identical until a 1e-7 difference
flips one rounding, and again after the next life starts; disturbing the canonical read by 1e-7 gives 0–0.34%.

## Speed
Canonical trainer, 16 streams, original corpus, first updates of an untrained model:

| | Eye in shadow | Eye live | Peak GPU memory |
|---|---:|---:|---:|
| 64 steps | 1.39 s | 1.93 s | 3.7 GB |
| 256 steps | 5.2 s | 7.5 s | 3.6 GB |

Codex's benchmark on the mixed stream: 1.97 s and 7.1 s with the eye live. These are speeds, not a price for the new
corpus: that needs its final sampler.

## What differs from Codex's version
- No CPU archive of every sensed field: no AP1 reader uses it, and the corpus has the raw frames.
- The keys read detached percepts, so the memory sends no gradient into the encoder (`losses.stop_gradient`).
- Not taken: his mirrored-batch and release-reuse savings (about 7 minutes) and deterministic-fill settings.
