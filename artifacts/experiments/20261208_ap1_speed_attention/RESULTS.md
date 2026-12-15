# Denoiser attention and Q/K fusion

This experiment patches only the running Python process. The complete attention path uses
`fast.install(strict=True)`, plus `fast.spatial(block, h, ang, phys)` from the block
wrapper when the physical/glimpse split is active and there is no previously supplied K/V.
The temporal replacement preserves AP1's past glimpses, masks each episode reset, and
uses overlapping K/V views. Streaming keeps the native path. Cross-context evaluation
keeps the native K/V packing. One CTA handles a tile of Q or K rows and writes partial gain gradients to a
fixed intermediate, with a final sum over tiles. The value path passes through directly.

The CUDA autocast registry puts RMSNorm in the FP32 set and SDPA in the lower-precision
set. Strict mode keeps Q/K in FP32 until SDPA. That matters because gradients of a
repeated key accumulate over all its physical and glimpse queries. It keeps the original
two projection shapes for the same reason. The relaxed measurement can narrow before
packing and merge the two output projections. These changes affect arithmetic as well
as storage, so a result for the relaxed path cannot establish strict timing or parity.
[PyTorch CUDA registration](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/autocast_mode.cpp#L167-L178)
and [operator sets](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/autocast_mode.h#L847-L876).

For an input row x, inverse RMS r and normalised row n = rx, a forward rotation of
the two-element pairs is inverted by its transpose in backward. If u is the resulting
upstream gradient, the gain derivative is the sum of u times n over all rows. The
input derivative is r times (v − n mean(v n)), where v = u times gain. The rotary
angles are non-trainable. Trainable angles use the stock implementation.

The device-independent checks cover the real 95-token layout, four heads and head
width 64, unrelated Q/K gains, both causal-mask modes, resets, partial pads and arbitrary
upstream gradients. A previous 5% temporal FlexAttention result used an older mask
which excluded previous-frame glimpse keys. Here the exact same SDPA equations and
PyTorch kernels receive the correct framewise mask. The optimization follows the
IO-reduction principle in [FlashAttention-2](https://arxiv.org/abs/2307.08691).

| CPU check | FP32 | BF16 |
|---|---:|---:|
| Strict spatial + temporal forward and gradients, maximum relative L2 | 0 | 0 |
| Separate Q/K math, strict mode including backward, maximum relative L2 | 1.90e-7 | 8.66e-6 |
| Relaxed spatial + temporal gradients, maximum relative L2 | 3.21e-7 | 2.94e-3 |

The CPU interpreter truncates implicit BF16 stores. For the Q/K check the interpreter
therefore writes FP32 and torch rounds at the same output boundaries as the GPU
kernel. Both variants compiled to sm86 offline, including round-to-nearest BF16 stores
for the input gradient. Native GPU parity and timing must be measured separately.

Run `CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 OMP_NUM_THREADS=2 .venv/bin/python -m artifacts.experiments.20261208_ap1_speed_attention.check`.
[Per-tensor checks](parity.json)
