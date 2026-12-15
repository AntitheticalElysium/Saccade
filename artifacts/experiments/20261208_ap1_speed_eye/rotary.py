"""Triton rotary embedding for the eye's detached, single-frame activations."""
import torch
import triton
import triton.language as tl

from saccade import gaze_rollout as GR

reference = GR.rotate


@triton.jit
def _rounded_bf16(v):
    # Use the same round-to-nearest-even on the interpreter and the GPU.
    bits = v.to(tl.uint32, bitcast=True)
    rounded = bits + 0x7fff + ((bits >> 16) & 1)
    upper = tl.where(v == v, rounded >> 16, 0x7fc0)
    return upper.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _rotate(x, cs, sn, out, count, heads: tl.constexpr, rows: tl.constexpr,
            half_width: tl.constexpr, stride_b: tl.constexpr, stride_h: tl.constexpr,
            stride_row: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    pair = i % half_width
    row = (i // half_width) % rows
    h = (i // (rows * half_width)) % heads
    b = i // (heads * rows * half_width)
    source = b * stride_b + h * stride_h + row * stride_row + 2 * pair
    angle = row * half_width + pair
    a = tl.load(x + source, valid, other=0.).to(tl.float32)
    z = tl.load(x + source + 1, valid, other=0.).to(tl.float32)
    c = tl.load(cs + angle, valid, other=0.)
    s = tl.load(sn + angle, valid, other=0.)
    real, imag = a*c - z*s, a*s + z*c
    if out.dtype.element_ty == tl.bfloat16:
        real, imag = _rounded_bf16(real), _rounded_bf16(imag)
    tl.store(out + 2*i, real, valid)
    tl.store(out + 2*i + 1, imag, valid)


def apply_rotary(x, cos, sin):
    _, _, heads, rows, width = x.shape
    n = x.numel() // 2
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _rotate[(triton.cdiv(n, 256),)](
        x, cos, sin, out, n, heads, rows, width//2, x.stride(0),
        x.stride(2), x.stride(3), 256, enable_fp_fusion=False)
    return out


def rotate(x, cos, sin):
    if (x.is_cuda and not torch.is_grad_enabled() and x.ndim == 5 and x.shape[1] == 1
            and x.stride(-1) == 1 and x.shape[-1] % 2 == 0 and cos.is_contiguous()
            and sin.is_contiguous() and cos.dtype == sin.dtype == torch.float32
            and cos.shape == sin.shape == (1, 1, 1, x.shape[3], x.shape[4]//2)):
        return apply_rotary(x, cos, sin)
    return reference(x, cos, sin)


def install():
    GR.rotate = rotate
