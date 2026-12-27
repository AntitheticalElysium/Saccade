"""A deterministic final-key contribution for the staged SISO backward pass only.
Keep the stock recurrence and terminal derivatives. Sum key derivatives by group
and bias derivatives by sequence in known order. No edit to installed libraries.
"""

import contextlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
import triton
import triton.language as tl
from mamba_ssm.ops.triton.mamba3.utils import cos_approx, sin_approx
from importlib import import_module

ops = import_module("mamba_ssm.ops.triton.mamba3.mamba3_siso_bwd")


@triton.jit
def _apply(
    Up, A, K, B, End, DK, DA, Piece, H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, R: tl.constexpr
):
    q = tl.program_id(0)
    s = tl.program_id(1)
    token = tl.load(End + s + 1) - 1
    head = q * R + tl.arange(0, R)[:, None]
    k = tl.arange(0, D // 2)[None, :]
    ix = (s * H + head) * D + 2 * k
    v0 = tl.load(Up + ix).to(tl.float32)
    v1 = tl.load(Up + ix + 1).to(tl.float32)
    off = (token * H + head) * W + k
    angle = tl.load(A + off, k < W, 0.0).to(tl.float32)
    g = cos_approx(angle)
    h = sin_approx(angle)
    x = v0 * g + v1 * h
    y = v1 * g - v0 * h
    tl.store(Piece + ix, x)
    tl.store(Piece + ix + 1, y)
    pos = (token * (H // R) + q) * D + tl.arange(0, D // 2) * 2
    d0 = tl.load(DK + pos).to(tl.float32)
    d1 = tl.load(DK + pos + 1).to(tl.float32)
    tl.store(DK + pos, d0 + tl.sum(x, axis=0))
    tl.store(DK + pos + 1, d1 + tl.sum(y, axis=0))
    w0 = tl.load(K + pos).to(tl.float32)[None, :] + tl.load(B + head * D + k * 2).to(tl.float32)
    w1 = tl.load(K + pos + 1).to(tl.float32)[None, :] + tl.load(B + head * D + 2 * k + 1).to(tl.float32)
    contribution = v0 * (-h * w0 - g * w1) + v1 * (g * w0 - h * w1)
    previous = tl.load(DA + off, k < W, 0.0).to(tl.float32)
    tl.store(DA + off, previous + contribution, k < W)


calls = []


def apply(u, a, k, b, dk, db, da, seq):
    n, H, D = u.shape
    group = k.shape[2]
    W = a.shape[3]
    ratio = H // group
    if seq is None:
        assert a.shape[0] == n
        seq = torch.arange(n + 1, device=u.device, dtype=torch.int32) * a.shape[1]
    else:
        assert len(seq) == n + 1 and a.shape[0] == 1, (seq.shape, u.shape, a.shape)
    assert dk.shape == k.shape and db.shape == b.shape and da.shape == a.shape
    assert H % group == 0 and triton.next_power_of_2(ratio) == ratio
    assert D == triton.next_power_of_2(D)
    assert all(v.is_contiguous() for v in [dk, db, da, seq]), [
        (v.shape, v.stride()) for v in [dk, db, da, seq]
    ]
    buf = torch.empty((n, H, D), device=u.device, dtype=torch.float32)
    _apply[(group, n)](
        u.contiguous(),
        a.contiguous(),
        k.contiguous(),
        b.contiguous(),
        seq,
        dk,
        da,
        buf,
        H,
        D,
        W,
        ratio,
        num_warps=2,
    )
    db.add_(buf.sum(0))
    if not calls:
        print("Carried key", u.shape, k.shape, a.shape, dk.dtype, db.dtype, da.dtype, flush=True)
    calls.append(len(u))


@contextlib.contextmanager
def enable():
    with patch.object(ops, "apply_dk_state_post", apply):
        yield
