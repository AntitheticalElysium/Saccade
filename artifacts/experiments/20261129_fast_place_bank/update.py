"""Same sparse-key ridge recursion with a fused symmetric covariance update."""

import importlib

import torch
from torch.nn import functional as F
import triton
import triton.language as tl


project = importlib.import_module('artifacts.experiments.20261128_hash_stateful.project_sparse').projection


@triton.jit
def subtract_float(P, U, D: tl.constexpr, K: tl.constexpr, T: tl.constexpr, R: tl.constexpr):
    b, i, j = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if j <= i:
        ii = i * T + tl.arange(0, T)
        jj = j * T + tl.arange(0, T)
        k = tl.arange(0, R)
        left = tl.load(U + (b * D + ii[:, None]) * K + k[None, :],
                       (ii[:, None] < D) & (k[None, :] < K), 0)
        right = tl.load(U + (b * D + jj[None, :]) * K + k[:, None],
                        (jj[None, :] < D) & (k[:, None] < K), 0)
        product = tl.dot(left, right, input_precision='tf32x3').to(tl.float64)
        ok = (ii[:, None] < D) & (jj[None, :] < D)
        pos = (b * D + ii[:, None]) * D + jj[None, :]
        mirror = (b * D + jj[None, :]) * D + ii[:, None]
        upper = ii[:, None] < jj[None, :]
        source = tl.where(upper, mirror, pos)
        out = tl.load(P + source, ok, 0) - product
        if i != j:
            tl.store(P + pos, out, ok)
            tl.store(P + mirror, out, ok)
        else:
            # Compute both entries but round from the same triangle.
            out = tl.where(upper, tl.trans(out), out)
            tl.store(P + pos, out, ok)


@triton.jit
def subtract_split(P, DIGITS, SCALE, LANES, D: tl.constexpr, PD: tl.constexpr, R: tl.constexpr, T: tl.constexpr, NBITS: tl.constexpr,
                   LIMBS: tl.constexpr, MAPPED: tl.constexpr):
    b, i, j = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if j <= i:
        ii = i * T + tl.arange(0, T)
        jj = j * T + tl.arange(0, T)
        k = tl.arange(0, R)
        left = DIGITS + ((b * LIMBS * D + ii[:, None]) * R + k[None, :])
        right = DIGITS + ((b * LIMBS * D + jj[None, :]) * R + k[:, None])
        total = tl.full((T, T), 0, tl.float64)
        for level in tl.static_range(LIMBS):
            order = LIMBS - 1 - level
            integer = tl.full((T, T), 0, tl.int32)
            for limb in tl.static_range(LIMBS):
                if limb < LIMBS - level:
                    other = order - limb
                    a = tl.load(left + limb * D * R, ii[:, None] < D, 0)
                    z = tl.load(right + other * D * R, jj[None, :] < D, 0)
                    integer = tl.dot(a, z, acc=integer, out_dtype=tl.int32)
            total = total * (1.0 / (1 << NBITS)) + integer.to(tl.float64)
        a = tl.load(SCALE + b * D + ii, ii < D, 0)
        z = tl.load(SCALE + b * D + jj, jj < D, 0)
        delta = total * (a[:, None] * z[None, :])
        ok = (ii[:, None] < D) & (jj[None, :] < D)
        lane = tl.load(LANES + b) if MAPPED else b
        pos = (lane * PD + ii[:, None]) * PD + jj[None, :]
        dst = (lane * PD + jj[None, :]) * PD + ii[:, None]
        out = tl.load(P + pos, ok, 0) - delta
        if i != j:
            tl.store(P + pos, out, ok)
            tl.store(P + dst, out, ok)
        else:
            out = tl.where(ii[:, None] < jj[None, :], tl.trans(out), out)
            tl.store(P + pos, out, ok)


def change_covariance(p, u, mode, lane_map=None):
    lanes, width, rank = u.shape
    tile = 32
    r = max(32, triton.next_power_of_2(rank))
    grid = (lanes, triton.cdiv(width, tile), triton.cdiv(width, tile))
    assert lane_map is None or mode.startswith('split')
    if mode == 'fused64':
        p.baddbmm_(u, u.mT, alpha=-1.0)
        p.copy_(0.5 * (p + p.mT))
    elif mode == 'tensor32':
        subtract_float[grid](p, u.float().contiguous(), width, rank, tile, r, num_warps=4)
    else:
        # Integer products accumulate exactly in INT32 with this short rank.
        # Use the leading diagonals of the digit convolution and retain P in FP64.
        limbs = int(mode.removeprefix('split'))
        max_abs = u.abs().amax(-1)
        unit = torch.exp2(torch.ceil(torch.log2(max_abs.clamp_min(2.0**-100))) - 6)
        remaining = u / unit[..., None]
        slices = []
        for _ in range(limbs):
            digit = remaining.round()
            slices.append(F.pad(digit.to(torch.int8), (0, r - rank)))
            remaining = (remaining - digit) * 128
        digits = torch.stack(slices, 1).contiguous()
        subtract_split[grid](p, digits, unit, lane_map, width, p.shape[-1], r, tile, 7, limbs, lane_map is not None, num_warps=4)


@triton.jit
def mapped_project(P, INDICES, WEIGHTS, LANES, OUT, N: tl.constexpr, D: tl.constexpr, OUTPUT: tl.constexpr,
                   S: tl.constexpr, TILE: tl.constexpr):
    slot = tl.program_id(0)
    lane = tl.load(LANES + slot // N)
    k = tl.arange(0, S)
    offset = tl.program_id(1) * TILE + tl.arange(0, TILE)
    source = tl.load(INDICES + slot * S + k)
    weight = tl.load(WEIGHTS + slot * S + k).to(tl.float64)
    address = ((lane * D + source[:, None]) * D + offset[None, :])
    col = tl.load(P + address, (offset[None, :] < OUTPUT) & (weight[:, None] != 0), 0)
    tl.store(OUT + slot * OUTPUT + offset, tl.sum(col * weight[:, None], 0), offset < OUTPUT)


def project_rows(p, ids, key, lane_map=None, count=None):
    lanes, slots, support = ids.shape
    padded = triton.next_power_of_2(support)
    idx = F.pad(ids, (0, padded - support)).contiguous()
    strength = F.pad(key, (0, padded - support)).contiguous()
    width = p.shape[1]
    count = width if count is None else count
    output = torch.empty((lanes, slots, count), device=p.device, dtype=torch.float64)
    grid = (lanes * slots, triton.cdiv(count, 64))
    if lane_map is None:
        assert count == width
        project[grid](p, idx, strength, output, slots, width, padded, 64)
    else:
        mapped_project[grid](p, idx, strength, lane_map, output, slots, width, count, padded, 64)
    return output


def apply_sparse(ids, key, matrix):
    """Left-multiply a matrix by rows represented through all their nonzeros."""
    slots, support = ids.shape[-2:]
    ix = ids.flatten(1)[..., None].expand(-1, -1, matrix.shape[-1])
    selected = matrix.gather(1, ix).unflatten(1, (slots, support))
    return (selected * key.to(matrix.dtype)[..., None]).sum(2)


def make_writer(mode):
    def write(w, p, ids, key, observed, old, top, active):
        slots = ids.shape[1]
        assert slots == top.shape[-1], 'this backend preserves the full write set'
        strength = key * active[:, None, None]
        ph_t = project_rows(p, ids, strength)
        ph = ph_t.transpose(1, 2)
        gram = apply_sparse(ids, strength, ph)
        gram = 0.5 * (gram + gram.mT) + torch.eye(slots, device=p.device, dtype=torch.float64)
        lower, info = torch.linalg.cholesky_ex(gram)
        if bool(info.any()):
            raise FloatingPointError(f'{mode}: non-positive innovation')
        u = torch.linalg.solve_triangular(lower, ph_t, upper=False).mT
        r = torch.linalg.solve_triangular(lower, ((observed - old) * active[:, None, None]).double(), upper=False)
        w.baddbmm_(u.float(), r.float())
        change_covariance(p, u, mode)
    return write
