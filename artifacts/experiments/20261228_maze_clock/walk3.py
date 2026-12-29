"""Fast recurrence for PLACE.md. Sensor offsets, the reference path and the
block anchor are given quantities. Where there are derivatives through any
of them, the original implementation remains appropriate.
"""

from pathlib import Path
import ctypes as C
import functools
import hashlib
import os
import subprocess
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "run"


def checked(err):
    if err:
        raise RuntimeError(f"Device error {err}")


@functools.lru_cache(None)
def module(where):
    src = HERE / "walk3.cu"
    dev = where == "cuda"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:24]
    ext = ".cubin" if dev else ".so"
    dst = OUT / ("walk3-" + digest + ext)
    args = (
        ["nvcc", "--cubin", "--fmad=false", "-arch=sm_86"]
        if dev
        else ["g++", "-shared", "-fPIC", "-x", "c++", "-ffp-contract=off"]
    )
    if not dst.exists():
        subprocess.run([*args, "-O3", "-std=c++17", str(src), "-o", str(dst)], check=True)
    ns = dict(advance=10, credit=13, settle=7)
    if dev:
        lib = C.CDLL("libcuda.so.1")
        mod = C.c_void_p()
        checked(lib.cuModuleLoad(C.byref(mod), C.c_char_p(os.fsencode(dst))))
        fns = {}
        for name in ns:
            fns[name] = C.c_void_p()
            checked(lib.cuModuleGetFunction(C.byref(fns[name]), mod, name.encode()))
        lib.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
    else:
        lib = C.CDLL(str(dst))
        for k, n in ns.items():
            f = getattr(lib, k)
            f.restype = None
            f.argtypes = [C.c_void_p] * n + [C.c_int, C.c_int]

    def call(name, x):
        n, t = x[0].shape[:2]
        assert n >= 1 and t >= 1 and len(x) == ns[name]
        assert all(q.device == x[0].device and q.dtype == torch.float and q.is_contiguous() for q in x)
        if not dev:
            getattr(lib, name)(*(a.data_ptr() for a in x), n, t)
        else:
            a = [C.c_void_p(q.data_ptr()) for q in x] + [C.c_int(n), C.c_int(t)]
            params = (C.c_void_p * len(a))(*(C.addressof(v) for v in a))
            stream = C.c_void_p(torch.cuda.current_stream(x[0].device).cuda_stream)
            assert torch.cuda.get_device_capability() == (8, 6)
            checked(lib.cuLaunchKernel(fns[name], n, 1, 1, 1, 1, 1, 0, stream, params, None))

    return call


class Filter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, c, q, b, L, P0):
        assert not A.requires_grad and not c.requires_grad
        n, t, d = c.shape
        assert (
            d == 3
            and c.shape == b.shape == q.shape
            and A.shape == L.shape == (n, t, 3, 3)
            and P0.shape == (n, 3, 3)
        )
        raw = tuple(v.float().contiguous() for v in (A, c, q, b, L, P0))
        m, v, r, u = (torch.empty_like(raw[j]) for j in (1, 0, 1, 0))
        module(A.device.type)("advance", (*raw, m, v, r, u))
        ctx.save_for_backward(raw[0], raw[3], raw[4], v, r)
        return m, v, r, u

    @staticmethod
    def backward(ctx, dy, dP, dv, dU):
        A, b, L, P, r = ctx.saved_tensors
        dQ, dB, dL, dS = (
            torch.empty_like(r),
            torch.empty_like(r),
            torch.empty_like(P),
            r.new_empty(len(b), 3, 3),
        )
        grads = tuple(t.float().contiguous() for t in (dy, dP, dv, dU))
        module(A.device.type)("credit", (A, b, L, P, r, *grads, dQ, dB, dL, dS))
        return None, None, dQ, dB, dL, dS


def rotate(x, a):
    ca, sa = a.cos(), a.sin()
    return torch.stack((x[..., 0] * ca - x[..., 1] * sa, x[..., 0] * sa + x[..., 1] * ca), -1)


def coefficients(u, last):
    v = rotate(u[..., :2], last[..., 2])
    a, d = v.unbind(-1)
    z = torch.zeros_like(a)
    o = torch.ones_like(a)
    A = torch.stack([o, z, -d, z, o, a, z, z, o], -1).unflatten(-1, (3, 3))
    return A, torch.cat([v, u[..., 2:]], -1)


def follow(self, x0, P0, u, proof=None, more=None):
    # Anchors are detached in the original 64-step location reader.
    assert not u.requires_grad and not x0.requires_grad
    along, spin = self.noise(u)
    delta = torch.stack((along, along, spin), -1)
    if more is not None:
        delta = delta + more[..., [0, 0, 1]]
    if proof is None:
        b = torch.zeros_like(u)
        L = u.new_zeros(*u.shape, 3)
        a = x0[:, 2:] + u[..., 2].cumsum(1)
        at = torch.cat((x0[:, None, :2] + rotate(u[..., :2], a - u[..., 2]).cumsum(1), a.unsqueeze(-1)), -1)
    else:
        b, L, at = proof
    assert not at.requires_grad
    last = torch.cat([x0[:, None], at[:, :-1]], 1)
    A, motion = coefficients(u, last)
    c = last + motion - at
    y, v, r, bp = Filter.apply(A, c, delta, b, L, P0)
    return at + y, v, at + r, bp


@torch.no_grad()
def settle(x, P, bx, bP, u, first=None):
    # Work in local coordinates. Never allow smoothing into the active prediction.
    assert x.shape == bx.shape == u.shape and x.shape[-1] == 3
    assert P.shape == bP.shape == (*x.shape, 3)
    offset = x[:, :1]
    last = torch.cat([offset, x[:, :-1]], 1)
    A, _ = coefficients(u.float(), last.float())
    if first is not None:
        A = A.masked_fill(first[..., None, None], 0.0)
        # No arithmetic involving a previous world's origin, even for round-off.
        offset = offset * (first.cumsum(1) == 0)[..., None]
    packet = [z.float().contiguous() for z in (A, x - offset, P, bx - offset, bP)]
    x_, P_ = torch.empty_like(packet[1]), torch.empty_like(packet[2])
    module(u.device.type)("settle", (*packet, x_, P_))
    return x_.to(x.dtype) + offset, P_.to(P.dtype)
