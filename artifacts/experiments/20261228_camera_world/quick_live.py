"""Measure an inference-only version of an observation's spatial query.
These kernels are only used under no_grad. Sensory code and memory selection
are exactly the same inputs in the literal and fused checks.
"""

import os
import hashlib
import ctypes as ffi
from pathlib import Path
import subprocess
from functools import lru_cache
import torch
from torch.nn import functional as F
import walk3
import evidence_kernel

HOME = Path(__file__).resolve().parent


@lru_cache(None)
def load():
    file = HOME / "live.cu"
    digest = hashlib.sha256(
        file.read_bytes() + (HOME.parent / "20261228_maze_clock/walk3.cu").read_bytes()
    ).hexdigest()[:20]
    path = HOME / "run" / ("loc_" + digest + ".cubin")
    if not path.exists():
        subprocess.run(
            [
                "nvcc",
                "-O3",
                "--fmad=false",
                "--cubin",
                "-arch=sm_86",
                "-std=c++17",
                str(file),
                "-o",
                str(path),
            ],
            check=True,
        )
    lib = ffi.CDLL("libcuda.so.1")
    mod = ffi.c_void_p()
    walk3.checked(lib.cuModuleLoad(ffi.byref(mod), ffi.c_char_p(os.fsencode(path))))
    fn = {}
    sizes = {"predict": 7, "points": 6, "proof": 15, "adjust": 15}
    for name in sizes:
        fn[name] = ffi.c_void_p()
        walk3.checked(lib.cuModuleGetFunction(ffi.byref(fn[name]), mod, name.encode()))
    lib.cuLaunchKernel.argtypes = [ffi.c_void_p] + [ffi.c_uint] * 7 + [ffi.c_void_p] * 3

    def go(name, n, threads, *args):
        assert len(args) == sizes[name] and not torch.is_grad_enabled()
        assert all(
            isinstance(a, int)
            or (a.device.type == "cuda" and a.is_contiguous() and a.dtype in (torch.float32, torch.bool))
            for a in args
        )
        inp = [ffi.c_int(a) if isinstance(a, int) else ffi.c_void_p(a.data_ptr()) for a in args]
        params = (ffi.c_void_p * len(inp))(*(ffi.addressof(a) for a in inp))
        s = ffi.c_void_p(torch.cuda.current_stream().cuda_stream)
        walk3.checked(lib.cuLaunchKernel(fn[name], n, 1, 1, threads, 1, 1, 0, s, params, None))

    return go


def flags(net):
    return (
        (2 * net.moved).exp(),
        (2 * net.reach).exp(),
        net.lean.softmax(-1),
        torch.stack([net.sharp.exp(), net.fresh, net.sure, net.none], -1),
    )


def first_pose(params, X, P, u, first):
    x = X.new_empty(len(X), 1, 3)
    cov = P.new_empty(len(X), 1, 3, 3)
    load()("predict", len(X), 1, X, P, u, first, params[0], x, cov)
    return x, cov


def step(model, k, context, x, P, state, u, first, visible, past, params):
    n = len(x)
    point, cov = state
    rel, q, on = visible
    m, key, a, ok, bulk = past
    assert q.shape == (n, 1, 12, 32) and on.shape == (n, 1, 12)
    assert x.shape == (n, 4, 3) and P.shape == (n, 4, 3, 3)
    assert u.shape == (n, 1, 3) and first.shape == (n, 1)
    assert context.shape == (n, 1, 256)
    assert len(params) == 4 and len(model.cell) == 3
    go = load()
    obs = x.new_empty(n, 12, 3)
    precision = x.new_empty(n, 12, 2)
    go("points", n, 32, point, cov, rel, params[1][k], obs, precision)
    weighted = (q.reshape(n, 1, 12, 2, 16) * params[2][k, :, None, :, None]).flatten(-2)
    result = evidence_kernel.Match.apply(weighted, key, obs, m.mT, precision, a.mT, ok, bulk, params[3][k])
    msg = x.new_empty((n, 1, 27))
    b = x.new_empty((n, 2, 3))
    info = x.new_empty((n, 2, 3, 3))
    go(
        "proof",
        n * 2,
        384,
        point,
        cov,
        rel,
        obs,
        precision,
        on,
        result,
        u,
        model.cell[0].weight,
        model.cell[0].bias,
        model.cell[2].weight,
        model.cell[2].bias,
        b,
        info,
        msg,
    )
    hear = model.listen[k](msg)
    state_guess = model.trust[k](F.layer_norm(context + hear, (256,)))
    new = torch.empty_like(point)
    after = torch.empty_like(cov)
    reply = x.new_empty(n, 1, 6)
    previous = torch.empty_like(new)
    uncertainty = torch.empty_like(after)
    go(
        "adjust",
        n,
        1,
        x,
        P,
        u,
        point,
        first,
        params[0],
        b,
        info,
        state_guess,
        new,
        after,
        reply,
        previous,
        uncertainty,
        k,
    )
    model.linearization = [previous, uncertainty]
    return new, after, hear + model.message[k](reply)


def stream(net, x, P, signals, u, initial, visible, past):
    params = flags(net)
    point, cov = first_pose(params, x, P, u, initial)
    locations = [point]
    variances = [cov]
    answers = []
    for k in range(3):
        point, cov, ans = step(
            net, k, signals[:, k : k + 1], x, P, (point, cov), u, initial, visible, past, params
        )
        locations.append(point)
        variances.append(cov)
        answers.append(ans)
    return torch.cat(locations, 1), torch.cat(variances, 1), torch.cat(answers, 1)
