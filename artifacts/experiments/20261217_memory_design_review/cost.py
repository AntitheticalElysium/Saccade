"""Denoiser only. Real prefixes, no parameter update, aligned reads held fixed."""

from importlib import import_module
from pathlib import Path
import sys
import json
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F

A = import_module("artifacts.experiments.20261217_active_recollection.acquire")
C = import_module("artifacts.experiments.20261217_active_recollection.core")
M = C.M
OUT = Path(__file__).resolve().parent / "run"


class Cached:
    """An ordinary causal four-KV prefix per layer, unrolled across the full invocation."""

    def __init__(self, block, width):
        self.block = block
        self.width = width
        self.kv = None
        self.count = 0

    def __call__(self, h, ang, win, cache, phys, cur, ctx):
        assert self.block.past and cur is None and ctx is None
        q, k, v = self.block.attn.project(h, ang)
        b, t, heads, n, d = q.shape
        w = self.width
        if self.kv is None:
            old = [torch.zeros_like(x[:, :1]).expand(b, w, heads, n, d) for x in [k, v]]
        else:
            old = self.kv
        kk, vv = [torch.cat([x, y], 1) for x, y in zip(old, (k, v))]
        self.kv = (kk[:, -w:], vv[:, -w:])

        def windows(x):
            return x.transpose(1, 2).unfold(2, w + 1, 1).movedim(-1, 3).flatten(3, 4).flatten(0, 1)

        kw, vw = windows(kk), windows(vv)
        token = torch.arange((w + 1) * n, device=h.device)
        physical = (token % n < M.N) | (token % n >= M.N + M.G) | (token < w * n)
        active = token // n + torch.arange(t, device=h.device)[:, None] + self.count >= w
        self.count += t

        def attend(r, mask):
            mask = mask[None, :, None].expand(b * heads, -1, -1, -1)
            out = F.scaled_dot_product_attention(r.flatten(0, 1), kw, vw, attn_mask=mask)
            return self.block.attn.out(out.unflatten(0, (b, heads)).permute(0, 2, 3, 1, 4).flatten(-2))

        z = q.transpose(1, 2)
        u = attend(torch.cat([z[..., : M.N, :], z[..., M.N + M.G :, :]], -2), active & physical)
        r = attend(z[..., M.N : M.N + M.G, :], active)
        return torch.cat([u[:, :, : M.N], r, u[:, :, M.N :]], 2), (k, v)


@torch.no_grad()
def inputs(m, cfg, src, size, L):
    d = A.frame_batch(src, sorted(range(len(src[0])), key=lambda i: src[0][i].T)[-size:], L)
    assert d["valid"].all() and (d["episode"] == d["episode"][:, 0:1]).all()
    z = A.prepare(m, cfg, d, 1431)
    return d, z[8], z[7], (z[6], z[1]), z[-1]


def block_forward(blk, tok, cond, rot, phys, add, kv, start, width):
    # All inputs to recomputation, including the old keys, are immutable.
    if not blk.temporal:
        return blk(tok, cond, rot, None, None, phys, place=add)[0], None
    tmp = Cached(blk, width)
    tmp.kv = kv
    tmp.count = start
    blk.dense_time = tmp
    try:
        h = blk(tok, cond, rot, None, None, phys, place=add)[0]
        return h, tmp.kv
    finally:
        del blk.dense_time


def apply(den, data, size):
    d, x, code, mem, read = data
    L = code.shape[1]
    if size == 0:
        return den(
            x,
            code,
            d["prev_action"],
            mem,
            d["fixation"],
            d["episode"],
            d["valid"],
            M.PlaceReads(den.place, read),
            pos=d["position"],
        )
    cache = {}
    outputs = []
    # All lanes valid, no boundaries in these measurements. Absolute time and all four cached keys match.
    for t in range(0, L, size):
        sl = slice(t, t + size)
        fix = d["fixation"][:, sl]
        tok, ang = den.embed(tuple(y[:, sl] for y in x), tuple(k[:, sl] for k in mem), fix)
        cond = den.conds(code[:, sl], d["prev_action"][:, sl])
        times = torch.arange(t, min(L, t + size), device=code.device)
        phases = den.time_angles(times, d["position"][:, sl], fix)
        pr = M.PlaceReads(den.place, {k: y[:, sl] for k, y in read.items()})
        for j, blk in enumerate(den.blocks):

            def add(h, i=j, r=pr):
                return r(i, h)

            args = (
                blk,
                tok,
                cond,
                phases if blk.temporal else ang,
                den.phys,
                add,
                cache.get(j),
                t,
                den.window,
            )
            if den.checkpoint and torch.is_grad_enabled():
                tok, kv = checkpoint(block_forward, *args, use_reentrant=False)
            else:
                tok, kv = block_forward(*args)
            if blk.temporal:
                cache[j] = kv
        outputs.append(den.head(tok, cond))
    return tuple(torch.cat(p, 1) for p in zip(*outputs))


def evaluate(den, data, size, back, bf16):
    den.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(back), torch.autocast("cuda", torch.bfloat16, enabled=bf16):
        a = apply(den, data, size)
        loss = sum(z[:, 8:].float().square().mean() for z in a)
    if back:
        loss.backward()
    return tuple(z.detach().float() for z in a)


def grad(den):
    return torch.cat([p.grad.detach().float().flatten() for p in den.parameters() if p.grad is not None])


def case(m, cfg, src, N, T, short):
    den = m.denoiser
    data = inputs(m, cfg, src, N, T + 8)
    den.train().requires_grad_(True)
    den.checkpoint = "--no-checkpoint" not in sys.argv
    result = {}
    small = T < 64
    if small:
        for group in (0, 1, 5):
            out = evaluate(den, data, group, True, False)
            g = grad(den)
            if group == 0:
                ref = out
                old = g
            else:
                diff = max(float((x - y).abs().max()) for x, y in zip(out, ref))
                dr = float((old - g).norm() / old.norm())
                result["fp32_" + str(group)] = [diff, dr]
                print("small", group, diff, dr)
                assert diff < 0.0002 and dr < 0.0001
        den.eval().requires_grad_(False)
        return result
    rng = np.random.default_rng(3183)
    for back in [False, True]:
        rows = [0, 5] + ([1] if not back else [])
        tags = ["full" if j == 0 else str(j) for j in rows]
        out = {}
        for k, j in zip(tags, rows):
            torch.cuda.reset_peak_memory_stats()
            y = evaluate(den, data, j, back, True)
            if j == 0:
                ref = y
                old = grad(den) if back else None
            delta = float(torch.stack([(x - u).square().mean() for x, u in zip(y, ref)]).mean().sqrt())
            assert np.isfinite(delta)
            g = float((grad(den) - old).norm() / old.norm()) if back else None
            out[k] = dict(
                output_rms=delta, rel_grad=g, max_gib=torch.cuda.max_memory_allocated() / 2**30, s=[]
            )
            print("warm", N, T, back, k, delta, g, round(out[k]["max_gib"], 2))
        for _ in range(2 if short or (not back and T > 64) else 7):
            for idx in rng.permutation(len(rows)):
                j = rows[idx]
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                torch.cuda.synchronize()
                a.record()
                evaluate(den, data, j, back, True)
                b.record()
                b.synchronize()
                out[tags[idx]]["s"].append(a.elapsed_time(b) / 1000.0)
        for k in tags:
            out[k]["median"] = np.median(out[k]["s"])
        print("cost", N, T, back, [round(out[k]["median"], 4) for k in tags])
        result["both" if back else "forward"] = out
    den.eval().requires_grad_(False)
    den.zero_grad(set_to_none=True)
    return result


def run(test):
    torch.cuda.set_per_process_memory_fraction(0.68)
    m, cfg, split = C.world()
    C.R.install(m, C.coeff()).requires_grad_(False)
    A.frame_batch.sensor = cfg["memory"]["sensor"]
    src = A.capture.source("dev", split)
    result = {}
    for b, steps in [(2, 16), (2, 64)] if test else [(2, 16), (8, 64), (2, 256)]:
        try:
            result[f"{b}x{steps}"] = case(m, cfg, src, b, steps, test)
        except torch.cuda.OutOfMemoryError:
            print("oom, reduced lanes", b, steps)
            m.eval().requires_grad_(False)
            m.zero_grad(set_to_none=True)
        if f"{b}x{steps}" not in result:
            torch.cuda.empty_cache()
            result[f"{b // 2}x{steps}"] = case(m, cfg, src, b // 2, steps, test)
        if not test:
            (
                OUT
                / (
                    "timing_quiet.json"
                    if "--quiet-run" in sys.argv
                    else "timing_checkpointed.json"
                    if "--no-checkpoint" not in sys.argv
                    else "timing.json"
                )
            ).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    run("--test" in sys.argv)
