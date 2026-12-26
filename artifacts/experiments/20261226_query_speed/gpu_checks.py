"""Read-only tests on actual matrices and stored states. Small exact controls before update trials."""

import os, json
import numpy as np
from base import MO, M, D, DIR, WORLD, MAZE, torch
import check_local as t
import projection, rotating, packing
import torch.nn.functional as F


def interval(f, n=15, m=2):
    for _ in range(m):
        f()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
    torch.cuda.synchronize()
    events[0].record()
    for j in range(n):
        f()
        events[j + 1].record()
    torch.cuda.synchronize()
    return np.round(np.percentile([x.elapsed_time(y) for x, y in zip(events, events[1:])], [10, 50, 90]), 4).tolist()


def fresh(frames, cells=81):
    """Full trajectories of camera matrices, with an explicit restart and a life change."""
    split = []
    for j, part in enumerate(D.manifest("artifacts/maze_v2")["shards"]):
        if part["split"] != "train":
            continue
        split.extend([x for x in D.shard("artifacts/maze_v2", j) if x["split"] == "train"])
        if len(split) >= frames:
            break
    assert len(split) >= frames
    return torch.stack([d["geometry"] for d in split[:frames]]).cuda()


def camera(mem, facts, sel, B=2, forever=False):
    b, t, _ = facts.shape
    cc = mem.store(b, t + 32, "cuda")
    where = MO.SP
    cc.point[:, :t] = where.point(facts)
    cc.eye[:, :t] = where.eye(facts)
    cc.world[:, :t] = torch.arange(b, device="cuda")[:, None] + 1
    cc.life[:, :t] = cc.world[:, :t]
    if not forever:
        cc.world[0, :201] = 9
        cc.life[0, :201] = 20
        cc.life[-1, 401:t] = 12
        cc.world[0, :20] = -1
    rg = torch.as_tensor(sel, dtype=torch.long, device="cuda")
    rows = rg.repeat(b)
    streams = torch.arange(b, device="cuda").repeat_interleave(len(sel))
    return cc, [streams, rows, facts[streams, rows], cc.world[streams, rows], cc.life[streams, rows], t]


def cameras(mem):
    facts = fresh(4)
    if facts.shape[1] < 1000:
        raise ValueError(facts.shape)
    ans = {}
    current = M.PlaceStore.candidates
    fast = projection.fast(current)

    def tryit(label, st, args, timing=False):
        r = ans[label] = {}
        src, where, spans, terms = ref = current(st, *args)
        size = len(src)
        if timing:
            r["slow"] = interval(lambda: current(st, *args), n=5)
        r.update(sources=size, targets=len(spans), maximum=int(spans[:, 1].max()), empty=int((spans[:, 1] == 0).sum()))
        for order in [0, 1, 2]:
            os.environ["QS_ORDER"] = str(order)
            got = fast(st, *args)
            exact = all(torch.equal(x, y) for x, y in zip(got[:3], ref[:3]))
            v = r[str(order)] = dict(exact=exact, entries=len(got[0]), moved_lengths=int((spans[:, 1] != got[2][:, 1]).sum()))
            if exact and size:
                err = got[-1] - terms
                v.update(
                    mean=float(err.abs().mean()),
                    max=float(err.abs().max()),
                    changed=float((err != 0).float().mean()),
                    rel=float(err.norm() / terms.norm()),
                )
                assert torch.isfinite(err).all()
            if timing and exact:
                r["fast"] = interval(lambda: fast(st, *args), n=7)
            del got
        print(label, r)

    tryit("empty", *camera(mem, facts[:1], [0, 1, 3]))
    tryit("edges", *camera(mem, facts, [0, 1, 7, 22, 200, 201, 202, 398, 401, 404, 963, 998]))
    tryit("late", *camera(mem, facts[:2], np.arange(914, 986)), timing=True)
    tryit("switch", *camera(mem, facts[:2], np.arange(273, 537)), timing=True)
    tryit("maze", *camera(mem, facts, np.arange(623, 695), forever=True), timing=True)
    # Exact verticals, lower and upper boundaries, w at, above and below the near plane.
    st, args = camera(mem, facts[:1], [450, 500])
    a = args[2].clone()
    a[:, :12] = torch.eye(3, 4, device=a.device).flatten()
    args[2] = a
    st.point[:, 90:95, :, 2] = torch.tensor([0.05, 0.04999, 0.05001, 0.1, 1.0], device="cuda")[None, :, None]
    st.point[:, 90:95, :, 0] = torch.arange(81, device="cuda")[None, None, :] % 9 * st.point[:, 90:95, :, 2]
    st.point[:, 90:95, :, 1] = torch.arange(81, device="cuda")[None, None, :] // 9 * st.point[:, 90:95, :, 2]
    tryit("near", st, args)
    return ans


def rotate():
    data = {}
    for dt in [torch.bfloat16, torch.float32]:
        for b, t0, n in [(1, 7, 95), (4, 72, 95), (2, 29, 11)]:
            h, d, w = 4, 64, 4
            k = torch.randn((b, t0, n, h, d), device="cuda", dtype=dt).transpose(2, 3).detach().requires_grad_()
            own = torch.randn((b, t0, n, d // 2), device="cuda")
            past = torch.randn((b, t0, w, n, d // 2), device="cuda")

            def direct():
                old = F.pad(k.transpose(1, 2), (0, 0, 0, 0, w, 0)).unfold(2, w, 1)[:, :, :t0].movedim(-1, 3)
                return torch.cat(
                    [M.rope(old, past[:, None]).flatten(3, 4), M.rope(k, own.unsqueeze(-3)).transpose(1, 2)], 3
                ).flatten(0, 1)

            def fast():
                return rotating.CameraKeys.apply(k, own, past)

            ref = direct()
            grad = torch.randn_like(ref)

            def backward(fn):
                return torch.autograd.grad(fn(), k, grad)[0]

            fwd = t.rel(ref.detach(), fast().detach())
            back = t.rel(backward(direct), backward(fast))
            scores = dict(fwd=fwd, back=back)
            if b == 4:
                scores.update(direct=interval(lambda: backward(direct), n=7), fast=interval(lambda: backward(fast), n=7))
            data[f"{dt}/{b}"] = scores
            print(dt, b, scores)
    return data


def gathered():
    torch.manual_seed(11)
    result = {}
    for m, e in [(17, 47), (64, 5120)]:
        s = 81 if MAZE else 62
        t0 = 680

        def r(*shape, dtype=torch.float32):
            return torch.randn(*shape, device="cuda", dtype=dtype)

        def bf(*shape):
            return r(*shape, dtype=torch.bfloat16)

        k = tuple(z.requires_grad_() for z in (r(t0 * s, 64), r(t0, 128), bf(t0, 96)))
        j = torch.randint(t0 * s, (m, e), device="cuda")
        x = (*k, bf(t0 * s, 16), bf(t0 * s, 64), j // s, j, bf(m, e, 54), bf(m, e, 36))
        grads = bf(m, e + 1, 256), bf(m, e + 1, 256)

        def call(fn):
            return torch.autograd.grad(fn(*x), k, grads)

        a = packing.native(*x)
        b = packing.Gather.apply(*x)
        for u, v in zip(a, b):
            assert torch.equal(u, v), float((u - v).abs().max())
        del a, b
        left = call(packing.native)
        right = call(packing.Gather.apply)
        err = [t.rel(l, r) for l, r in zip(left, right)]
        ctl = [t.rel(l, r) for l, r in zip(left, call(packing.native))]
        score = dict(grad=err, control=ctl)
        if m == 64:
            score.update(
                before=interval(lambda: call(packing.native), n=7), after=interval(lambda: call(packing.Gather.apply), n=7)
            )
        print("pack", m, score)
        result[str(m)] = score
    return result


def main():
    t.dev = torch.device("cuda")
    torch.manual_seed(20261226)
    out = {}

    def report(k, v):
        out[k] = v
        (DIR / f"checks_{WORLD}.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")

    if MAZE:
        w, mo, fields, cfg, ck = t.load()
        report("cameras", cameras(w.denoiser.place))
        del w, mo, fields, cfg, ck
        report("rotation", rotate())
    report("packing", gathered())


if __name__ == "__main__":
    main()
