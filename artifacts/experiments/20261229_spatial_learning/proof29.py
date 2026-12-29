"""Falsifiers for the timing, reference and derivative of the trainable spatial component."""

import sys, json, time
from base29 import torch, np, GPU, HERE, RUN, record, save, world, M, SP, TR
from torch.nn import functional as F
import spatial29 as R, belief29 as B

DEV = torch.device("cuda" if GPU else "cpu")


def norm(a, b):
    m = float((a - b).abs().max())
    return [m, float((a - b).norm() / b.norm().clamp_min(1e-8))]


def explicit():
    torch.manual_seed(232)
    results = []
    for dtype in (torch.float64, torch.float32):
        q = lambda *d: torch.randn(d, device=DEV, dtype=dtype)
        args = q(3, 2, 24), q(3, 64, 2, 24) * 0.24, q(3, 64, 2, 2) * 0.3, q(3, 64, 2).sigmoid() * 0.5
        for p in args:
            p.requires_grad_()
        a = B.explicit(*args)
        b = B.blocked(*args)
        v = torch.randn_like(b)
        aa = torch.autograd.grad(a, args, v)
        bb = torch.autograd.grad(b, args, v)
        gaps = [norm(b, a)] + [norm(yi, xi) for xi, yi in zip(aa, bb)]
        assert max(x[1] for x in gaps) < (1e-10 if dtype == torch.float64 else 1e-5), gaps
        results.append(gaps)
    return results


def state(mode):
    torch.manual_seed(413)
    head = B.Estimate(
        mode,
        dict(
            pairs=torch.stack([torch.zeros(89), torch.ones(89)]),
            body=torch.stack([torch.zeros(30), torch.ones(30)]),
        ),
    ).to(DEV)
    for layer in (head.listen, head.express, head.mass[-1], head.change[-1]):
        torch.nn.init.normal_(layer.weight, std=0.09)
    q = lambda *d: torch.randn(d, device=DEV)
    b, t = 2, 92
    when = torch.arange(t, device=DEV)
    old = (torch.rand((b, t, 2), device=DEV) * (when - 4).clamp_min(1)[None, :, None]).long()
    old[:, :5] = when[:5, None]
    hidden = q(b, t, 256)
    data = dict(pose=q(b, t, 3), pairs=q(b, t, 2, 89), body=q(b, t, 30), selected=old)

    def launch(c, ds, h):
        sense = head.encode(ds, len(c.path[0]))
        return head.predict(c, ds, sense, h)

    y = launch(B.initial(b, DEV), data, hidden)
    scratch = {k: v.clone() for k, v in data.items()}
    for name in ("pose", "pairs", "body"):
        scratch[name][:, 57:] += 5
    newer = hidden.clone()
    newer[:, 57:] -= 5
    alt = launch(B.initial(b, DEV), scratch, newer)
    gaps = 0
    signals = 0
    for left, right in zip(y.query(), alt.query()):
        diff = (left - right).reshape(b, t + 8, t + 8, -1)
        # Only inspect eligible addresses at time i. The unused upper-right triangle can be arbitrary.
        past = diff[:, : 8 + 58, : 8 + 57]
        gaps = max(gaps, float(past.abs().max()))
        signals = max(signals, float(diff[:, 66, 8:55].abs().max()))
    assert gaps < 1e-5 and signals > 0.00001, (gaps, signals)
    s = B.initial(b, DEV)
    errors = []
    for a, end in ((0, 13), (13, 45), (45, 90), (90, t)):
        out = launch(s, {k: v[:, a:end] for k, v in data.items()}, hidden[:, a:end])
        s = out.after()
        for ref, z in zip(y.query(), out.query()):
            err = float(
                (
                    z.view(b, end - a + 8, end + 8, -1)
                    - ref.view(b, t + 8, t + 8, -1)[:, a : end + 8, : end + 8]
                )
                .abs()
                .max()
            )
            errors.append(err)
    assert max(errors) < 0.0001, errors
    if mode != "direct":
        assert float((y.h[:, 8] - y.h[:, 13]).abs().max()) == 0.0
    return dict(chunks=errors, leak=gaps, sensitivity=signals)


def compare():
    """Test original, fixed-history grad and pure references on actual keys and images."""
    model, cfg, ck = world(DEV)
    del ck
    n, d = 2, 33
    store = model.denoiser.place.store(n, d, DEV)
    mem = model.denoiser.place
    pos = torch.cat([record(10, j)["position"][:, :d] for j in range(n)]).to(DEV)
    Fm = 4
    store.point[:] = SP.point(pos)[:, :, store.slots]
    store.eye[:] = SP.eye(pos)
    store.world[:] = 1
    store.life[:] = 1
    store.world[0, :5] = -1
    store.life[1, :11] = 0
    lane = torch.tensor([0, 0, 1, 1], device=DEV)
    row = torch.tensor([4, 23, 13, 31], device=DEV)
    where = pos[lane, row]
    flag = torch.ones_like(row)
    args = (lane, row, where, flag, flag, d)
    true = store.candidates(*args)
    move = torch.zeros(Fm, d, 2, device=DEV)
    dis = R.Dispatch(move)
    raw = dis.project(store, *args)
    for a, b in zip(true[:3], raw[:3]):
        assert torch.equal(a, b)
    pair_gap = norm(raw[-1][0], true[-1])
    assert pair_gap[0] < 2e-5, pair_gap
    slots = len(store.slots)
    base = torch.randn((Fm * slots, model.belief.memory_out.weight.shape[0] // model.belief.K), device=DEV)
    keys = torch.randn((n * d * slots, mem.fields.T), device=DEV, dtype=torch.float16) * 0.16
    kin = torch.randn((n * d, mem.fields.M), device=DEV, dtype=torch.float16) * 0.16
    val = torch.randn((n * d * slots, mem.c), device=DEV, dtype=torch.float16)
    const = (keys, kin, val)
    nt = len(mem.fields.things) * mem.fields.views
    end = (store.quality.flatten(), nt, 1)
    x = tuple(m.detach().float() for m in mem.ask(base))

    def fn(fun, params):
        return fun(*x, *const, *params, *end)

    expected = fn(M.AS.Recall.apply, true)
    ours = fn(R.read, raw)
    same = [norm(u, v) for u, v in zip(ours, expected)]
    assert all(diff[0] < 0.0001 or diff[1] < 1e-5 for diff in same), same
    reports = []
    for blend in (0.0, 0.20):
        err = (torch.randn_like(move) * 0.12).requires_grad_()
        sc = (0.0004 + 0.06 * torch.rand_like(move[:, :, 0])).requires_grad_()
        ref = R.Dispatch(err, sc, blend)
        vals = ref.project(store, *args)
        code = [m.clone().requires_grad_() for m in x]
        draw = R.read(*code, *const, *vals, *end)
        upstream = tuple(torch.randn_like(k) for k in draw)
        adjoint = torch.autograd.grad(draw, [*code, err, sc, *vals[-1]], upstream, retain_graph=True)
        assert min(float(q.norm()) for i, q in enumerate(adjoint) if i != 8) > 0
        metrics = dict(edges=len(vals[0]), gradient=[float(q.norm()) for q in adjoint])
        if GPU:
            import fast29 as V

            agg = V.Dispatch(err, sc, blend)
            nn = agg.project(store, *args)
            keygap = [torch.equal(k, m) for k, m in zip(nn[:3], vals[:3])]
            assert all(keygap), (keygap, blend)
            assert all(torch.equal(a, b) for a, b in zip(nn[-1], vals[-1]))
            alt = V.read(*code, *const, *nn, *end)
            other = torch.autograd.grad(alt, [*code, err, sc, *nn[-1]], upstream, retain_graph=True)
            metrics.update(
                delta=[norm(q, o) for q, o in zip(other, adjoint)],
                values=[norm(u, v) for u, v in zip(alt, draw)],
            )
            assert all(d[1] < 0.0003 or d[0] < 0.0001 for d in metrics["delta"] + metrics["values"]), metrics
        reports.append(metrics)
    return dict(frame=pair_gap, answers=same, adjoint=reports)


def run():
    if GPU:
        torch.cuda.set_per_process_memory_fraction(.05)
        TR.pin_kernels()
    torch.manual_seed(232)
    result = dict(solve=explicit())
    print("solve", result, flush=True)
    with torch.no_grad():
        result["state"] = {k: state(k) for k in ["active", "local", "direct"]}
    print("prior", result["state"], flush=True)
    result["spatial"] = compare()
    if GPU:
        result["peak"] = torch.cuda.max_memory_allocated()
    save("proof_" + DEV.type, result)
    print("lookup", result["spatial"])


if __name__ == "__main__":
    run()
