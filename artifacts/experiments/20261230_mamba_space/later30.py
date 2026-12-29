"""Repeat the same labels in a chronology check. Move half of the scored reads later.
A diagnostic intervention. No additional objective, episode, update or parameter."""

import json, math, sys, gc
import channel30 as A
from base30 import torch, B, F, sha, HERE, save, replacement, TR, GPU
from pathlib import Path

MATCH = {"later": "pooled", "lateref": "reference"}


def times(t, seed=198813):
    # old and measurement are selected by the original teacher. Only the state answering is changed.
    n, l, s = t.shape
    assert s == 32
    dev = t.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    current = torch.arange(l, device=dev)[None, :, None].expand(n, -1, s)
    delay = l - 1 - current[:, :, 16:]
    later = (torch.rand((n, l, 16), device=dev, generator=gen) * delay).long() + 1
    candidate = current[:, :, 16:] + torch.minimum(later, delay)
    return torch.cat([current[:, :, :16], candidate], -1)


def predict(u, old, now, due):
    n, t, s = old.shape
    row = torch.arange(n, device=old.device)[:, None, None]
    basis = B.clock(torch.arange(t, device=old.device))
    change = basis[old] - basis[now]
    query = u.prior()
    # At the time of the old question, and at the same question asked later, keep the two endpoints fixed.
    early = change[:, :, :16] @ query.mT
    later = query[row, due[:, :, 16:]]
    return torch.cat([early, (later * change[:, :, 16:, None]).sum(-1)], 2)


def lesson(u, obs, target, old, idx, wait=True):
    n, t, s = old.shape
    stamps = torch.arange(t, device=old.device)[None, :, None]
    row = torch.arange(n, device=old.device)[:, None, None]
    read = times(old, 198813 + idx) if wait else stamps.expand_as(old)
    d = predict(u, old, stamps, read)
    v = (
        u.path[:, (stamps[0, :, 0] - 1).clamp_min(0), None] - u.path[row, old]
    ).clamp_min(0) + 0.0001
    p = obs["pose"]
    seen = p[row, old, :2] - p[:, :, None, :2]
    ideal = B.rot(
        target[row, old, :2] - target[:, :, None, :2],
        p[:, :, None, 2] - target[:, :, None, 2],
    )
    term = v.log() + 3 * torch.log1p((seen + d - ideal).square().sum(-1) / (4 * v))
    return term[:, 5:].sum() / n / t / s


def recipe():
    z = json.loads((HERE / "channel.json").read_text())
    assert z["source"] == A.stamp()
    z["program"] = sha(__file__)
    z["arms"] = [A.label(k, "full", s) for k in MATCH for s in A.SEEDS]
    return z


def candidate(name, seed):
    return A.Candidate(MATCH[name], seed)


change = replacement(
    A.one,
    [
        (
            "obj = error(prior, obs, target, q)",
            "obj = lesson(prior, obs, target, q, idx)",
        )
    ],
    lesson=lesson,
)
fit = replacement(
    A.learn,
    [
        ('json.loads((HERE / "channel.json").read_text())', "recipe()"),
        ("source=sha(__file__)", 'source=sha(__file__), delayed=book["program"]'),
    ],
    Candidate=candidate,
    recipe=recipe,
    one=change,
)


def verify():
    g = torch.Generator(device=A.DEV).manual_seed(8325)
    n = 3
    t = 192
    inp, truth = A.collect(A.order(1)[0][:n], t)
    h = torch.randn(n, t + 1, 2, 24, device=A.DEV, generator=g) * 0.01
    h[:, 0] = 0
    h.requires_grad_()
    v = (0.002 * torch.ones(n, t, device=A.DEV)).cumsum(1).requires_grad_()
    u = B.Update(h, v, 0, None, None, None)
    old = A.old_dates(n, t, 93007)
    now = torch.arange(t, device=A.DEV)[None, :, None].expand_as(old)
    due = times(old)
    assert torch.equal(due[:, :, :16], now[:, :, :16]) and torch.all(due <= t - 1)
    assert torch.all(old[:, 5:] <= now[:, 5:] - 5)
    assert torch.all(due[:, :-1, 16:] > now[:, :-1, 16:])
    x = A.error(u, inp, truth, old)
    y = lesson(u, inp, truth, old, 0, False)
    a = lesson(u, inp, truth, old, 0, True)
    dx = torch.autograd.grad(x, (h, v))
    dy = torch.autograd.grad(y, (h, v))
    da = torch.autograd.grad(a, (h, v))
    mismatch = float(abs(x - y).detach())
    gaps = [float((b - c).norm() / b.norm()) for b, c in zip(dx, dy)]
    late = float((da[0] - dx[0]).norm() / dx[0].norm())
    assert mismatch < 1.0e-5 and max(gaps) < 0.0001 and late > 0.01
    null = B.Update(h * 0, v, 0, None, None, None)
    assert torch.equal(
        lesson(null, inp, truth, old, 0, True), A.error(null, inp, truth, old)
    )
    # A hand-computed late score must use the prior through u-1, and refer to t and s.
    s = old[0, 45, 19]
    q = due[0, 45, 19]
    vector = B.clock(s) - B.clock(now[0, 45, 19])
    read = predict(u, old, now, due)[0, 45, 19]
    difference = float((h[0, q] @ vector - read).abs().max().detach())
    assert difference < 1.0e-6
    record = dict(
        mismatch=mismatch,
        derivatives=gaps,
        delta=late,
        pair=difference,
        gpu=A.GPU,
        design=recipe(),
    )
    save("later_check" + ("" if A.GPU else "_cpu"), record)
    print(mismatch, gaps, late, difference, flush=True)


if __name__ == "__main__":
    if GPU:
        TR.pin_kernels()
        torch.use_deterministic_algorithms(True)
    if sys.argv[1] == "test":
        verify()
    else:
        assert GPU
        import stable

        stored = json.loads((HERE / "later_check.json").read_text())
        assert stored["design"] == recipe()
        for key in stored["design"]["arms"]:
            k, how, begin = key.split("_")
            with stable.use():
                whole = fit(k, how, int(begin))
            A.testmodel(whole, key)
            del whole
            gc.collect()
