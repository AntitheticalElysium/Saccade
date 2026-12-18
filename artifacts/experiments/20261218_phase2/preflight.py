"""Train-only validity gates before the comparison. Does backward reach the earlier observations?"""

import json
from reader import (
    base,
    data,
    device,
    context,
    records,
    Head,
    memory,
    predict,
    random_noise,
    DEV,
    T,
    M,
    ROOT,
)
import torch
import numpy as np


def scancheck(x, m, t):
    rec = m.record
    s = rec.zero(1, DEV)
    err = 0.0
    for i in range(0, t + 1, 48):
        z = x.p[None, i : i + 48]
        begin = torch.tensor(x.z["first"][None, i : i + 48], device=DEV)
        before, after = rec.scan(z, begin, s)
        s = after[:, -1].clone()
        test = records(x, m, torch.arange(i, i + z.size(1), device=DEV))
        err = max(err, float((test - before[0]).abs().max()))
    assert err < 1e-4, err
    return err


@torch.no_grad()
def windowcheck(m, x, f, ctx, noise, seed):
    tau = 7 / 8
    times = f.t[:, None] + torch.arange(-8, 1, device=DEV)[None]
    sub = times[:, :-1]
    n = len(sub)
    rec = records(x, m, times.flatten()).reshape(n, 9, 81, -1)
    hist = M.context_noise(
        tuple(a[sub].float() for a in (x.p, x.g, x.v)), tau, torch.Generator(device=DEV).manual_seed(seed)
    )
    g = torch.zeros(n, 1, 9, 64, device=DEV)
    raw = tuple(torch.cat([u, b], 1) for u, b in zip(hist, (noise[0], g, noise[1])))
    code = torch.full_like(times, M.shortcut_code(7, 2, 8))
    ladder, k, _ = M.shortcut_ladder(m.cfg)
    code[:, -1] = M.shortcut_code(ladder[0][0], k, 8)
    fix = torch.cat([x.fix[sub], ctx["fix"]], 1)
    with T.autocast(DEV, m.cfg):
        full = (
            m.denoiser(
                raw,
                code,
                x.prev[times],
                (m.belief.memory(x.bp[times]), rec),
                fix,
                torch.zeros_like(times),
                torch.ones_like(times, dtype=torch.bool),
                pos=x.pos[times],
            )[0][:, -1]
            .float()
            .clamp(-3, 3)
        )
        pred = predict(m, ctx, f, None, noise, torch.zeros(f.size, 4, 16, device=DEV))[0]
    err = (pred - full).square().mean().sqrt().item()
    assert err < 0.02, err
    return err


def main():
    torch.manual_seed(17)
    m = base()
    s = data(0)
    x = device(s)
    x.model = m
    real = np.where(x.allowed.any(1))[0]
    ts = real[[0, len(real) // 2, -1]]
    t = ts[1]
    f = memory(x, ts, False)
    test = {}
    test["s4d"] = scancheck(x, m, int(ts[-1]))
    ctx = context(m, x, f.t, True, 713)
    noise = random_noise(len(ts), 317)
    test["window"] = windowcheck(m, x, f, ctx, noise, 713)
    head = Head("refine").to(DEV)
    with T.autocast(DEV, m.cfg):
        head.inputs(f)
        p, _ = predict(m, ctx, f, head, noise)
    loss = (p - x.p[f.t].float()).square().mean()
    loss.backward()
    test["gradient"] = {k: float(v.grad.norm()) for k, v in head.named_parameters()}
    for name, sub in head.named_children():
        assert sum(float(t.grad.norm()) for t in sub.parameters()) > 0, name
    # Independent scalar finite difference covers the actual denoiser and shared lookup.
    print(test, flush=True)
    with torch.no_grad():
        f = memory(x, [t], False)
        ns = random_noise(1, 282)
        g = context(m, x, f.t, True, 582)

        def forecast():
            with T.autocast(DEV, m.cfg):
                head.inputs(f)
                return predict(m, g, f, head, ns, steps=4)[0]

        factual = forecast()
        x.exposed[t + 1 :].fill_(0)
        x.p[t:].fill_(0)
        x.val[t - 4 :].fill_(0)
        x.cond[t - 4 :].fill_(1)
        g = context(m, x, f.t, True, 582)
        repeat = forecast()
        test["future"] = float((factual - repeat).abs().max())
        assert test["future"] < 1e-3, test
    # Directional central difference in FP32 in a cold query. No gradients into sampled future truth.
    f = memory(x, [int(real[2])], False)
    g = context(m, x, f.t, False, 582)
    head.zero_grad(set_to_none=True)

    def objective():
        head.inputs(f)
        a = predict(m, g, f, head, ns)[0]
        return (a[:, x.slots] - x.p[f.t][:, x.slots]).square().mean()

    objective().backward()
    param = head.output[-1].weight
    step = 0.003
    norm = param.grad.norm()
    direction = param.grad / norm
    with torch.no_grad():
        start = param.clone()
        param.copy_(start + step * direction)
        up = float(objective())
        param.copy_(start - step * direction)
        down = float(objective())
        param.copy_(start)
        test["derivative"] = [float(norm), (up - down) / (step * 2)]
        torch.testing.assert_close(
            torch.tensor(test["derivative"][0]), torch.tensor(test["derivative"][1]), rtol=0.05, atol=1e-4
        )
    print(test, flush=True)
    (ROOT / "check.json").write_text(json.dumps(test, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
