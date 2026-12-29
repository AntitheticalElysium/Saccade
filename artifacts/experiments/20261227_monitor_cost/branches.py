"""Group the encoder-attached and stopped-input belief passes.
Both computations retain their own activations and gradients. A write
comes from the world lane only and remains a shared, recorded fact.
"""

import inspect, sys
from common import M, TR, torch, patch, save, load
from dataclasses import fields
from refresh import Writes, Interval
from variants import replacement

ORIGINAL = TR.p1_losses


def twice(v):
    return torch.cat([v, v], 0)


def duplicate(c):
    return type(c)(*(twice(getattr(c, x.name)) for x in fields(c)))


def coupled(model, pc, t, p, rst, seq, fresh, carry, cache, step=64):
    b = model.belief
    size, length = pc.fix.shape[:2]
    half = slice(0, size)
    other = slice(size, None)
    writer = Writes(model, pc.p, pc.v, t, p) if length > step else None
    paired = M.Percept(*(torch.cat([v, v.detach()], 0) for v in pc.parts()), twice(pc.fix))
    emb = b.percept_embed(paired, twice(rst))
    cm = b.tokens(emb, *(twice(t[name][:, p:]) for name in ("reward", "terminated", "action")))
    before = tuple(duplicate(s) for s in carry)
    whole = []
    seq, fresh = twice(seq), twice(fresh)
    for u in range(0, length, step):
        frames = slice(u, u + step)
        block = slice(u * 2, (u + step) * 2)
        local = seq[:, block] - (seq[:, u * 2 - 1 : u * 2] if u else 0)
        y, after = b(cm[:, block], before, local, fresh=fresh[:, frames])
        whole.append(y)
        if u + step < length:
            last = after[-1]
            prior = type(last)(*(getattr(last, k.name)[half] for k in fields(last)))
            visible = writer.append(u, y[half], prior)
            before = (*after[:-1], duplicate(visible))
    all_ = torch.cat(whole, 1)
    next_ = all_[:, 1::2]
    pred = torch.cat([twice(cache).to(next_.dtype), next_[:, :-1]], 1) * (~twice(t["first"]))[..., None]
    return pred[half], next_[half], M.carry_rows(after, half), all_[half, ::2].detach(), emb[other], pred[other]


def engage():
    src = inspect.getsource(ORIGINAL)
    lo = src.index("        def believe(percept):")
    hi = src.index("        x0 = tuple(", lo)
    op = replacement(
        ORIGINAL,
        [
            (
                src[lo:hi],
                """        b_pred,nxt,new_carry,state,emb_d,b_pred_d=coupled(model,Pc,t,P,rst,seq,fresh,carry,cache)
        new_cache=torch.cat([b_pred[:, -P:],nxt[:, -1:]],1).detach().float()
""",
            ),
            (
                "memory, hid = (model.belief.memory(b_pred), rin), []",
                "memory, hid = (model.belief.memory(b_pred), model.denoiser.record_read(rin)), []",
            ),
        ],
        coupled=coupled,
    )
    return patch.object(TR, "p1_losses", op)


def separate(model, pc, t, p, rst, seq, fresh, carry, cache):
    b = model.belief
    process = Interval(model, pc, t, p) if pc.p.size(1) > 64 else b

    def compute(percept):
        emb = b.percept_embed(percept, rst)
        x = b.tokens(emb, *(t[k][:, p:] for k in ("reward", "terminated", "action")))
        y, nxt = process(x, carry, seq, fresh=fresh)
        q = y[:, 1::2]
        before = torch.cat([cache.to(q.dtype), q[:, :-1]], 1) * (~t["first"])[..., None]
        return emb, before, q, nxt, y[:, ::2].detach()

    _, before, nx, out, body = compute(pc)
    e2, b2, *_ = compute(pc.replace(*(x.detach() for x in pc.parts())))
    return before, nx, out, body, e2, b2


def check(dev, age):
    m, cfg, _ = load(age, dev)
    if dev == "cuda":
        TR.pin_kernels()
    m.train().requires_grad_(True)
    f = m.denoiser.place.fields
    p = 8
    n, b = 256, 2
    device = torch.device(dev)
    # Include a stored history and end-of-life resets inside a block,
    # at a publication boundary, and into a new world.
    torch.manual_seed(891)
    t = dict(
        valid=torch.ones(b, p + n, dtype=torch.bool, device=device),
        world=torch.ones(b, p + n, dtype=torch.long, device=device),
        first=torch.zeros(b, p + n, dtype=torch.bool, device=device),
        reward=torch.randint(-5, 6, (b, p + n), device=device).float() / 10,
        terminated=torch.zeros(b, p + n, dtype=torch.bool, device=device),
        action=torch.randint(0, 17, (b, p + n), device=device),
        position=torch.randint(-7, 7, (b, p + n, 2), device=device),
    )
    points = [19, 64, 105, 181, 192]
    t["first"][1, [p + i for i in points]] = True
    t["terminated"][1, [p + i - 1 for i in points]] = True
    t["world"][1, p + 105 :] = 2
    t["prev_action"] = t["action"].roll(1, 1).masked_fill(t["first"], -1)
    fix = torch.randint(1, 8, (b, n, 2), device=device)
    raw = [torch.randn(b, n, *shape, device=device) for shape in ((81, 16), (9, 64), (8,))]
    shape = m.record.zero(b, device).shape[1:]
    rst = torch.randn(b, n, *shape, device=device)
    seq = t["first"][:, p:].long().cumsum(1).repeat_interleave(2, 1)
    fresh = t["first"][:, p:] & (t["world"][:, p:] != t["world"][:, p - 1 : -1])
    before = torch.randn(b, p + 1, 256, device=device)
    r = m.belief.recollection.nothing(b, device, 48)
    r.born[:, 8:] = torch.arange(8, 48, device=device)
    r.now.fill_(48)
    r.key.normal_()
    r.what.normal_()
    carry = (*m.belief.initial(b, device)[:-1], r)
    left = torch.randn(b, n, 256, device=device)
    right = torch.randn_like(left)
    values = []
    for fn in (separate, coupled):
        m.zero_grad(set_to_none=True)
        inputs = [q.clone().requires_grad_() for q in raw]
        pc = M.Percept(*inputs, fix)
        with TR.autocast(device, cfg):
            y, fut, final, body, e2, z = fn(m, pc, t, p, rst, seq, fresh, carry, before)
            percept = (y[:, p:] * left).mean() + 0.25 * (fut * left).mean()
            outcome = (z[:, p:] * right).mean() + 0.125 * (e2 * right).mean()
        isolated = torch.autograd.grad(outcome, inputs, retain_graph=True, allow_unused=True)
        assert all(g is None or not g.count_nonzero() for g in isolated)
        (percept + outcome).backward()
        states = [getattr(c, k.name) for c in final for k in fields(c)]
        flat = lambda x: torch.cat([v.detach().reshape(-1).float().cpu() for v in x])
        values.append(
            dict(
                pred=flat([y, fut, body, e2, z]),
                states=flat(states),
                source=flat([v.grad for v in inputs]),
                params=flat([p.grad for p in m.belief.parameters() if p.grad is not None]),
                reader=flat([p.grad for p in f.view.parameters() if p.grad is not None]),
            )
        )
    from retention import gap

    metrics = {k: gap(values[0][k], values[1][k]) for k in values[0]}
    print(metrics, flush=True)
    with engage():
        assert TR.p1_losses is not ORIGINAL
    save("branches_" + dev, dict(measurements=metrics, detached=True))
    assert all(row["rel"] < (0.0001 if dev == "cpu" else 0.025) for row in metrics.values())
    if dev == "cpu":
        assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]))
